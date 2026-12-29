"""上下文服务层：统一收口活跃上下文读取与带并发保护的原生手动压缩。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from astrbot.core.agent.context.compressor import LLMSummaryCompressor
from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.message import Message, dump_messages
from astrbot.core.agent.response import AgentResponse
from astrbot.core.astr_agent_runtime.main_agent.config import MainAgentBuildConfig
from astrbot.core.astr_agent_runtime.main_agent.providers import (
    resolve_compression_provider,
)
from astrbot.core.db.conversation import ConversationConflictError
from astrbot.core.utils.event_id import new_event_id

from .analyzer import (
    DEFAULT_COMPACT_THRESHOLD,
    ContextBreakdown,
    analyze_context,
)
from .collector import ContextCollector, resolve_max_context_tokens
from .store import CompactionRecord, UsageStore, current_unix_ts


@dataclass(frozen=True)
class SessionContextState:
    """当前会话活跃上下文与模型配置快照。"""

    umo: str
    cid: str
    model: str
    provider_id: str
    token_usage: int
    max_context_tokens: int
    compact_threshold: float
    messages: list[dict[str, Any]]
    head_seq: int


@dataclass(frozen=True)
class ManualCompactResult:
    """手动压缩执行结果。"""

    status: Literal["compacted", "noop", "busy", "disabled", "no_conversation"]
    tokens_before: int = 0
    tokens_after: int = 0
    summary_input: int | None = None
    summary_cached: int | None = None
    summary_output: int | None = None


class ContextService:
    """与命令入口解耦的上下文读取与手动压缩服务。"""

    def __init__(
        self,
        *,
        context: Any,
        store: UsageStore,
        collector: ContextCollector,
    ) -> None:
        """初始化上下文服务。

        Args:
            context: AstrBot Context 对象。
            store: 插件独立统计库。
            collector: 上下文采集器，用于读取前缀快照与活跃态检测。
        """
        self.context = context
        self.store = store
        self.collector = collector
        self._session_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, umo: str) -> asyncio.Lock:
        lock = self._session_locks.get(umo)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[umo] = lock
        return lock

    async def get_session_state(self, umo: str) -> SessionContextState | None:
        """读取指定会话当前的活跃上下文与模型参数。

        Args:
            umo: 会话标识。

        Returns:
            存在活跃对话时返回 SessionContextState，否则返回 None。
        """
        cid = await self.context.conversations.get_curr_conversation_id(umo)
        if not cid:
            return None
        conv_store = self.context.conversations.db.conversation_store
        loaded = await conv_store.read_for_execution(cid)
        if loaded is None:
            return None
        record, snapshot = loaded

        provider = await self.context.get_using_provider_async(umo=umo)
        build_config = MainAgentBuildConfig.from_config(
            self.context.get_config(umo=umo)
        )
        max_tokens = resolve_max_context_tokens(provider, build_config)
        provider_cfg = getattr(provider, "provider_config", None) or {}
        provider_id = str(provider_cfg.get("id") or "")
        model_name = provider.get_model() if hasattr(provider, "get_model") else ""
        token_usage = (
            int(record.token_usage)
            if record.token_usage > 0
            else self.store.get_latest_input_tokens(cid)
        )

        return SessionContextState(
            umo=umo,
            cid=cid,
            model=model_name,
            provider_id=provider_id,
            token_usage=token_usage,
            max_context_tokens=max_tokens,
            compact_threshold=DEFAULT_COMPACT_THRESHOLD,
            messages=snapshot.messages,
            head_seq=snapshot.revision.head_seq,
        )

    async def get_breakdown(self, umo: str) -> ContextBreakdown | None:
        """生成当前会话校准后的活跃上下文拆解结果。

        Args:
            umo: 会话标识。

        Returns:
            存在活跃对话时返回 ContextBreakdown，否则返回 None。
        """
        state = await self.get_session_state(umo)
        if state is None:
            return None
        prefix_snapshot = self.collector.get_prefix_snapshot(umo)
        return analyze_context(
            state.messages,
            token_usage=state.token_usage,
            max_context_tokens=state.max_context_tokens,
            model=state.model,
            prefix_snapshot=prefix_snapshot,
            compact_threshold=state.compact_threshold,
        )

    async def compact(
        self,
        umo: str,
        *,
        focus: str = "",
        on_start: Callable[[], Awaitable[None]] | None = None,
    ) -> ManualCompactResult:
        """在并发守卫与乐观锁保护下执行原生 LLM 手动压缩。

        Args:
            umo: 会话标识。
            focus: 可选关注重点，非空时追加至原生压缩指令末尾。
            on_start: 通过全部前置校验后、调用摘要模型前的异步提示回调。

        Returns:
            描述执行状态及压缩前后数值的 ManualCompactResult。
        """
        build_config = MainAgentBuildConfig.from_config(
            self.context.get_config(umo=umo)
        )
        if build_config.context_limit_reached_strategy != "llm_compress":
            return ManualCompactResult(status="disabled")

        lock = self._get_lock(umo)
        if lock.locked() or self.collector.is_session_busy(umo):
            return ManualCompactResult(status="busy")

        async with lock:
            if self.collector.is_session_busy(umo):
                return ManualCompactResult(status="busy")

            state = await self.get_session_state(umo)
            if state is None:
                return ManualCompactResult(status="no_conversation")

            parsed_messages = [
                Message.model_validate(item)
                for item in state.messages
                if isinstance(item, dict) and item.get("role")
            ]
            if not parsed_messages:
                return ManualCompactResult(
                    status="noop",
                    tokens_before=state.token_usage,
                )

            compression_provider = await resolve_compression_provider(
                build_config,
                self.context,
            )
            if compression_provider is None:
                compression_provider = await self.context.get_using_provider_async(
                    umo=umo
                )

            emitted_drafts: list[dict[str, Any]] = []
            summary_usage: dict[str, int] | None = None

            async def _capture_event(response: AgentResponse) -> None:
                nonlocal summary_usage
                emitted_drafts.append(
                    {
                        "type": response.type,
                        "payload": response.data,
                        "event_id": response.event_id,
                    }
                )
                usage = (
                    response.data.get("usage")
                    if isinstance(response.data, dict)
                    else None
                )
                if isinstance(usage, dict):
                    summary_usage = {
                        "input_tokens": int(usage.get("input_tokens") or 0),
                        "cached_input_tokens": int(
                            usage.get("cached_input_tokens") or 0
                        ),
                        "output_tokens": int(usage.get("output_tokens") or 0),
                    }

            base_instruction = build_config.llm_compress_instruction or None
            compressor = LLMSummaryCompressor(
                provider=compression_provider,
                keep_recent_ratio=build_config.llm_compress_keep_recent_ratio,
                instruction_text=base_instruction,
                compression_threshold=state.compact_threshold,
                request_event_emitter=_capture_event,
            )
            cleaned_focus = focus.strip()
            if cleaned_focus:
                compressor.instruction_text = (
                    f"{compressor.instruction_text}\n"
                    f"Additional user focus: {cleaned_focus}"
                )

            if on_start is not None:
                await on_start()

            compressed = await compressor(parsed_messages)
            if compressed is parsed_messages:
                return ManualCompactResult(
                    status="noop",
                    tokens_before=state.token_usage,
                )

            prefix_snapshot = self.collector.get_prefix_snapshot(umo)
            prefix_tokens = (
                prefix_snapshot.total_tokens if prefix_snapshot is not None else 0
            )
            tokens_before = (
                state.token_usage
                if state.token_usage > 0
                else EstimateTokenCounter().count_tokens(parsed_messages)
                + prefix_tokens
            )
            tokens_after = (
                EstimateTokenCounter().count_tokens(compressed) + prefix_tokens
            )
            emitted_drafts.append(
                {
                    "event_id": new_event_id(),
                    "type": "conversation.updated",
                    "payload": {"changes": {}, "token_usage": tokens_after},
                }
            )

            new_history = dump_messages(compressed)
            conv_store = self.context.conversations.db.conversation_store
            try:
                append_result = await conv_store.append(
                    state.cid,
                    emitted_drafts,
                    expected_head=state.head_seq,
                    history=new_history,
                    reason="compaction",
                    origin="plugin",
                )
            except ConversationConflictError:
                return ManualCompactResult(status="busy")

            rebased_event_id = next(
                (
                    event.event_id
                    for event in append_result.events
                    if event.type == "context.rebased"
                ),
                f"manual-{state.cid}-{current_unix_ts()}",
            )
            summary_in = (
                summary_usage["input_tokens"] if summary_usage is not None else None
            )
            summary_cached = (
                summary_usage["cached_input_tokens"]
                if summary_usage is not None
                else None
            )
            summary_out = (
                summary_usage["output_tokens"] if summary_usage is not None else None
            )
            self.store.record_compaction(
                CompactionRecord(
                    event_id=rebased_event_id,
                    ts=current_unix_ts(),
                    umo=umo,
                    cid=state.cid,
                    trigger="manual",
                    tokens_before=tokens_before,
                    tokens_after=tokens_after,
                    summary_input_tokens=summary_in,
                    summary_cached_tokens=summary_cached,
                    summary_output_tokens=summary_out,
                )
            )
            return ManualCompactResult(
                status="compacted",
                tokens_before=tokens_before,
                tokens_after=tokens_after,
                summary_input=summary_in,
                summary_cached=summary_cached,
                summary_output=summary_out,
            )
