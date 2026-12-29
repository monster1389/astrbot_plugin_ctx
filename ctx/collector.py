"""采集层：只读前缀快照、增量同步触发、活跃态追踪与自动压缩提醒。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.core.astr_agent_runtime.main_agent.config import MainAgentBuildConfig
from astrbot.core.utils.llm_metadata import LLM_METADATAS

from .analyzer import estimate_prefix_snapshot
from .renderer import render_auto_compact_notice
from .store import CompactionRecord, PrefixSnapshot, UsageStore


def resolve_max_context_tokens(
    provider: Any,
    build_config: MainAgentBuildConfig,
) -> int:
    """按 AstrBot 原生优先级解析模型上下文上限。

    Args:
        provider: AstrBot LLM Provider 实例。
        build_config: 当前会话的 MainAgentBuildConfig。

    Returns:
        上下文 Token 上限。
    """
    provider_cfg = getattr(provider, "provider_config", None) or {}
    configured = int(provider_cfg.get("max_context_tokens") or 0)
    if configured > 0:
        return configured
    model_name = provider.get_model() if hasattr(provider, "get_model") else ""
    model_info = LLM_METADATAS.get(model_name)
    if isinstance(model_info, dict):
        limit = (model_info.get("limit") or {}).get("context")
        if limit and int(limit) > 0:
            return int(limit)
    return int(build_config.fallback_max_context_tokens)


class ContextCollector:
    """负责前缀快照只读采集、增量同步与原生自动压缩提醒。"""

    def __init__(
        self,
        *,
        context: Any,
        store: UsageStore,
        astrbot_db_path: Path,
        notify_auto_compact: bool,
    ) -> None:
        """初始化采集器。

        Args:
            context: AstrBot Context 对象。
            store: 插件独立统计库。
            astrbot_db_path: AstrBot 核心 data_v4.db 路径。
            notify_auto_compact: 观测到原生自动压缩时是否发送聊天提醒。
        """
        self.context = context
        self.store = store
        self.astrbot_db_path = astrbot_db_path
        self.notify_auto_compact = notify_auto_compact
        self._prefix_cache: dict[str, PrefixSnapshot] = {}
        self._active_turns: dict[str, int] = {}
        self._backfill_task: asyncio.Task[list[CompactionRecord]] | None = None

    def observe_request(self, umo: str, req: Any) -> PrefixSnapshot:
        """在 OnLLMRequestEvent 中只读估算并持久化静态前缀快照。

        Args:
            umo: 会话标识。
            req: ProviderRequest 对象，本方法严格不修改其字段。

        Returns:
            本次计算得到的 PrefixSnapshot。
        """
        session_cfg = self.context.get_config(umo=umo)
        build_config = MainAgentBuildConfig.from_config(session_cfg)
        snapshot = estimate_prefix_snapshot(
            getattr(req, "system_prompt", None),
            getattr(req, "func_tool", None),
            tool_schema_mode=build_config.tool_schema_mode,
        )
        self._prefix_cache[umo] = snapshot
        self.store.save_prefix_snapshot(umo, snapshot)
        return snapshot

    def get_prefix_snapshot(self, umo: str) -> PrefixSnapshot | None:
        """获取指定会话最近一次静态前缀快照，重启后自动回读统计库。

        Args:
            umo: 会话标识。

        Returns:
            存在时返回 PrefixSnapshot，从未观测过则返回 None。
        """
        cached = self._prefix_cache.get(umo)
        if cached is not None:
            return cached
        persisted = self.store.get_prefix_snapshot(umo)
        if persisted is not None:
            self._prefix_cache[umo] = persisted
        return persisted

    def mark_turn_started(self, umo: str) -> None:
        """记录会话进入活跃执行态。

        Args:
            umo: 会话标识。
        """
        self._active_turns[umo] = self._active_turns.get(umo, 0) + 1

    def mark_turn_finished(self, umo: str) -> None:
        """记录会话退出一次活跃执行态。

        Args:
            umo: 会话标识。
        """
        remaining = self._active_turns.get(umo, 0) - 1
        if remaining > 0:
            self._active_turns[umo] = remaining
        else:
            self._active_turns.pop(umo, None)

    def is_session_busy(self, umo: str) -> bool:
        """判断指定会话当前是否存在运行中的对话或定时任务。

        Args:
            umo: 会话标识。

        Returns:
            会话正忙时返回 True，否则返回 False。
        """
        if self._active_turns.get(umo, 0) > 0:
            return True
        agent_service = getattr(self.context, "agent", None)
        runtimes = getattr(agent_service, "_runtimes", None)
        if isinstance(runtimes, dict):
            for runtime in runtimes.values():
                active_main = getattr(runtime, "_active_main", None)
                if isinstance(active_main, dict) and umo in active_main:
                    return True
        return False

    def _collect_context_limits(self, umo: str | None = None) -> dict[str, int]:
        limits: dict[str, int] = {}
        get_all = getattr(self.context, "get_all_providers", None)
        if not callable(get_all):
            return limits
        raw_cfg = (
            self.context.get_config(umo=umo)
            if umo is not None
            else self.context.get_config()
        )
        build_config = MainAgentBuildConfig.from_config(raw_cfg)
        for provider in get_all():
            provider_cfg = getattr(provider, "provider_config", None) or {}
            pid = str(provider_cfg.get("id") or "")
            if pid:
                limits[pid] = resolve_max_context_tokens(provider, build_config)
        return limits

    async def sync_session(
        self,
        umo: str,
        *,
        cid: str | None = None,
        notify: bool = False,
    ) -> list[CompactionRecord]:
        """按水位线增量同步指定会话的数据，并在需要时发送自动压缩提醒。

        Args:
            umo: 会话标识。
            cid: 可选对话 ID。
            notify: 是否对新增的原生自动压缩事件发送聊天提醒。

        Returns:
            本次同步中新增入库的压缩记录列表。
        """
        if not self.astrbot_db_path.exists():
            return []
        limits = self._collect_context_limits(umo=umo)
        new_compactions = await asyncio.to_thread(
            self.store.sync_from_astrbot_db,
            self.astrbot_db_path,
            umo=umo,
            cid=cid,
            context_limits=limits,
        )
        if notify and self.notify_auto_compact:
            locale = await self.context.get_locale(umo)
            for record in new_compactions:
                if record.trigger != "auto":
                    continue
                text = render_auto_compact_notice(
                    record.tokens_before,
                    record.tokens_after,
                    locale=locale,
                )
                await self.context.send_message(umo, MessageChain().message(text))
        return new_compactions

    def start_backfill_if_empty(self) -> asyncio.Task[list[CompactionRecord]] | None:
        """在统计库为空时启动一次后台异步历史回填。

        Returns:
            创建的后台任务对象；若无需回填则返回 None。
        """
        if not self.astrbot_db_path.exists() or not self.store.is_empty():
            return None
        if self._backfill_task is not None and not self._backfill_task.done():
            return self._backfill_task

        limits = self._collect_context_limits()

        async def _run_backfill() -> list[CompactionRecord]:
            records = await asyncio.to_thread(
                self.store.sync_from_astrbot_db,
                self.astrbot_db_path,
                context_limits=limits,
            )
            logger.info(
                "astrbot_plugin_ctx initial backfill finished: %d compactions synced",
                len(records),
            )
            return records

        task = asyncio.create_task(_run_backfill())
        task.add_done_callback(self._log_backfill_error)
        self._backfill_task = task
        return task

    def _log_backfill_error(self, task: asyncio.Task[list[CompactionRecord]]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("astrbot_plugin_ctx backfill failed: %s", exc)

    async def shutdown(self) -> None:
        """插件卸载时取消仍在进行的后台回填任务。"""
        if self._backfill_task is not None and not self._backfill_task.done():
            self._backfill_task.cancel()
            try:
                await self._backfill_task
            except asyncio.CancelledError:
                pass
