"""采集层：只读前缀快照、data_v4.db 增量同步与活跃态追踪。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.astr_agent_runtime.main_agent.config import MainAgentBuildConfig
from astrbot.core.utils.llm_metadata import LLM_METADATAS

from .analyzer import coerce_messages, estimate_prefix_snapshot
from .store import CompactionRecord, LLMCallRecord, PrefixSnapshot, UsageStore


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


def _parse_utc_timestamp(raw: Any) -> int:
    if isinstance(raw, (int, float)):
        return int(raw)
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def _estimate_rebased_tokens(raw_messages: Any) -> int:
    if not isinstance(raw_messages, list):
        return 0
    unwrapped = [
        item["message"] if isinstance(item, dict) and "message" in item else item
        for item in raw_messages
    ]
    parsed = coerce_messages(unwrapped)
    if not parsed:
        return 0
    return EstimateTokenCounter().count_tokens(parsed)


def _find_next_input_tokens(
    parsed_events: list[tuple[int, str, str, dict[str, Any], int]],
    start_idx: int,
) -> int | None:
    for _seq, _ev_id, ev_type, payload, _ev_ts in parsed_events[start_idx:]:
        if ev_type == "context.rebased":
            return None
        if ev_type != "message.appended":
            continue
        if payload.get("purpose") == "compaction":
            continue
        usage = payload.get("usage")
        if isinstance(usage, dict) and usage.get("input_tokens"):
            return int(usage["input_tokens"])
    return None


class ContextCollector:
    """负责只读前缀快照、AstrBot 事件库增量同步与会话活跃态追踪。"""

    def __init__(
        self,
        *,
        context: Any,
        store: UsageStore,
        astrbot_db_path: Path,
    ) -> None:
        """初始化采集器。

        Args:
            context: AstrBot Context 对象。
            store: 插件独立统计库。
            astrbot_db_path: AstrBot 核心 data_v4.db 路径。
        """
        self.context = context
        self.store = store
        self.astrbot_db_path = astrbot_db_path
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
    ) -> list[CompactionRecord]:
        """按水位线增量同步指定会话的数据，返回新增压缩记录。

        Args:
            umo: 会话标识。
            cid: 可选对话 ID。

        Returns:
            本次同步中新增入库的压缩记录列表。
        """
        if not self.astrbot_db_path.exists():
            return []
        limits = self._collect_context_limits(umo=umo)
        return await asyncio.to_thread(
            self.sync_from_astrbot_db,
            umo=umo,
            cid=cid,
            context_limits=limits,
        )

    def sync_from_astrbot_db(
        self,
        *,
        umo: str | None = None,
        cid: str | None = None,
        context_limits: dict[str, int] | None = None,
    ) -> list[CompactionRecord]:
        """只读扫描 AstrBot `data_v4.db` 并将新增事件翻译写入统计库。

        Args:
            umo: 仅同步该会话标识下的对话；为 None 时不按会话过滤。
            cid: 仅同步该对话 ID；为 None 时不按对话过滤。
            context_limits: 可选 provider_id 到上下文上限的映射表。

        Returns:
            本次同步中新增入库的压缩事件列表。
        """
        if not self.astrbot_db_path.exists():
            raise FileNotFoundError(
                f"AstrBot database not found: {self.astrbot_db_path}"
            )

        limits = context_limits or {}
        src_uri = f"file:{self.astrbot_db_path}?mode=ro"
        src = sqlite3.connect(src_uri, uri=True, timeout=5.0)
        src.row_factory = sqlite3.Row
        try:
            conversations = self._load_source_conversations(src, umo=umo, cid=cid)
            if not conversations:
                return []

            new_compactions: list[CompactionRecord] = []
            for conv in conversations:
                conv_ref = int(conv["id"])
                conv_cid = str(conv["conversation_id"])
                conv_umo = str(conv["umo"])
                compactions = self._sync_single_conversation(
                    src,
                    conv_ref=conv_ref,
                    cid=conv_cid,
                    umo=conv_umo,
                    context_limits=limits,
                )
                new_compactions.extend(compactions)
            return new_compactions
        finally:
            src.close()

    def _load_source_conversations(
        self,
        src: sqlite3.Connection,
        *,
        umo: str | None,
        cid: str | None,
    ) -> list[sqlite3.Row]:
        if cid is not None:
            return src.execute(
                """
                SELECT id, conversation_id, umo
                FROM conversations_v3
                WHERE conversation_id = ?
                """,
                (cid,),
            ).fetchall()
        if umo is not None:
            return src.execute(
                """
                SELECT id, conversation_id, umo
                FROM conversations_v3
                WHERE umo = ?
                """,
                (umo,),
            ).fetchall()
        return src.execute(
            "SELECT id, conversation_id, umo FROM conversations_v3"
        ).fetchall()

    def _sync_single_conversation(
        self,
        src: sqlite3.Connection,
        *,
        conv_ref: int,
        cid: str,
        umo: str,
        context_limits: dict[str, int],
    ) -> list[CompactionRecord]:
        last_seq = self.store.get_sync_watermark(conv_ref)
        events = src.execute(
            """
            SELECT seq, event_id, type, payload, created_at
            FROM conversation_events
            WHERE conversation_ref = ?
              AND seq > ?
              AND type IN ('turn.started', 'message.appended', 'context.rebased')
            ORDER BY seq ASC
            """,
            (conv_ref, last_seq),
        ).fetchall()
        if not events:
            return []

        parsed_events: list[tuple[int, str, str, dict[str, Any], int]] = []
        turn_kinds: dict[str, str] = {}
        missing_turns: set[str] = set()
        max_seq = last_seq

        for row in events:
            seq = int(row["seq"])
            if seq > max_seq:
                max_seq = seq
            raw_payload = row["payload"]
            payload = (
                json.loads(raw_payload)
                if isinstance(raw_payload, str)
                else (raw_payload or {})
            )
            ev_type = str(row["type"])
            ev_id = str(row["event_id"])
            ev_ts = _parse_utc_timestamp(row["created_at"])
            parsed_events.append((seq, ev_id, ev_type, payload, ev_ts))

            if ev_type == "turn.started":
                trigger = payload.get("trigger") or {}
                turn_kinds[ev_id] = str(trigger.get("kind") or "agent")
            elif ev_type == "message.appended":
                turn_id = payload.get("turn_id")
                if isinstance(turn_id, str) and turn_id not in turn_kinds:
                    missing_turns.add(turn_id)

        if missing_turns:
            placeholders = ",".join("?" for _ in missing_turns)
            extra_rows = src.execute(
                f"""
                SELECT event_id, payload
                FROM conversation_events
                WHERE conversation_ref = ?
                  AND type = 'turn.started'
                  AND event_id IN ({placeholders})
                """,
                (conv_ref, *missing_turns),
            ).fetchall()
            for extra in extra_rows:
                raw_extra = extra["payload"]
                extra_payload = (
                    json.loads(raw_extra)
                    if isinstance(raw_extra, str)
                    else (raw_extra or {})
                )
                trigger = extra_payload.get("trigger") or {}
                turn_kinds[str(extra["event_id"])] = str(trigger.get("kind") or "agent")

        last_non_compaction_input = self.store.get_latest_input_tokens(cid)
        last_summary_usage: dict[str, int] | None = None
        calls: list[LLMCallRecord] = []
        compactions: list[CompactionRecord] = []

        for idx, (_seq, ev_id, ev_type, payload, ev_ts) in enumerate(parsed_events):
            if ev_type == "message.appended":
                usage = payload.get("usage")
                if not isinstance(usage, dict):
                    continue
                input_tokens = int(usage.get("input_tokens") or 0)
                cached_tokens = int(usage.get("cached_input_tokens") or 0)
                output_tokens = int(usage.get("output_tokens") or 0)
                if input_tokens == 0 and cached_tokens == 0 and output_tokens == 0:
                    continue

                if payload.get("purpose") == "compaction":
                    source = "compaction"
                    last_summary_usage = {
                        "input_tokens": input_tokens,
                        "cached_input_tokens": cached_tokens,
                        "output_tokens": output_tokens,
                    }
                else:
                    turn_id = payload.get("turn_id")
                    kind = turn_kinds.get(str(turn_id), "agent") if turn_id else "agent"
                    source = "cron" if kind == "cron" else "user"
                    last_non_compaction_input = input_tokens

                provider_id = str(payload.get("provider_id") or "")
                calls.append(
                    LLMCallRecord(
                        event_id=ev_id,
                        ts=ev_ts,
                        umo=umo,
                        cid=cid,
                        source=source,
                        provider_id=provider_id,
                        model=str(payload.get("model") or ""),
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_tokens,
                        output_tokens=output_tokens,
                        context_limit=int(context_limits.get(provider_id, 0)),
                    )
                )
            elif ev_type == "context.rebased":
                if payload.get("reason") != "compaction":
                    continue
                trigger = "manual" if payload.get("origin") == "plugin" else "auto"
                tokens_after = _find_next_input_tokens(parsed_events, idx + 1)
                if tokens_after is None:
                    tokens_after = _estimate_rebased_tokens(payload.get("messages"))
                compactions.append(
                    CompactionRecord(
                        event_id=ev_id,
                        ts=ev_ts,
                        umo=umo,
                        cid=cid,
                        trigger=trigger,
                        tokens_before=last_non_compaction_input,
                        tokens_after=tokens_after,
                        summary_input_tokens=(
                            last_summary_usage["input_tokens"]
                            if last_summary_usage is not None
                            else None
                        ),
                        summary_cached_tokens=(
                            last_summary_usage["cached_input_tokens"]
                            if last_summary_usage is not None
                            else None
                        ),
                        summary_output_tokens=(
                            last_summary_usage["output_tokens"]
                            if last_summary_usage is not None
                            else None
                        ),
                    )
                )
                last_summary_usage = None

        return self.store.apply_sync_batch(
            conversation_ref=conv_ref,
            last_seq=max_seq,
            calls=calls,
            compactions=compactions,
        )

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
                self.sync_from_astrbot_db,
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
