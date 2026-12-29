"""独立数值统计库、水位线增量同步与窗口聚合查询。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.message import Message

VALID_WINDOWS = ("cycle", "today", "week", "all")
VALID_SOURCES = ("user", "cron", "compaction")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    ts INTEGER NOT NULL,
    umo TEXT NOT NULL,
    cid TEXT NOT NULL,
    source TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    context_limit INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_umo_ts ON llm_calls (umo, ts);
CREATE INDEX IF NOT EXISTS idx_llm_calls_cid_ts ON llm_calls (cid, ts);

CREATE TABLE IF NOT EXISTS compaction_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    ts INTEGER NOT NULL,
    umo TEXT NOT NULL,
    cid TEXT NOT NULL,
    trigger TEXT NOT NULL,
    tokens_before INTEGER NOT NULL,
    tokens_after INTEGER NOT NULL,
    summary_input_tokens INTEGER,
    summary_cached_tokens INTEGER,
    summary_output_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS idx_compaction_events_cid_ts
    ON compaction_events (cid, ts);

CREATE TABLE IF NOT EXISTS prefix_snapshots (
    umo TEXT PRIMARY KEY,
    system_tokens INTEGER NOT NULL,
    builtin_tools_tokens INTEGER NOT NULL,
    mcp_tools_tokens INTEGER NOT NULL,
    skills_tokens INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_state (
    conversation_ref INTEGER PRIMARY KEY,
    last_seq INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class PrefixSnapshot:
    """单会话最近一次请求的静态前缀估算快照。"""

    system_tokens: int
    builtin_tools_tokens: int
    mcp_tools_tokens: int
    skills_tokens: int
    updated_at: int

    @property
    def total_tokens(self) -> int:
        """返回四项静态前缀估算总和。"""
        return (
            self.system_tokens
            + self.builtin_tools_tokens
            + self.mcp_tools_tokens
            + self.skills_tokens
        )


@dataclass(frozen=True)
class CompactionRecord:
    """一次上下文压缩事件的数值记录。"""

    event_id: str
    ts: int
    umo: str
    cid: str
    trigger: str
    tokens_before: int
    tokens_after: int
    summary_input_tokens: int | None = None
    summary_cached_tokens: int | None = None
    summary_output_tokens: int | None = None


@dataclass(frozen=True)
class SourceUsage:
    """按唤醒来源汇总的 Token 统计。"""

    source: str
    input_uncached: int
    input_cached: int
    output_tokens: int

    @property
    def total_input(self) -> int:
        """返回该来源的总输入 Token。"""
        return self.input_uncached + self.input_cached

    @property
    def has_activity(self) -> bool:
        """返回该来源是否有非零统计。"""
        return (self.input_uncached + self.input_cached + self.output_tokens) > 0


@dataclass(frozen=True)
class UsageSummary:
    """指定统计窗口内的用量聚合结果。"""

    window: str
    input_uncached: int
    input_cached: int
    output_tokens: int
    by_source: dict[str, SourceUsage]

    @property
    def total_input(self) -> int:
        """返回窗口内总输入 Token。"""
        return self.input_uncached + self.input_cached

    @property
    def cache_hit_rate(self) -> float:
        """返回窗口内输入缓存命中率，范围 0.0 到 1.0。"""
        if self.total_input <= 0:
            return 0.0
        return self.input_cached / self.total_input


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


def _extract_raw_messages(raw_messages: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_messages, list):
        return []
    result: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        msg = item.get("message") if "message" in item else item
        if isinstance(msg, dict) and msg.get("role") and not msg.get("_no_save"):
            result.append(msg)
    return result


def _estimate_rebased_tokens(raw_messages: Any) -> int:
    messages = _extract_raw_messages(raw_messages)
    if not messages:
        return 0
    parsed = [Message.model_validate(item) for item in messages]
    return EstimateTokenCounter().count_tokens(parsed)


def _window_start_ts(window: str, now: datetime) -> int:
    local_now = now.astimezone()
    if window == "today":
        start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        return int(start.timestamp())
    if window == "week":
        day_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        week_start = day_start - timedelta(days=day_start.weekday())
        return int(week_start.timestamp())
    if window == "all":
        return 0
    raise ValueError(f"Unsupported usage window: {window}")


class UsageStore:
    """基于 SQLite WAL 的插件独立统计库。"""

    def __init__(self, db_path: Path) -> None:
        """初始化统计库并确保表结构就绪。

        Args:
            db_path: `usage_stats.db` 文件路径。
        """
        self.db_path = db_path
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def is_empty(self) -> bool:
        """检查统计库是否尚未写入任何同步记录。

        Returns:
            当调用表、压缩表与同步水位线表均为空时返回 True。
        """
        with self._lock, self._connect() as conn:
            for table in ("llm_calls", "compaction_events", "sync_state"):
                row = conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                if row is not None:
                    return False
            return True

    def save_prefix_snapshot(self, umo: str, snapshot: PrefixSnapshot) -> None:
        """写入或更新指定会话的静态前缀快照。

        Args:
            umo: 会话标识。
            snapshot: 四项静态前缀估算整数与时间戳。
        """
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prefix_snapshots (
                    umo,
                    system_tokens,
                    builtin_tools_tokens,
                    mcp_tools_tokens,
                    skills_tokens,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(umo) DO UPDATE SET
                    system_tokens = excluded.system_tokens,
                    builtin_tools_tokens = excluded.builtin_tools_tokens,
                    mcp_tools_tokens = excluded.mcp_tools_tokens,
                    skills_tokens = excluded.skills_tokens,
                    updated_at = excluded.updated_at
                """,
                (
                    umo,
                    snapshot.system_tokens,
                    snapshot.builtin_tools_tokens,
                    snapshot.mcp_tools_tokens,
                    snapshot.skills_tokens,
                    snapshot.updated_at,
                ),
            )

    def get_prefix_snapshot(self, umo: str) -> PrefixSnapshot | None:
        """读取指定会话持久化的静态前缀快照。

        Args:
            umo: 会话标识。

        Returns:
            存在时返回 PrefixSnapshot，否则返回 None。
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    system_tokens,
                    builtin_tools_tokens,
                    mcp_tools_tokens,
                    skills_tokens,
                    updated_at
                FROM prefix_snapshots
                WHERE umo = ?
                """,
                (umo,),
            ).fetchone()
            if row is None:
                return None
            return PrefixSnapshot(
                system_tokens=int(row["system_tokens"]),
                builtin_tools_tokens=int(row["builtin_tools_tokens"]),
                mcp_tools_tokens=int(row["mcp_tools_tokens"]),
                skills_tokens=int(row["skills_tokens"]),
                updated_at=int(row["updated_at"]),
            )

    def record_compaction(self, record: CompactionRecord) -> bool:
        """幂等写入一条压缩事件记录。

        Args:
            record: 压缩事件数据。

        Returns:
            实际新增写入返回 True，已存在忽略返回 False。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO compaction_events (
                    event_id,
                    ts,
                    umo,
                    cid,
                    trigger,
                    tokens_before,
                    tokens_after,
                    summary_input_tokens,
                    summary_cached_tokens,
                    summary_output_tokens
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.event_id,
                    record.ts,
                    record.umo,
                    record.cid,
                    record.trigger,
                    record.tokens_before,
                    record.tokens_after,
                    record.summary_input_tokens,
                    record.summary_cached_tokens,
                    record.summary_output_tokens,
                ),
            )
            return cursor.rowcount == 1

    def get_latest_input_tokens(self, cid: str) -> int:
        """返回指定对话最近一次非压缩调用的输入 Token 数。

        Args:
            cid: 对话 ID。

        Returns:
            最近一次调用的 input_tokens，无记录时返回 0。
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT input_tokens
                FROM llm_calls
                WHERE cid = ? AND source != 'compaction'
                ORDER BY ts DESC, id DESC
                LIMIT 1
                """,
                (cid,),
            ).fetchone()
            return int(row["input_tokens"]) if row is not None else 0

    def query_usage(
        self,
        umo: str,
        window: str,
        *,
        cid: str | None = None,
        now: datetime | None = None,
    ) -> UsageSummary:
        """按时间窗口汇总指定会话的 Token 用量。

        Args:
            umo: 会话标识。
            window: 统计窗口，支持 cycle / today / week / all。
            cid: 当前对话 ID，window 为 cycle 时用于定位最近一次压缩。
            now: 可选当前时间，便于测试注入；默认使用当前本地时间。

        Returns:
            窗口内的汇总指标及按唤醒来源拆分的明细。

        Raises:
            ValueError: 传入不支持的统计窗口名称时抛出。
        """
        if window not in VALID_WINDOWS:
            raise ValueError(f"Unsupported usage window: {window}")

        current_time = now if now is not None else datetime.now().astimezone()
        with self._lock, self._connect() as conn:
            if window == "cycle":
                since_ts = self._get_last_compaction_ts(conn, umo=umo, cid=cid)
                if cid is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            source,
                            SUM(MAX(0, input_tokens - cached_input_tokens))
                                AS input_uncached,
                            SUM(cached_input_tokens) AS input_cached,
                            SUM(output_tokens) AS output_tokens
                        FROM llm_calls
                        WHERE cid = ? AND ts > ?
                        GROUP BY source
                        """,
                        (cid, since_ts),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            source,
                            SUM(MAX(0, input_tokens - cached_input_tokens))
                                AS input_uncached,
                            SUM(cached_input_tokens) AS input_cached,
                            SUM(output_tokens) AS output_tokens
                        FROM llm_calls
                        WHERE umo = ? AND ts > ?
                        GROUP BY source
                        """,
                        (umo, since_ts),
                    ).fetchall()
            else:
                since_ts = _window_start_ts(window, current_time)
                rows = conn.execute(
                    """
                    SELECT
                        source,
                        SUM(MAX(0, input_tokens - cached_input_tokens))
                            AS input_uncached,
                        SUM(cached_input_tokens) AS input_cached,
                        SUM(output_tokens) AS output_tokens
                    FROM llm_calls
                    WHERE umo = ? AND ts >= ?
                    GROUP BY source
                    """,
                    (umo, since_ts),
                ).fetchall()

        by_source: dict[str, SourceUsage] = {
            source: SourceUsage(source, 0, 0, 0) for source in VALID_SOURCES
        }
        total_uncached = 0
        total_cached = 0
        total_output = 0
        for row in rows:
            source = str(row["source"])
            uncached = int(row["input_uncached"] or 0)
            cached = int(row["input_cached"] or 0)
            output = int(row["output_tokens"] or 0)
            by_source[source] = SourceUsage(source, uncached, cached, output)
            total_uncached += uncached
            total_cached += cached
            total_output += output

        return UsageSummary(
            window=window,
            input_uncached=total_uncached,
            input_cached=total_cached,
            output_tokens=total_output,
            by_source=by_source,
        )

    def _get_last_compaction_ts(
        self,
        conn: sqlite3.Connection,
        *,
        umo: str,
        cid: str | None,
    ) -> int:
        if cid is not None:
            row = conn.execute(
                "SELECT MAX(ts) AS last_ts FROM compaction_events WHERE cid = ?",
                (cid,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT MAX(ts) AS last_ts FROM compaction_events WHERE umo = ?",
                (umo,),
            ).fetchone()
        if row is None or row["last_ts"] is None:
            return -1
        return int(row["last_ts"])

    def sync_from_astrbot_db(
        self,
        astrbot_db_path: Path,
        *,
        umo: str | None = None,
        cid: str | None = None,
        context_limits: dict[str, int] | None = None,
    ) -> list[CompactionRecord]:
        """按水位线增量同步 AstrBot `data_v4.db` 中的调用与压缩事件。

        Args:
            astrbot_db_path: AstrBot 核心 SQLite 数据库路径。
            umo: 仅同步该会话标识下的对话；为 None 时不按会话过滤。
            cid: 仅同步该对话 ID；为 None 时不按对话过滤。
            context_limits: 可选 provider_id 到上下文上限的映射表。

        Returns:
            本次同步中新增入库的压缩事件列表。
        """
        if not astrbot_db_path.exists():
            raise FileNotFoundError(f"AstrBot database not found: {astrbot_db_path}")

        limits = context_limits or {}
        src_uri = f"file:{astrbot_db_path}?mode=ro"
        src = sqlite3.connect(src_uri, uri=True, timeout=5.0)
        src.row_factory = sqlite3.Row
        try:
            conversations = self._load_source_conversations(src, umo=umo, cid=cid)
            if not conversations:
                return []

            new_compactions: list[CompactionRecord] = []
            with self._lock, self._connect() as dst:
                for conv in conversations:
                    conv_ref = int(conv["id"])
                    conv_cid = str(conv["conversation_id"])
                    conv_umo = str(conv["umo"])
                    compactions = self._sync_single_conversation(
                        src,
                        dst,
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
        dst: sqlite3.Connection,
        *,
        conv_ref: int,
        cid: str,
        umo: str,
        context_limits: dict[str, int],
    ) -> list[CompactionRecord]:
        state_row = dst.execute(
            "SELECT last_seq FROM sync_state WHERE conversation_ref = ?",
            (conv_ref,),
        ).fetchone()
        last_seq = int(state_row["last_seq"]) if state_row is not None else 0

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
                kind = str(trigger.get("kind") or "agent")
                turn_kinds[ev_id] = kind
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

        prev_row = dst.execute(
            """
            SELECT input_tokens
            FROM llm_calls
            WHERE cid = ? AND source != 'compaction'
            ORDER BY ts DESC, id DESC
            LIMIT 1
            """,
            (cid,),
        ).fetchone()
        last_non_compaction_input = (
            int(prev_row["input_tokens"]) if prev_row is not None else 0
        )
        last_summary_usage: dict[str, int] | None = None
        new_compactions: list[CompactionRecord] = []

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

                purpose = payload.get("purpose")
                if purpose == "compaction":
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
                model = str(payload.get("model") or "")
                context_limit = int(context_limits.get(provider_id, 0))

                dst.execute(
                    """
                    INSERT OR IGNORE INTO llm_calls (
                        event_id,
                        ts,
                        umo,
                        cid,
                        source,
                        provider_id,
                        model,
                        input_tokens,
                        cached_input_tokens,
                        output_tokens,
                        context_limit
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev_id,
                        ev_ts,
                        umo,
                        cid,
                        source,
                        provider_id,
                        model,
                        input_tokens,
                        cached_tokens,
                        output_tokens,
                        context_limit,
                    ),
                )
            elif ev_type == "context.rebased":
                if payload.get("reason") != "compaction":
                    continue
                trigger = "manual" if payload.get("origin") == "plugin" else "auto"
                tokens_after = self._find_next_input_tokens(parsed_events, idx + 1)
                if tokens_after is None:
                    tokens_after = _estimate_rebased_tokens(payload.get("messages"))
                summary_in = (
                    last_summary_usage["input_tokens"]
                    if last_summary_usage is not None
                    else None
                )
                summary_cached = (
                    last_summary_usage["cached_input_tokens"]
                    if last_summary_usage is not None
                    else None
                )
                summary_out = (
                    last_summary_usage["output_tokens"]
                    if last_summary_usage is not None
                    else None
                )
                record = CompactionRecord(
                    event_id=ev_id,
                    ts=ev_ts,
                    umo=umo,
                    cid=cid,
                    trigger=trigger,
                    tokens_before=last_non_compaction_input,
                    tokens_after=tokens_after,
                    summary_input_tokens=summary_in,
                    summary_cached_tokens=summary_cached,
                    summary_output_tokens=summary_out,
                )
                cursor = dst.execute(
                    """
                    INSERT OR IGNORE INTO compaction_events (
                        event_id,
                        ts,
                        umo,
                        cid,
                        trigger,
                        tokens_before,
                        tokens_after,
                        summary_input_tokens,
                        summary_cached_tokens,
                        summary_output_tokens
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.event_id,
                        record.ts,
                        record.umo,
                        record.cid,
                        record.trigger,
                        record.tokens_before,
                        record.tokens_after,
                        record.summary_input_tokens,
                        record.summary_cached_tokens,
                        record.summary_output_tokens,
                    ),
                )
                if cursor.rowcount == 1:
                    new_compactions.append(record)
                last_summary_usage = None

        dst.execute(
            """
            INSERT INTO sync_state (conversation_ref, last_seq)
            VALUES (?, ?)
            ON CONFLICT(conversation_ref) DO UPDATE SET last_seq = excluded.last_seq
            """,
            (conv_ref, max_seq),
        )
        return new_compactions

    def _find_next_input_tokens(
        self,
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


def current_unix_ts() -> int:
    """返回当前 UTC Unix 秒级时间戳。"""
    return int(time.time())
