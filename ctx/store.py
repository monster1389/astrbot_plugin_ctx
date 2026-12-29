"""独立数值统计库：纯领域持久化与时间窗口聚合查询，不依赖 AstrBot 核心。"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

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
class LLMCallRecord:
    """单次 LLM 调用的纯数值计量记录。"""

    event_id: str
    ts: int
    umo: str
    cid: str
    source: str
    provider_id: str
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    context_limit: int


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
        """初始化统计库并确保 WAL 模式与表结构就绪。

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
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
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

    def get_sync_watermark(self, conversation_ref: int) -> int:
        """读取指定对话的增量同步水位线序号。

        Args:
            conversation_ref: 对话内部自增编号。

        Returns:
            已同步的最大事件序号，未同步过则返回 0。
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT last_seq FROM sync_state WHERE conversation_ref = ?",
                (conversation_ref,),
            ).fetchone()
            return int(row["last_seq"]) if row is not None else 0

    def apply_sync_batch(
        self,
        *,
        conversation_ref: int,
        last_seq: int,
        calls: Sequence[LLMCallRecord],
        compactions: Sequence[CompactionRecord],
    ) -> list[CompactionRecord]:
        """在单事务内幂等写入一批调用与压缩记录并推进同步水位线。

        Args:
            conversation_ref: 对话内部自增编号。
            last_seq: 本批次处理到的最大事件序号。
            calls: 待写入的调用记录序列。
            compactions: 待写入的压缩事件序列。

        Returns:
            本批次实际新增入库的压缩事件列表。
        """
        inserted_compactions: list[CompactionRecord] = []
        with self._lock, self._connect() as conn:
            for call in calls:
                conn.execute(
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
                        call.event_id,
                        call.ts,
                        call.umo,
                        call.cid,
                        call.source,
                        call.provider_id,
                        call.model,
                        call.input_tokens,
                        call.cached_input_tokens,
                        call.output_tokens,
                        call.context_limit,
                    ),
                )
            for record in compactions:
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
                if cursor.rowcount == 1:
                    inserted_compactions.append(record)
            conn.execute(
                """
                INSERT INTO sync_state (conversation_ref, last_seq)
                VALUES (?, ?)
                ON CONFLICT(conversation_ref) DO UPDATE SET
                    last_seq = MAX(sync_state.last_seq, excluded.last_seq)
                """,
                (conversation_ref, last_seq),
            )
        return inserted_compactions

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


def current_unix_ts() -> int:
    """返回当前 UTC Unix 秒级时间戳。"""
    return int(time.time())
