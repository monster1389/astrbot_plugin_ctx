"""astrbot_plugin_ctx 用户可感知行为测试。"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import Tool as McpSchemaTool

from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.db.conversation import (
    ConversationAppendResult,
    ConversationConflictError,
    ConversationRevision,
    ConversationSnapshot,
)
from astrbot.core.provider.entities import LLMResponse, TokenUsage
from astrbot.core.provider.func_tool_manager import _PermissionGuardedTool
from astrbot.core.provider.provider import Provider
from data.plugins.astrbot_plugin_ctx.main import AstrBotPluginCtx

ASTRBOT_SCHEMA_SQL = """
CREATE TABLE conversations_v3 (
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    id INTEGER PRIMARY KEY,
    conversation_id VARCHAR NOT NULL UNIQUE,
    platform_id VARCHAR NOT NULL,
    umo VARCHAR NOT NULL,
    title VARCHAR,
    persona_id VARCHAR
);
CREATE TABLE conversation_events (
    conversation_ref INTEGER NOT NULL,
    seq BIGINT NOT NULL,
    event_id VARCHAR NOT NULL UNIQUE,
    type VARCHAR NOT NULL,
    version INTEGER NOT NULL,
    payload JSON,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (conversation_ref, seq)
);
"""


def _init_fake_astrbot_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(ASTRBOT_SCHEMA_SQL)


def _insert_conversation(
    db_path: Path,
    *,
    conv_ref: int,
    cid: str,
    umo: str,
) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conversations_v3 (
                created_at, updated_at, id, conversation_id, platform_id, umo
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, now, conv_ref, cid, umo.split(":", 1)[0], umo),
        )


def _insert_event(
    db_path: Path,
    *,
    conv_ref: int,
    seq: int,
    event_id: str,
    ev_type: str,
    payload: dict[str, Any],
    created_at: datetime,
) -> None:
    ts_str = created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conversation_events (
                conversation_ref, seq, event_id, type, version, payload, created_at
            )
            VALUES (?, ?, ?, ?, 1, ?, ?)
            """,
            (conv_ref, seq, event_id, ev_type, json.dumps(payload), ts_str),
        )


class FakeProvider(Provider):
    """模拟外部 LLM Provider 边界。"""

    def __init__(
        self,
        *,
        provider_id: str = "deepseek/deepseek-flash",
        model: str = "deepseek-flash",
        max_context_tokens: int = 200_000,
        summary_text: str = "Summary of previous work.",
    ) -> None:
        self.provider_config = {
            "id": provider_id,
            "max_context_tokens": max_context_tokens,
        }
        self._model = model
        self.summary_text = summary_text
        self.received_contexts: list[list[Any]] = []

    def get_model(self) -> str:
        """返回模型名称。"""
        return self._model

    def get_current_key(self) -> str:
        """返回占位密钥。"""
        return "test-key"

    async def get_models(self) -> list[str]:
        """返回可用模型列表。"""
        return [self._model]

    def set_key(self, key: str) -> None:
        """忽略测试密钥更新。"""
        return None

    async def text_chat(self, **kwargs: Any) -> LLMResponse:
        """记录摘要请求上下文并返回模拟响应。"""
        self.received_contexts.append(list(kwargs.get("contexts") or []))
        return LLMResponse(
            role="assistant",
            completion_text=self.summary_text,
            usage=TokenUsage(input_other=9500, input_cached=500, output=600),
        )


@dataclass
class FakeConversationStore:
    """模拟 AstrBot ConversationStore 外部存储边界。"""

    conversations: dict[str, dict[str, Any]] = field(default_factory=dict)
    append_calls: list[dict[str, Any]] = field(default_factory=list)
    fail_with_conflict: bool = False

    async def read_for_execution(
        self,
        cid: str,
    ) -> tuple[SimpleNamespace, ConversationSnapshot] | None:
        """返回与真实结构对齐的对话读取结果与快照。"""
        item = self.conversations.get(cid)
        if item is None:
            return None
        conv = SimpleNamespace(
            id=item["ref"],
            conversation_id=cid,
            umo=item["umo"],
            token_usage=item["token_usage"],
        )
        revision = ConversationRevision(head_seq=item["head_seq"], leaf_event_id=item["leaf_id"])
        entries = [{"message": msg} for msg in item["messages"]]
        snapshot = ConversationSnapshot(conv, revision, entries=entries)
        record = SimpleNamespace(
            inner_conversation_id=item["ref"],
            conversation_id=cid,
            user_id=item["umo"],
            token_usage=item["token_usage"],
            revision=revision,
            content=snapshot.messages,
        )
        return record, snapshot

    async def append(
        self,
        cid: str,
        drafts: list[dict[str, Any]],
        *,
        expected_head: Any = None,
        history: list[dict[str, Any]] | None = None,
        reason: str = "legacy_replace",
        origin: str = "unknown",
    ) -> ConversationAppendResult:
        """模拟带乐观锁校验的原子写回。"""
        if self.fail_with_conflict:
            raise ConversationConflictError("stale head")
        item = self.conversations[cid]
        if expected_head is not None and expected_head != item["head_seq"]:
            raise ConversationConflictError("stale head")
        self.append_calls.append(
            {
                "cid": cid,
                "drafts": drafts,
                "expected_head": expected_head,
                "history": history,
                "reason": reason,
                "origin": origin,
            }
        )
        if history is not None:
            item["messages"] = history
        for draft in drafts:
            if draft.get("type") == "conversation.updated":
                payload = draft.get("payload") or {}
                if "token_usage" in payload:
                    item["token_usage"] = int(payload["token_usage"])
        item["head_seq"] += 1
        new_head = f"rebased-{len(self.append_calls)}"
        item["leaf_id"] = new_head
        rebased_event = SimpleNamespace(type="context.rebased", event_id=new_head)
        return ConversationAppendResult(events=[rebased_event], replayed=False)


class FakeContext:
    """模拟 AstrBot Context 外部边界。"""

    def __init__(
        self,
        *,
        provider: FakeProvider,
        conv_store: FakeConversationStore,
        curr_cids: dict[str, str],
        locale: str = "zh-CN",
        strategy: str = "llm_compress",
        tool_schema_mode: str = "full",
    ) -> None:
        self.provider = provider
        self.locale = locale
        self.strategy = strategy
        self.tool_schema_mode = tool_schema_mode
        self.curr_cids = curr_cids
        self.sent_messages: list[tuple[str, str]] = []
        self.active_main: dict[str, object] = {}
        self.agent = SimpleNamespace(
            _runtimes={"builtin": SimpleNamespace(_active_main=self.active_main)}
        )

        async def _get_curr(umo: str) -> str | None:
            return self.curr_cids.get(umo)

        self.conversations = SimpleNamespace(
            get_curr_conversation_id=_get_curr,
            db=SimpleNamespace(conversation_store=conv_store),
        )

    def get_config(self, umo: str | None = None) -> dict[str, Any]:
        """返回当前会话的 AstrBot 原生配置字典。"""
        return {
            "provider_settings": {},
            "agent": {
                "config": {
                    "misc": {"tool_schema_mode": self.tool_schema_mode},
                    "compression": {
                        "overflow_strategy": self.strategy,
                        "keep_recent_ratio": 0.15,
                        "instruction": "",
                        "provider_id": "",
                    },
                }
            },
        }

    async def get_locale(self, umo: str) -> str:
        """返回会话语言代码。"""
        return self.locale

    async def get_using_provider_async(self, umo: str | None = None) -> FakeProvider:
        """返回会话当前模型适配器。"""
        return self.provider

    def get_provider_by_id(self, provider_id: str) -> FakeProvider | None:
        """按 ID 返回模型适配器。"""
        if provider_id == self.provider.provider_config.get("id"):
            return self.provider
        return None

    def get_all_providers(self) -> list[FakeProvider]:
        """返回已注册的模型列表。"""
        return [self.provider]

    async def send_message(self, umo: str, chain: Any) -> bool:
        """记录插件主动发送的消息内容。"""
        text = "".join(getattr(seg, "text", "") for seg in getattr(chain, "chain", []))
        self.sent_messages.append((umo, text))
        return True


class FakeEvent:
    """模拟 AstrBot 消息事件。"""

    def __init__(self, umo: str, message: str, *, admin: bool = True) -> None:
        self.unified_msg_origin = umo
        self._message = message
        self._admin = admin

    def get_message_str(self) -> str:
        """返回原始文本消息。"""
        return self._message

    def is_admin(self) -> bool:
        """返回发送者是否为管理员。"""
        return self._admin

    def plain_result(self, text: str) -> str:
        """直接返回纯文本结果供测试断言。"""
        return text


async def _run_ctx(
    plugin: AstrBotPluginCtx,
    umo: str,
    message: str,
    *,
    admin: bool = True,
) -> str:
    event = FakeEvent(umo, message, admin=admin)
    outputs: list[str] = []
    async for chunk in plugin.ctx(event):
        outputs.append(str(chunk))
    return "\n".join(outputs)


@pytest.mark.asyncio
async def test_default_ctx_usage_windows_and_source_isolation(tmp_path: Path) -> None:
    """验证首次空库回填、/ctx 默认走 cycle 窗口以及多来源隔离统计。"""
    astrbot_db = tmp_path / "data_v4.db"
    _init_fake_astrbot_db(astrbot_db)
    umo = "napcat:FriendMessage:10001"
    cid = "cid-main"
    _insert_conversation(astrbot_db, conv_ref=1, cid=cid, umo=umo)

    now = datetime.now(UTC)
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=1,
        event_id="turn-old",
        ev_type="turn.started",
        payload={"trigger": {"kind": "agent", "umo": umo}},
        created_at=now.replace(hour=0, minute=1, second=0, microsecond=0),
    )
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=2,
        event_id="call-old",
        ev_type="message.appended",
        payload={
            "turn_id": "turn-old",
            "provider_id": "deepseek/deepseek-flash",
            "model": "deepseek-flash",
            "usage": {
                "input_tokens": 50_000,
                "cached_input_tokens": 40_000,
                "output_tokens": 1_000,
            },
        },
        created_at=now.replace(hour=0, minute=2, second=0, microsecond=0),
    )
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=3,
        event_id="call-summary",
        ev_type="message.appended",
        payload={
            "turn_id": "turn-old",
            "purpose": "compaction",
            "provider_id": "deepseek/deepseek-flash",
            "model": "deepseek-flash",
            "usage": {
                "input_tokens": 30_000,
                "cached_input_tokens": 2_000,
                "output_tokens": 500,
            },
        },
        created_at=now.replace(hour=0, minute=3, second=0, microsecond=0),
    )
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=4,
        event_id="rebase-1",
        ev_type="context.rebased",
        payload={"reason": "compaction", "origin": "system", "messages": []},
        created_at=now.replace(hour=0, minute=4, second=0, microsecond=0),
    )
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=5,
        event_id="turn-cron",
        ev_type="turn.started",
        payload={"trigger": {"kind": "cron", "umo": umo}},
        created_at=now.replace(hour=0, minute=5, second=0, microsecond=0),
    )
    _insert_event(
        astrbot_db,
        conv_ref=1,
        seq=6,
        event_id="call-cron",
        ev_type="message.appended",
        payload={
            "turn_id": "turn-cron",
            "provider_id": "deepseek/deepseek-flash",
            "model": "deepseek-flash",
            "usage": {
                "input_tokens": 20_000,
                "cached_input_tokens": 18_000,
                "output_tokens": 400,
            },
        },
        created_at=now.replace(hour=0, minute=6, second=0, microsecond=0),
    )

    conv_store = FakeConversationStore(
        conversations={
            cid: {
                "ref": 1,
                "umo": umo,
                "token_usage": 20_000,
                "head_seq": 4,
                "leaf_id": "rebase-1",
                "messages": [{"role": "user", "content": "hi"}],
            }
        }
    )
    context = FakeContext(
        provider=FakeProvider(max_context_tokens=200_000),
        conv_store=conv_store,
        curr_cids={umo: cid},
    )
    plugin = AstrBotPluginCtx(
        context,
        config={},
        data_dir=tmp_path / "plugin_data",
        astrbot_db_path=astrbot_db,
    )
    await plugin.initialize()

    status_out = await _run_ctx(plugin, umo, "/ctx")
    assert "deepseek-flash · 20.0k / 200.0k (10.0%)" in status_out
    assert "Auto-compact at 164.0k (82.0%)" in status_out
    assert "剩余" not in status_out
    assert "统计窗口" not in status_out
    assert "唤醒来源" not in status_out

    cycle_out = await _run_ctx(plugin, umo, "/ctx usage")
    assert "deepseek-flash · 20.0k / 200.0k (10.0%)" in cycle_out
    assert "当前压缩周期" in cycle_out
    assert "input: 2.0k" in cycle_out
    assert "input(cached): 18.0k" in cycle_out
    assert "output: 400" in cycle_out
    assert "cache hit: 90.0%" in cycle_out
    assert "cron: in 2.0k / cached 18.0k / out 400" in cycle_out
    assert "compaction:" not in cycle_out

    context.locale = "en-US"
    all_out = await _run_ctx(plugin, umo, "/ctx usage all")
    assert "Window: All time" in all_out
    assert "input: 40.0k" in all_out
    assert "input(cached): 60.0k" in all_out
    assert "output: 1.9k" in all_out
    assert "user:" in all_out
    assert "cron:" in all_out
    assert "compaction:" in all_out
    await plugin.terminate()


@pytest.mark.asyncio
async def test_context_grid_persistence_cold_start_and_skills_like(
    tmp_path: Path,
) -> None:
    """验证 10x10 网格校准、冷启动回退、重启持久化与 skills_like 裁剪。"""
    astrbot_db = tmp_path / "data_v4.db"
    _init_fake_astrbot_db(astrbot_db)
    umo = "napcat:FriendMessage:20002"
    cid = "cid-grid"
    data_dir = tmp_path / "plugin_data"

    messages = [
        {
            "role": "user",
            "content": "Our previous history conversation summary: completed phase 1.",
        },
        {
            "role": "assistant",
            "content": "Acknowledged the summary of our previous conversation history.",
        },
        {"role": "user", "content": "请分析当前日志并调用检索工具。" * 20},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_docs", "arguments": '{"q":"ctx"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result " * 400},
        {"role": "assistant", "content": "已完成排查，核心结论如下。" * 30},
    ]
    conv_store = FakeConversationStore(
        conversations={
            cid: {
                "ref": 2,
                "umo": umo,
                "token_usage": 100_000,
                "head_seq": 1,
                "leaf_id": "ev-1",
                "messages": messages,
            }
        }
    )
    context = FakeContext(
        provider=FakeProvider(max_context_tokens=200_000),
        conv_store=conv_store,
        curr_cids={umo: cid},
        tool_schema_mode="full",
    )
    plugin = AstrBotPluginCtx(
        context,
        config={},
        data_dir=data_dir,
        astrbot_db_path=astrbot_db,
    )

    cold_out = await _run_ctx(plugin, umo, "/ctx context")
    assert "System & Tools (estimated)" in cold_out
    grid_lines = [
        line
        for line in cold_out.splitlines()
        if line and set(line) <= {"🟨", "🟦", "🟩", "🟫"}
    ]
    assert len(grid_lines) == 10
    assert all(len(line) == 10 for line in grid_lines)

    huge_params = {
        "type": "object",
        "properties": {
            f"field_{i}": {"type": "string", "description": "verbose schema " * 20}
            for i in range(15)
        },
    }
    normal_tool = FunctionTool(
        name="local_search",
        description="Search local documents",
        parameters=huge_params,
    )
    mcp_tool = MCPTool(
        mcp_tool=McpSchemaTool(
            name="mcp_query",
            description="Query MCP server",
            inputSchema={"type": "object", "properties": {"id": {"type": "string"}}},
        ),
        mcp_client=SimpleNamespace(),
        mcp_server_name="demo",
    )
    original_prompt = (
        "You are a helpful assistant.\n"
        "<skills_instructions>\nSkill A: do something useful.\n</skills_instructions>"
    )
    req = SimpleNamespace(
        system_prompt=original_prompt,
        func_tool=ToolSet([normal_tool, _PermissionGuardedTool(mcp_tool, SimpleNamespace())]),
    )
    await plugin.on_llm_request(FakeEvent(umo, "hi"), req)
    assert req.system_prompt == original_prompt
    assert len(req.func_tool.tools) == 2

    restarted_plugin = AstrBotPluginCtx(
        context,
        config={},
        data_dir=data_dir,
        astrbot_db_path=astrbot_db,
    )
    full_out = await _run_ctx(restarted_plugin, umo, "/ctx context")
    assert "System prompt:" in full_out
    assert "Built-in / Plugin tools:" in full_out
    assert "MCP tools:" in full_out
    assert "Skills:" in full_out
    assert "Compaction summary:" in full_out
    assert all(not line.startswith("  - ") for line in full_out.splitlines())
    assert "MCP tools: 0 (" not in full_out
    full_match = re.search(r"Built-in / Plugin tools: ([0-9.]+)([kM]?)", full_out)
    assert full_match is not None
    full_val = float(full_match.group(1)) * (1000 if full_match.group(2) == "k" else 1)

    context.tool_schema_mode = "skills_like"
    await restarted_plugin.on_llm_request(FakeEvent(umo, "hi"), req)
    light_out = await _run_ctx(restarted_plugin, umo, "/ctx context")
    light_match = re.search(r"Built-in / Plugin tools: ([0-9.]+)([kM]?)", light_out)
    assert light_match is not None
    light_val = float(light_match.group(1)) * (
        1000 if light_match.group(2) == "k" else 1
    )
    assert light_val < full_val


@pytest.mark.asyncio
async def test_auto_compaction_notification_and_idempotency(tmp_path: Path) -> None:
    """验证原生自动压缩在 turn 结束时增量同步并按开关去重提醒。"""
    astrbot_db = tmp_path / "data_v4.db"
    _init_fake_astrbot_db(astrbot_db)
    umo = "napcat:FriendMessage:30003"
    cid = "cid-auto"
    _insert_conversation(astrbot_db, conv_ref=3, cid=cid, umo=umo)

    now = datetime.now(UTC)
    _insert_event(
        astrbot_db,
        conv_ref=3,
        seq=1,
        event_id="ev-before",
        ev_type="message.appended",
        payload={
            "provider_id": "deepseek/deepseek-flash",
            "model": "deepseek-flash",
            "usage": {
                "input_tokens": 211_400,
                "cached_input_tokens": 200_000,
                "output_tokens": 300,
            },
        },
        created_at=now,
    )
    _insert_event(
        astrbot_db,
        conv_ref=3,
        seq=2,
        event_id="ev-rebase",
        ev_type="context.rebased",
        payload={"reason": "compaction", "origin": "system", "messages": []},
        created_at=now,
    )
    _insert_event(
        astrbot_db,
        conv_ref=3,
        seq=3,
        event_id="ev-after",
        ev_type="message.appended",
        payload={
            "provider_id": "deepseek/deepseek-flash",
            "model": "deepseek-flash",
            "usage": {
                "input_tokens": 48_400,
                "cached_input_tokens": 10_000,
                "output_tokens": 200,
            },
        },
        created_at=now,
    )

    context = FakeContext(
        provider=FakeProvider(),
        conv_store=FakeConversationStore(),
        curr_cids={umo: cid},
    )
    plugin = AstrBotPluginCtx(
        context,
        config={"notify_auto_compact": True},
        data_dir=tmp_path / "data_notify",
        astrbot_db_path=astrbot_db,
    )
    ev = FakeEvent(umo, "chat")
    await plugin.on_agent_begin(ev, None)
    await plugin.on_agent_done(ev, None, None)
    await plugin.on_agent_done(ev, None, None)

    assert len(context.sent_messages) == 1
    assert context.sent_messages[0] == (umo, "已自动压缩：211.4k → 48.4k")

    silent_context = FakeContext(
        provider=FakeProvider(),
        conv_store=FakeConversationStore(),
        curr_cids={umo: cid},
    )
    silent_plugin = AstrBotPluginCtx(
        silent_context,
        config={"notify_auto_compact": False},
        data_dir=tmp_path / "data_silent",
        astrbot_db_path=astrbot_db,
    )
    await silent_plugin.on_agent_done(ev, None, None)
    assert silent_context.sent_messages == []


@pytest.mark.asyncio
async def test_permissions_for_admin_and_non_admin_read_config(
    tmp_path: Path,
) -> None:
    """验证普通成员读取权限开关与 /ctx compact 始终仅限管理员。"""
    astrbot_db = tmp_path / "data_v4.db"
    _init_fake_astrbot_db(astrbot_db)
    umo = "napcat:GroupMessage:40004"
    cid = "cid-perm"
    conv_store = FakeConversationStore(
        conversations={
            cid: {
                "ref": 4,
                "umo": umo,
                "token_usage": 12_000,
                "head_seq": 1,
                "leaf_id": "h1",
                "messages": [{"role": "user", "content": "hello"}],
            }
        }
    )
    context = FakeContext(
        provider=FakeProvider(),
        conv_store=conv_store,
        curr_cids={umo: cid},
    )

    locked = AstrBotPluginCtx(
        context,
        config={"allow_non_admin_read": False},
        data_dir=tmp_path / "locked",
        astrbot_db_path=astrbot_db,
    )
    assert "🚫" in await _run_ctx(locked, umo, "/ctx", admin=False)
    assert "🚫" in await _run_ctx(locked, umo, "/ctx context", admin=False)
    assert "🚫" in await _run_ctx(locked, umo, "/ctx compact", admin=False)

    readable = AstrBotPluginCtx(
        context,
        config={"allow_non_admin_read": True},
        data_dir=tmp_path / "readable",
        astrbot_db_path=astrbot_db,
    )
    assert "deepseek-flash" in await _run_ctx(readable, umo, "/ctx", admin=False)
    assert "Free space" in await _run_ctx(readable, umo, "/ctx context", admin=False)
    assert "🚫" in await _run_ctx(readable, umo, "/ctx compact", admin=False)


@pytest.mark.asyncio
async def test_manual_compact_guards_focus_and_atomic_writeback(
    tmp_path: Path,
) -> None:
    """验证手动压缩策略检查、并发守卫、关注重点追加与乐观锁写回。"""
    astrbot_db = tmp_path / "data_v4.db"
    _init_fake_astrbot_db(astrbot_db)
    umo = "napcat:FriendMessage:50005"
    cid = "cid-compact"

    multi_round_messages = [
        {"role": "user", "content": "第一轮讨论数据库迁移。" * 30},
        {"role": "assistant", "content": "这是第一轮迁移设计方案。" * 30},
        {"role": "user", "content": "第二轮讨论索引和回滚。" * 30},
        {"role": "assistant", "content": "这是第二轮索引回滚方案。" * 30},
        {"role": "user", "content": "第三轮确认最终上线步骤。"},
        {"role": "assistant", "content": "已确认上线检查清单。"},
        {"role": "user", "content": "temporary injected text", "_no_save": True},
    ]
    conv_store = FakeConversationStore(
        conversations={
            cid: {
                "ref": 5,
                "umo": umo,
                "token_usage": 80_000,
                "head_seq": 10,
                "leaf_id": "head-v1",
                "messages": list(multi_round_messages),
            }
        }
    )
    provider = FakeProvider()
    context = FakeContext(
        provider=provider,
        conv_store=conv_store,
        curr_cids={umo: cid},
        strategy="truncate_by_turns",
    )
    plugin = AstrBotPluginCtx(
        context,
        config={},
        data_dir=tmp_path / "plugin_data",
        astrbot_db_path=astrbot_db,
    )

    disabled_out = await _run_ctx(plugin, umo, "/ctx compact")
    assert "llm_compress" in disabled_out
    assert conv_store.append_calls == []
    assert context.sent_messages == []

    context.strategy = "llm_compress"
    context.active_main[umo] = object()
    busy_out = await _run_ctx(plugin, umo, "/ctx compact")
    assert "正在执行" in busy_out
    assert context.sent_messages == []
    context.active_main.pop(umo)

    conv_store.fail_with_conflict = True
    conflict_out = await _run_ctx(plugin, umo, "/ctx compact")
    assert "正在执行" in conflict_out
    conv_store.fail_with_conflict = False

    ok_out = await _run_ctx(plugin, umo, "/ctx compact 保留数据库迁移方案")
    assert (umo, "正在压缩上下文，请稍候...") in context.sent_messages
    assert "✅" in ok_out
    assert "80.0k →" in ok_out
    assert "in 9.5k / cached 500 / out 600" in ok_out
    assert len(conv_store.append_calls) == 1
    write = conv_store.append_calls[0]
    assert write["expected_head"] == 10
    assert write["reason"] == "compaction"
    assert write["origin"] == "plugin"
    last_msg = provider.received_contexts[-1][-1]
    summary_prompt = str(last_msg["content"] if isinstance(last_msg, dict) else last_msg.content)
    assert "保留数据库迁移方案" in summary_prompt
    assert all(
        "temporary injected text" not in str(m) for m in provider.received_contexts[-1]
    )
    after_status = await _run_ctx(plugin, umo, "/ctx")
    assert "80.0k /" not in after_status

    conv_store.conversations[cid]["messages"] = [
        {"role": "user", "content": "只有一句"}
    ]
    noop_out = await _run_ctx(plugin, umo, "/ctx compact")
    assert "未执行压缩" in noop_out
    assert len(conv_store.append_calls) == 1
