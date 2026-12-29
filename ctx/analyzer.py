"""活跃上下文分类拆解、静态前缀估算与真实 Token 等比校准。"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from astrbot.core.agent.context.round_utils import split_into_rounds
from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.message import Message
from astrbot.core.resource_settings import tool_ref

from .store import PrefixSnapshot, current_unix_ts

DEFAULT_COMPACT_THRESHOLD = 0.82
SUMMARY_USER_PREFIX = "Our previous history conversation summary:"
SUMMARY_ASSISTANT_ACK = (
    "Acknowledged the summary of our previous conversation history."
)
_SKILLS_BLOCK_RE = re.compile(
    r"<skills_instructions>.*?</skills_instructions>",
    re.DOTALL,
)


@dataclass(frozen=True)
class MessageBreakdownItem:
    """单条活跃消息的定位索引与 Token 估算明细。"""

    round_index: int
    msg_index: int
    role: str
    category: str
    raw_tokens: int
    calibrated_tokens: int


@dataclass(frozen=True)
class ContextBreakdown:
    """当前活跃上下文的分项拆解与校准结果。"""

    model: str
    total_tokens: int
    max_context_tokens: int
    compact_threshold: float
    has_prefix_snapshot: bool
    system_prompt_tokens: int
    builtin_tools_tokens: int
    mcp_tools_tokens: int
    skills_tokens: int
    estimated_prefix_tokens: int
    tool_io_tokens: int
    compaction_summary_tokens: int
    user_messages_tokens: int
    assistant_responses_tokens: int
    items: list[MessageBreakdownItem]

    @property
    def system_and_tools_total(self) -> int:
        """返回系统提示词、工具定义与技能的合计 Token。"""
        if not self.has_prefix_snapshot:
            return self.estimated_prefix_tokens + self.system_prompt_tokens
        return (
            self.system_prompt_tokens
            + self.builtin_tools_tokens
            + self.mcp_tools_tokens
            + self.skills_tokens
        )

    @property
    def conversation_total(self) -> int:
        """返回压缩摘要、用户消息与助手回复的合计 Token。"""
        return (
            self.compaction_summary_tokens
            + self.user_messages_tokens
            + self.assistant_responses_tokens
        )

    @property
    def free_space_tokens(self) -> int:
        """返回上下文窗口剩余可用 Token。"""
        return max(0, self.max_context_tokens - self.total_tokens)

    @property
    def compact_trigger_tokens(self) -> int:
        """返回自动压缩触发阈值对应的 Token 数。"""
        return int(self.max_context_tokens * self.compact_threshold)

    @property
    def usage_ratio(self) -> float:
        """返回当前上下文占用比例。"""
        if self.max_context_tokens <= 0:
            return 0.0
        return self.total_tokens / self.max_context_tokens


def _count_text_tokens(counter: EstimateTokenCounter, text: str) -> int:
    if not text:
        return 0
    return counter.count_tokens([Message(role="user", content=text)])


def _serialize_tool_schema(tool: Any, *, light_mode: bool) -> str:
    params = (
        {"type": "object", "properties": {}}
        if light_mode
        else (tool.parameters or {"type": "object", "properties": {}})
    )
    payload = {
        "name": getattr(tool, "name", ""),
        "description": getattr(tool, "description", "") or "",
        "parameters": params,
    }
    return json.dumps(payload, ensure_ascii=False)


def estimate_prefix_snapshot(
    system_prompt: str | None,
    func_tool: Any | None,
    *,
    tool_schema_mode: str = "full",
    now_ts: int | None = None,
) -> PrefixSnapshot:
    """只读估算系统提示词、工具定义与技能说明的 Token 构成。

    Args:
        system_prompt: 本次请求的系统提示词全文。
        func_tool: 本次请求挂载的 ToolSet 对象，可为 None。
        tool_schema_mode: 工具定义模式，支持 full 与 skills_like。
        now_ts: 可选 Unix 秒级时间戳，默认取当前时间。

    Returns:
        包含四项静态前缀估算整数的 PrefixSnapshot。
    """
    counter = EstimateTokenCounter()
    raw_prompt = system_prompt or ""
    skills_blocks = _SKILLS_BLOCK_RE.findall(raw_prompt)
    skills_text = "\n".join(skills_blocks)
    plain_system_prompt = _SKILLS_BLOCK_RE.sub("", raw_prompt).strip()

    system_tokens = _count_text_tokens(counter, plain_system_prompt)
    skills_tokens = _count_text_tokens(counter, skills_text)

    builtin_tools_tokens = 0
    mcp_tools_tokens = 0
    light_mode = tool_schema_mode == "skills_like"
    tools = getattr(func_tool, "tools", None) if func_tool is not None else None
    if tools:
        for tool in tools:
            if hasattr(tool, "active") and not tool.active:
                continue
            schema_text = _serialize_tool_schema(tool, light_mode=light_mode)
            tokens = _count_text_tokens(counter, schema_text)
            if tool_ref(tool).source == "mcp":
                mcp_tools_tokens += tokens
            else:
                builtin_tools_tokens += tokens

    return PrefixSnapshot(
        system_tokens=system_tokens,
        builtin_tools_tokens=builtin_tools_tokens,
        mcp_tools_tokens=mcp_tools_tokens,
        skills_tokens=skills_tokens,
        updated_at=now_ts if now_ts is not None else current_unix_ts(),
    )


def _extract_message_text(msg: Message) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts)
    return ""


def _scale_buckets(raw_values: list[int], target_total: int) -> list[int]:
    raw_sum = sum(raw_values)
    if target_total <= 0 or raw_sum <= 0:
        return list(raw_values)

    exact = [value * target_total / raw_sum for value in raw_values]
    floored = [int(value) for value in exact]
    remainder = target_total - sum(floored)
    if remainder <= 0:
        return floored

    ranked = sorted(
        range(len(raw_values)),
        key=lambda idx: (exact[idx] - floored[idx], raw_values[idx]),
        reverse=True,
    )
    for idx in ranked[:remainder]:
        floored[idx] += 1
    return floored


def coerce_messages(raw_messages: Sequence[dict[str, Any] | Message]) -> list[Message]:
    """过滤临时 _no_save 消息并规范化为 Message 列表。

    Args:
        raw_messages: 原始消息列表，支持字典或 Message 对象。

    Returns:
        不含 _no_save 临时消息的 Message 列表。
    """
    result: list[Message] = []
    for item in raw_messages:
        if isinstance(item, Message):
            if not item._no_save:
                result.append(item)
            continue
        if isinstance(item, dict) and item.get("role") and not item.get("_no_save"):
            result.append(Message.model_validate(item))
    return result


def analyze_context(
    raw_messages: Sequence[dict[str, Any] | Message],
    *,
    token_usage: int,
    max_context_tokens: int,
    model: str,
    prefix_snapshot: PrefixSnapshot | None,
    compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
) -> ContextBreakdown:
    """拆解活跃上下文各分类 Token 并用真实 token_usage 等比校准。

    Args:
        raw_messages: 活跃上下文消息列表，支持字典或 Message 对象。
        token_usage: API 返回的真实上下文输入 Token；为 0 时使用纯估算值。
        max_context_tokens: 模型上下文上限。
        model: 当前会话使用的模型名。
        prefix_snapshot: 持久化的静态前缀快照；从未请求过的冷启动会话为 None。
        compact_threshold: 自动压缩触发阈值比例，默认 0.82。

    Returns:
        包含分类统计与逐条消息索引的 ContextBreakdown。
    """
    counter = EstimateTokenCounter()
    messages = coerce_messages(raw_messages)
    rounds = split_into_rounds(messages)

    inline_system_tokens = 0
    tool_io_raw = 0
    summary_raw = 0
    user_raw = 0
    assistant_raw = 0

    raw_items: list[tuple[int, int, str, str, int]] = []
    msg_index = 0
    expect_summary_ack = False

    for round_index, rnd in enumerate(rounds):
        for seg in rnd:
            if not isinstance(seg, Message):
                continue
            total_msg_tokens = counter.count_tokens([seg])
            text = _extract_message_text(seg).strip()

            if seg.role == "system":
                category = "system_prompt"
                inline_system_tokens += total_msg_tokens
                expect_summary_ack = False
            elif seg.role == "tool":
                category = "tool_io"
                tool_io_raw += total_msg_tokens
                expect_summary_ack = False
            elif seg.role == "user" and text.startswith(SUMMARY_USER_PREFIX):
                category = "compaction_summary"
                summary_raw += total_msg_tokens
                expect_summary_ack = True
            elif (
                seg.role == "assistant"
                and expect_summary_ack
                and text == SUMMARY_ASSISTANT_ACK
            ):
                category = "compaction_summary"
                summary_raw += total_msg_tokens
                expect_summary_ack = False
            elif seg.role == "user":
                category = "user_messages"
                user_raw += total_msg_tokens
                expect_summary_ack = False
            elif seg.role == "assistant" and seg.tool_calls:
                expect_summary_ack = False
                if seg.content is not None:
                    content_only = Message(role="assistant", content=seg.content)
                    content_tokens = counter.count_tokens([content_only])
                else:
                    content_tokens = 0
                call_tokens = max(0, total_msg_tokens - content_tokens)
                tool_io_raw += call_tokens
                assistant_raw += content_tokens
                category = (
                    "tool_io" if call_tokens >= content_tokens else "assistant_responses"
                )
            else:
                category = "assistant_responses"
                assistant_raw += total_msg_tokens
                expect_summary_ack = False

            raw_items.append((round_index, msg_index, seg.role, category, total_msg_tokens))
            msg_index += 1

    if prefix_snapshot is not None:
        raw_buckets = [
            prefix_snapshot.system_tokens + inline_system_tokens,
            prefix_snapshot.builtin_tools_tokens,
            prefix_snapshot.mcp_tools_tokens,
            prefix_snapshot.skills_tokens,
            tool_io_raw,
            summary_raw,
            user_raw,
            assistant_raw,
        ]
        raw_sum = sum(raw_buckets)
        target_total = token_usage if token_usage > 0 else raw_sum
        scaled = _scale_buckets(raw_buckets, target_total)
        scale = (target_total / raw_sum) if raw_sum > 0 else 1.0
        items = [
            MessageBreakdownItem(
                round_index=r_idx,
                msg_index=m_idx,
                role=role,
                category=cat,
                raw_tokens=raw_tok,
                calibrated_tokens=int(round(raw_tok * scale)),
            )
            for r_idx, m_idx, role, cat, raw_tok in raw_items
        ]
        return ContextBreakdown(
            model=model,
            total_tokens=target_total,
            max_context_tokens=max_context_tokens,
            compact_threshold=compact_threshold,
            has_prefix_snapshot=True,
            system_prompt_tokens=scaled[0],
            builtin_tools_tokens=scaled[1],
            mcp_tools_tokens=scaled[2],
            skills_tokens=scaled[3],
            estimated_prefix_tokens=0,
            tool_io_tokens=scaled[4],
            compaction_summary_tokens=scaled[5],
            user_messages_tokens=scaled[6],
            assistant_responses_tokens=scaled[7],
            items=items,
        )

    history_buckets = [
        inline_system_tokens,
        tool_io_raw,
        summary_raw,
        user_raw,
        assistant_raw,
    ]
    history_sum = sum(history_buckets)
    if token_usage > history_sum:
        estimated_prefix = token_usage - history_sum
        scaled_history = history_buckets
        target_total = token_usage
        scale = 1.0
    elif token_usage > 0:
        estimated_prefix = 0
        scaled_history = _scale_buckets(history_buckets, token_usage)
        target_total = token_usage
        scale = (token_usage / history_sum) if history_sum > 0 else 1.0
    else:
        estimated_prefix = 0
        scaled_history = history_buckets
        target_total = history_sum
        scale = 1.0

    items = [
        MessageBreakdownItem(
            round_index=r_idx,
            msg_index=m_idx,
            role=role,
            category=cat,
            raw_tokens=raw_tok,
            calibrated_tokens=int(round(raw_tok * scale)),
        )
        for r_idx, m_idx, role, cat, raw_tok in raw_items
    ]
    return ContextBreakdown(
        model=model,
        total_tokens=target_total,
        max_context_tokens=max_context_tokens,
        compact_threshold=compact_threshold,
        has_prefix_snapshot=False,
        system_prompt_tokens=scaled_history[0],
        builtin_tools_tokens=0,
        mcp_tools_tokens=0,
        skills_tokens=0,
        estimated_prefix_tokens=estimated_prefix,
        tool_io_tokens=scaled_history[1],
        compaction_summary_tokens=scaled_history[2],
        user_messages_tokens=scaled_history[3],
        assistant_responses_tokens=scaled_history[4],
        items=items,
    )
