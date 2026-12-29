"""文本输出渲染：/ctx、/ctx usage、/ctx context 网格与压缩提示。"""

from __future__ import annotations

from ..i18n import DEFAULT_LOCALE, t
from .analyzer import ContextBreakdown
from .store import VALID_SOURCES, UsageSummary

GRID_SIZE = 100
GRID_COLS = 10
CELL_SYSTEM = "🟨"
CELL_TOOLS = "🟦"
CELL_CONVERSATION = "🟩"
CELL_FREE = "🟫"


def format_tokens(count: int) -> str:
    """将 Token 数值格式化为紧凑易读字符串。

    Args:
        count: Token 数量。

    Returns:
        格式化结果，例如 850、48.4k、1.25M。
    """
    value = max(0, int(count))
    if value < 1000:
        return str(value)
    if value < 1_000_000:
        return f"{value / 1000:.1f}k"
    return f"{value / 1_000_000:.2f}M"


def format_percent(part: int, whole: int) -> str:
    """将占比格式化为一位小数百分比字符串。

    Args:
        part: 分子数值。
        whole: 分母数值。

    Returns:
        百分比文本，如 65.2%。
    """
    if whole <= 0:
        return "0.0%"
    return f"{(part / whole) * 100:.1f}%"


def _allocate_grid_cells(values: list[int], total_cells: int = GRID_SIZE) -> list[int]:
    total_value = sum(values)
    if total_value <= 0:
        return [0, 0, 0, total_cells]

    exact = [value * total_cells / total_value for value in values]
    floored = [int(value) for value in exact]
    remainder = total_cells - sum(floored)
    if remainder > 0:
        ranked = sorted(
            range(len(values)),
            key=lambda idx: (exact[idx] - floored[idx], values[idx]),
            reverse=True,
        )
        for idx in ranked[:remainder]:
            floored[idx] += 1
    return floored


def _build_grid_lines(breakdown: ContextBreakdown) -> list[str]:
    counts = _allocate_grid_cells(
        [
            breakdown.system_and_tools_total,
            breakdown.tool_io_tokens,
            breakdown.conversation_total,
            breakdown.free_space_tokens,
        ]
    )
    cells = (
        [CELL_SYSTEM] * counts[0]
        + [CELL_TOOLS] * counts[1]
        + [CELL_CONVERSATION] * counts[2]
        + [CELL_FREE] * counts[3]
    )
    return [
        "".join(cells[idx : idx + GRID_COLS])
        for idx in range(0, GRID_SIZE, GRID_COLS)
    ]


def render_status(
    *,
    model: str,
    current_tokens: int,
    max_context_tokens: int,
    compact_threshold: float,
    locale: str = DEFAULT_LOCALE,
) -> str:
    """渲染裸 /ctx 的两行精简上下文状态。

    Args:
        model: 当前模型名。
        current_tokens: 当前上下文占用 Token。
        max_context_tokens: 当前模型上下文上限。
        compact_threshold: 自动压缩触发阈值比例。
        locale: 会话语言代码。

    Returns:
        包含当前占用与自动压缩阈值的两行文本。
    """
    trigger_tokens = int(max_context_tokens * compact_threshold)
    return "\n".join(
        [
            (
                f"{model} · {format_tokens(current_tokens)} / "
                f"{format_tokens(max_context_tokens)} "
                f"({format_percent(current_tokens, max_context_tokens)})"
            ),
            t(
                "auto_compact_line",
                locale=locale,
                trigger=format_tokens(trigger_tokens),
                threshold=f"{compact_threshold * 100:.1f}%",
            ),
        ]
    )


def render_context(
    breakdown: ContextBreakdown,
    *,
    locale: str = DEFAULT_LOCALE,
) -> str:
    """渲染 /ctx context 的上下排版 10x10 网格与构成明细。

    Args:
        breakdown: 校准后的上下文拆解对象。
        locale: 会话语言代码。

    Returns:
        可直接发送至聊天端的纯文本消息。
    """
    limit = breakdown.max_context_tokens
    lines = [
        render_status(
            model=breakdown.model,
            current_tokens=breakdown.total_tokens,
            max_context_tokens=limit,
            compact_threshold=breakdown.compact_threshold,
            locale=locale,
        ),
        "",
        *_build_grid_lines(breakdown),
        "",
    ]

    if breakdown.has_prefix_snapshot:
        lines.extend(
            [
                (
                    f"{CELL_SYSTEM} {t('cat_system_and_tools', locale=locale)} "
                    f"({format_tokens(breakdown.system_and_tools_total)} · "
                    f"{format_percent(breakdown.system_and_tools_total, limit)})"
                ),
                (
                    f"  System prompt: {format_tokens(breakdown.system_prompt_tokens)} "
                    f"({format_percent(breakdown.system_prompt_tokens, limit)})"
                ),
                (
                    f"  Built-in / Plugin tools: "
                    f"{format_tokens(breakdown.builtin_tools_tokens)} "
                    f"({format_percent(breakdown.builtin_tools_tokens, limit)})"
                ),
                (
                    f"  MCP tools: {format_tokens(breakdown.mcp_tools_tokens)} "
                    f"({format_percent(breakdown.mcp_tools_tokens, limit)})"
                ),
                (
                    f"  Skills: {format_tokens(breakdown.skills_tokens)} "
                    f"({format_percent(breakdown.skills_tokens, limit)})"
                ),
            ]
        )
    else:
        lines.append(
            f"{CELL_SYSTEM} System & Tools (estimated) "
            f"({format_tokens(breakdown.system_and_tools_total)} · "
            f"{format_percent(breakdown.system_and_tools_total, limit)})"
        )

    lines.extend(
        [
            (
                f"{CELL_TOOLS} {t('cat_tool_io', locale=locale)} "
                f"({format_tokens(breakdown.tool_io_tokens)} · "
                f"{format_percent(breakdown.tool_io_tokens, limit)})"
            ),
            (
                f"{CELL_CONVERSATION} {t('cat_conversation', locale=locale)} "
                f"({format_tokens(breakdown.conversation_total)} · "
                f"{format_percent(breakdown.conversation_total, limit)})"
            ),
            (
                f"  Compaction summary: "
                f"{format_tokens(breakdown.compaction_summary_tokens)} "
                f"({format_percent(breakdown.compaction_summary_tokens, limit)})"
            ),
            (
                f"  User messages: {format_tokens(breakdown.user_messages_tokens)} "
                f"({format_percent(breakdown.user_messages_tokens, limit)})"
            ),
            (
                f"  Assistant responses: "
                f"{format_tokens(breakdown.assistant_responses_tokens)} "
                f"({format_percent(breakdown.assistant_responses_tokens, limit)})"
            ),
            (
                f"{CELL_FREE} Free space: {format_tokens(breakdown.free_space_tokens)} "
                f"({format_percent(breakdown.free_space_tokens, limit)})"
            ),
        ]
    )
    return "\n".join(lines)


def render_usage(
    summary: UsageSummary,
    *,
    model: str,
    current_tokens: int,
    max_context_tokens: int,
    compact_threshold: float,
    locale: str = DEFAULT_LOCALE,
) -> str:
    """渲染 /ctx usage 的上下文状态与窗口 Token 统计。

    Args:
        summary: 选定窗口内的用量聚合结果。
        model: 当前模型名。
        current_tokens: 当前上下文占用 Token。
        max_context_tokens: 当前模型上下文上限。
        compact_threshold: 自动压缩触发阈值比例。
        locale: 会话语言代码。

    Returns:
        可直接发送至聊天端的纯文本消息。
    """
    window_label = t(f"window_{summary.window}", locale=locale)

    lines = [
        render_status(
            model=model,
            current_tokens=current_tokens,
            max_context_tokens=max_context_tokens,
            compact_threshold=compact_threshold,
            locale=locale,
        ),
        "",
        t("usage_window_header", locale=locale, window=window_label),
        f"  input: {format_tokens(summary.input_uncached)}",
        f"  input(cached): {format_tokens(summary.input_cached)}",
        f"  output: {format_tokens(summary.output_tokens)}",
        t(
            "usage_cache_hit",
            locale=locale,
            rate=f"{summary.cache_hit_rate * 100:.1f}%",
        ),
    ]

    active_sources = [
        summary.by_source[name]
        for name in VALID_SOURCES
        if name in summary.by_source and summary.by_source[name].has_activity
    ]
    if active_sources:
        lines.append("")
        lines.append(t("usage_by_source_header", locale=locale))
        for item in active_sources:
            lines.append(
                f"  {item.source}: in {format_tokens(item.input_uncached)} / "
                f"cached {format_tokens(item.input_cached)} / "
                f"out {format_tokens(item.output_tokens)}"
            )

    return "\n".join(lines)


def render_auto_compact_notice(
    tokens_before: int,
    tokens_after: int,
    *,
    locale: str = DEFAULT_LOCALE,
) -> str:
    """渲染原生自动压缩完成后的简短提醒。

    Args:
        tokens_before: 压缩前上下文 Token。
        tokens_after: 压缩后上下文 Token。
        locale: 会话语言代码。

    Returns:
        单行提醒文案。
    """
    return t(
        "auto_compact_notice",
        locale=locale,
        before=format_tokens(tokens_before),
        after=format_tokens(tokens_after),
    )


def render_manual_compact_result(
    tokens_before: int,
    tokens_after: int,
    *,
    summary_input: int | None,
    summary_cached: int | None,
    summary_output: int | None,
    locale: str = DEFAULT_LOCALE,
) -> str:
    """渲染手动 /ctx compact 成功后的结果反馈。

    Args:
        tokens_before: 压缩前上下文 Token。
        tokens_after: 压缩后估算上下文 Token。
        summary_input: 摘要调用总输入 Token，无则 None。
        summary_cached: 摘要调用缓存命中 Token，无则 None。
        summary_output: 摘要调用输出 Token，无则 None。
        locale: 会话语言代码。

    Returns:
        包含前后变化与摘要消耗的回复文本。
    """
    lines = [
        t(
            "manual_compact_done",
            locale=locale,
            before=format_tokens(tokens_before),
            after=format_tokens(tokens_after),
        )
    ]
    if summary_input is not None and summary_output is not None:
        uncached = max(0, summary_input - (summary_cached or 0))
        lines.append(
            t(
                "manual_compact_cost",
                locale=locale,
                input_uncached=format_tokens(uncached),
                input_cached=format_tokens(summary_cached or 0),
                output=format_tokens(summary_output),
            )
        )
    return "\n".join(lines)
