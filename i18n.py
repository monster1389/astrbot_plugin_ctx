"""按 AstrBot 会话语言返回的提示与报表模板。"""

from __future__ import annotations

DEFAULT_LOCALE = "zh-CN"

_MESSAGES: dict[str, dict[str, str]] = {
    "zh-CN": {
        "auto_compact_line": "Auto-compact at {trigger} ({threshold})",
        "cat_system_and_tools": "系统与能力",
        "cat_tool_io": "工具调用与返回",
        "cat_conversation": "对话内容",
        "window_cycle": "当前压缩周期",
        "window_today": "今日",
        "window_week": "本周",
        "window_all": "全部历史",
        "usage_window_header": "统计窗口：{window}",
        "usage_cache_hit": "  cache hit: {rate}",
        "usage_by_source_header": "唤醒来源：",
        "auto_compact_notice": "已自动压缩：{before} → {after}",
        "manual_compact_starting": "正在压缩上下文，请稍候...",
        "manual_compact_done": "✅ 手动压缩完成：{before} → ~{after}（估算）",
        "manual_compact_cost": (
            "摘要消耗：in {input_uncached} / cached {input_cached} / out {output}"
        ),
        "err_permission_denied": "🚫 权限不足，该命令仅限管理员使用。",
        "err_no_conversation": "⚠️ 当前会话尚无活跃对话记录。",
        "err_unknown_window": "⚠️ 不支持的统计窗口：{window}，可选：cycle / today / week / all",
        "err_unknown_subcommand": "⚠️ 未知子命令：{subcommand}，发送 /ctx help 查看用法。",
        "err_compact_disabled": (
            "⚠️ 当前 AstrBot 未启用 llm_compress 压缩策略，无法执行手动压缩。"
        ),
        "err_compact_busy": "⚠️ 当前会话正在执行任务，请稍后再试。",
        "err_compact_noop": "⚠️ 当前对话轮次过少或无可压缩内容，未执行压缩。",
        "help_text": (
            "可用命令：\n"
            "  /ctx                                 查看当前上下文占用\n"
            "  /ctx usage [cycle|today|week|all]    查看窗口 Token 统计与唤醒来源\n"
            "  /ctx context                         查看活跃上下文 10x10 构成网格\n"
            "  /ctx compact [关注重点]              手动触发原生 LLM 压缩（仅管理员）\n"
            "  /ctx help                            查看帮助"
        ),
    },
    "en-US": {
        "auto_compact_line": "Auto-compact at {trigger} ({threshold})",
        "cat_system_and_tools": "System & Capabilities",
        "cat_tool_io": "Tool calls & results",
        "cat_conversation": "Conversation",
        "window_cycle": "Current cycle",
        "window_today": "Today",
        "window_week": "This week",
        "window_all": "All time",
        "usage_window_header": "Window: {window}",
        "usage_cache_hit": "  cache hit: {rate}",
        "usage_by_source_header": "By source:",
        "auto_compact_notice": "Auto-compacted: {before} → {after}",
        "manual_compact_starting": "Compacting context, please wait...",
        "manual_compact_done": "✅ Compacted: {before} → ~{after} (estimated)",
        "manual_compact_cost": (
            "Summary cost: in {input_uncached} / cached {input_cached} / out {output}"
        ),
        "err_permission_denied": "🚫 Permission denied. Admin only.",
        "err_no_conversation": "⚠️ No active conversation found for this session.",
        "err_unknown_window": (
            "⚠️ Unknown window: {window}. Use cycle / today / week / all."
        ),
        "err_unknown_subcommand": (
            "⚠️ Unknown subcommand: {subcommand}. Send /ctx help for usage."
        ),
        "err_compact_disabled": (
            "⚠️ AstrBot llm_compress strategy is not enabled for this session."
        ),
        "err_compact_busy": (
            "⚠️ Session is currently running a turn. Try again later."
        ),
        "err_compact_noop": (
            "⚠️ Too few turns or nothing summarizable. Context unchanged."
        ),
        "help_text": (
            "Commands:\n"
            "  /ctx                                 Show current context occupancy\n"
            "  /ctx usage [cycle|today|week|all]    Show window token stats & sources\n"
            "  /ctx context                         Show 10x10 context breakdown\n"
            "  /ctx compact [focus]                 Run native LLM compaction (admin)\n"
            "  /ctx help                            Show this help"
        ),
    },
}


def t(key: str, locale: str = DEFAULT_LOCALE, **params: object) -> str:
    """按语言代码格式化文案，未知语言回退到默认语言。

    Args:
        key: 文案键名。
        locale: 会话语言代码，如 zh-CN 或 en-US。
        **params: 模板格式化参数。

    Returns:
        格式化后的文本。
    """
    template = _MESSAGES.get(locale, {}).get(key)
    if template is None:
        template = _MESSAGES[DEFAULT_LOCALE][key]
    return template.format(**params)
