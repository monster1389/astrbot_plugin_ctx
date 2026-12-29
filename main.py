"""astrbot_plugin_ctx 插件薄入口：命令路由、事件钩子与生命周期管理。"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .ctx.collector import ContextCollector
from .ctx.context_service import ContextService
from .ctx.renderer import (
    render_auto_compact_notice,
    render_context,
    render_manual_compact_result,
    render_status,
    render_usage,
)
from .ctx.store import VALID_WINDOWS, UsageStore
from .i18n import t


def _parse_ctx_command(raw_message: str) -> tuple[str, str]:
    text = raw_message.strip()
    if text.startswith("/"):
        text = text[1:].strip()
    if text == "ctx":
        return "status", ""
    if text.startswith("ctx "):
        remainder = text[4:].strip()
    else:
        remainder = text
    if not remainder:
        return "status", ""
    parts = remainder.split(None, 1)
    subcommand = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return subcommand, arg


class AstrBotPluginCtx(Star):
    """会话上下文分析、Token 统计与原生手动压缩插件。"""

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | None = None,
        *,
        data_dir: Path | None = None,
        astrbot_db_path: Path | None = None,
    ) -> None:
        """初始化插件依赖组件。

        Args:
            context: AstrBot Context 对象。
            config: 插件配置对象。
            data_dir: 可选插件数据目录覆盖路径，默认由 StarTools 解析。
            astrbot_db_path: 可选 AstrBot data_v4.db 覆盖路径。
        """
        super().__init__(context)
        self.config = config or {}
        self.allow_non_admin_read = bool(self.config.get("allow_non_admin_read", False))
        self.notify_auto_compact = bool(self.config.get("notify_auto_compact", True))

        resolved_data_dir = (
            data_dir
            if data_dir is not None
            else Path(StarTools.get_data_dir("astrbot_plugin_ctx"))
        )
        resolved_astrbot_db = (
            astrbot_db_path
            if astrbot_db_path is not None
            else Path(get_astrbot_data_path()) / "data_v4.db"
        )

        self.store = UsageStore(resolved_data_dir / "usage_stats.db")
        self.collector = ContextCollector(
            context=context,
            store=self.store,
            astrbot_db_path=resolved_astrbot_db,
        )
        self.service = ContextService(
            context=context,
            store=self.store,
            collector=self.collector,
        )

    async def initialize(self) -> None:
        """插件加载完成后，若统计库为空则启动后台历史回填。"""
        self.collector.start_backfill_if_empty()
        logger.info("astrbot_plugin_ctx initialized")

    async def terminate(self) -> None:
        """插件卸载时清理后台任务。"""
        await self.collector.shutdown()
        logger.info("astrbot_plugin_ctx terminated")

    @filter.on_llm_request(priority=-100)
    async def on_llm_request(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        """低优先级只读观测请求前缀，不修改 ProviderRequest。

        Args:
            event: 当前消息事件。
            req: 即将发往模型的 ProviderRequest。
        """
        self.collector.observe_request(event.unified_msg_origin, req)

    @filter.on_agent_begin()
    async def on_agent_begin(
        self,
        event: AstrMessageEvent,
        _run_context: Any,
    ) -> None:
        """记录会话进入活跃执行态。

        Args:
            event: 当前消息事件。
            _run_context: 运行时上下文包装对象。
        """
        self.collector.mark_turn_started(event.unified_msg_origin)

    @filter.on_agent_done()
    async def on_agent_done(
        self,
        event: AstrMessageEvent,
        _run_context: Any,
        _llm_response: Any,
    ) -> None:
        """会话结束一轮执行后更新活跃态、增量同步并按配置提醒自动压缩。

        Args:
            event: 当前消息事件。
            _run_context: 运行时上下文包装对象。
            _llm_response: 最终模型响应对象。
        """
        umo = event.unified_msg_origin
        self.collector.mark_turn_finished(umo)
        new_compactions = await self.collector.sync_session(umo)
        if not self.notify_auto_compact:
            return
        auto_records = [r for r in new_compactions if r.trigger == "auto"]
        if not auto_records:
            return
        locale = await self.context.get_locale(umo)
        for record in auto_records:
            text = render_auto_compact_notice(
                record.tokens_before,
                record.tokens_after,
                locale=locale,
            )
            await self.context.send_message(umo, MessageChain().message(text))

    @filter.command("ctx")
    async def ctx(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """处理 /ctx 及子命令：status、usage、context、compact、help。

        Args:
            event: 触发命令的消息事件。

        Yields:
            发送给用户的纯文本结果。
        """
        umo = event.unified_msg_origin
        locale = await self.context.get_locale(umo)
        subcommand, arg = _parse_ctx_command(event.get_message_str())

        if subcommand == "help":
            if not self._can_read(event):
                yield event.plain_result(t("err_permission_denied", locale=locale))
                return
            yield event.plain_result(t("help_text", locale=locale))
            return

        if subcommand == "status":
            if not self._can_read(event):
                yield event.plain_result(t("err_permission_denied", locale=locale))
                return
            state = await self.service.get_status(umo)
            if state is None:
                yield event.plain_result(t("err_no_conversation", locale=locale))
                return
            yield event.plain_result(
                render_status(
                    model=state.model,
                    current_tokens=state.token_usage,
                    max_context_tokens=state.max_context_tokens,
                    compact_threshold=state.compact_threshold,
                    locale=locale,
                )
            )
            return

        if subcommand == "usage":
            if not self._can_read(event):
                yield event.plain_result(t("err_permission_denied", locale=locale))
                return
            window = arg.lower() if arg else "cycle"
            if window not in VALID_WINDOWS:
                yield event.plain_result(
                    t("err_unknown_window", locale=locale, window=window)
                )
                return
            usage_result = await self.service.get_usage(umo, window)
            if usage_result is None:
                yield event.plain_result(t("err_no_conversation", locale=locale))
                return
            yield event.plain_result(
                render_usage(
                    usage_result.summary,
                    model=usage_result.state.model,
                    current_tokens=usage_result.state.token_usage,
                    max_context_tokens=usage_result.state.max_context_tokens,
                    compact_threshold=usage_result.state.compact_threshold,
                    locale=locale,
                )
            )
            return

        if subcommand == "context":
            if not self._can_read(event):
                yield event.plain_result(t("err_permission_denied", locale=locale))
                return
            breakdown = await self.service.get_breakdown(umo)
            if breakdown is None:
                yield event.plain_result(t("err_no_conversation", locale=locale))
                return
            yield event.plain_result(render_context(breakdown, locale=locale))
            return

        if subcommand == "compact":
            if not event.is_admin():
                yield event.plain_result(t("err_permission_denied", locale=locale))
                return

            async def _notify_starting() -> None:
                text = t("manual_compact_starting", locale=locale)
                await self.context.send_message(umo, MessageChain().message(text))

            result = await self.service.compact(
                umo,
                focus=arg,
                on_start=_notify_starting,
            )
            if result.status == "disabled":
                yield event.plain_result(t("err_compact_disabled", locale=locale))
                return
            if result.status == "busy":
                yield event.plain_result(t("err_compact_busy", locale=locale))
                return
            if result.status == "no_conversation":
                yield event.plain_result(t("err_no_conversation", locale=locale))
                return
            if result.status == "noop":
                yield event.plain_result(t("err_compact_noop", locale=locale))
                return
            yield event.plain_result(
                render_manual_compact_result(
                    result.tokens_before,
                    result.tokens_after,
                    summary_input=result.summary_input,
                    summary_cached=result.summary_cached,
                    summary_output=result.summary_output,
                    locale=locale,
                )
            )
            return

        yield event.plain_result(
            t("err_unknown_subcommand", locale=locale, subcommand=subcommand)
        )

    def _can_read(self, event: AstrMessageEvent) -> bool:
        return bool(self.allow_non_admin_read or event.is_admin())
