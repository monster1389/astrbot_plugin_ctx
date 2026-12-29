# 对齐 AstrBot 原生三项 Token 指标

本插件统计库与展示口径严格对齐 AstrBot 原生 `TokenUsage` 三项指标：`input`（未命中）、`input(cached)` 与 `output`，不采集 `reasoning_tokens`。源码核查表明 AstrBot 核心 `TokenUsage`、`data_v4.db` 历史事件以及流式 OpenAI / Anthropic 适配器均未稳定提供 `reasoning_tokens`；放弃该字段可避免额外挂钩 `OnLLMResponseEvent` 与脆弱的原始响应嗅探。
