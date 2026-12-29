# 复用 AstrBot 原生 LLMSummaryCompressor

本插件直接复用 AstrBot 原生 `LLMSummaryCompressor` 与主配置中的压缩策略，不自研缓存前缀友好的压缩器，也不 monkey-patch 核心代码。虽然原生压缩调用不传工具定义会导致单次压缩约 95% 未命中前缀缓存，但正常周期内 99% 的对话轮次仍命中缓存，压缩当次额外成本极低；同时不传工具定义能避免摘要阶段误触发工具调用并兼容独立摘要模型。
