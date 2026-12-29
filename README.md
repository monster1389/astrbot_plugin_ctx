# astrbot_plugin_ctx

AstrBot 会话上下文占用拆解、Token 统计与原生手动压缩管理插件。

## 命令

- `/ctx`：查看当前会话上下文占用与距自动压缩余量（两行精简状态）。
- `/ctx usage [cycle|today|week|all]`：查看上下文状态及窗口内 Token 统计与唤醒来源分项（默认 `cycle`）。
- `/ctx context`：查看当前活跃上下文的 10×10 颜色方块网格与分类占比明细。
- `/ctx compact [关注重点]`：仅管理员可用，在并发冲突与乐观锁保护下调用 AstrBot 原生 `LLMSummaryCompressor` 手动压缩活跃上下文。
- `/ctx help`：查看命令帮助。

## 配置

- `allow_non_admin_read`（默认 `false`）：允许普通成员使用 `/ctx`、`/ctx usage` 与 `/ctx context`。
- `notify_auto_compact`（默认 `true`）：观测到原生自动压缩完成时向当前会话发送简短提示。
