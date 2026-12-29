# AGENTS.md

AstrBot 会话上下文分析、用量统计与手动压缩插件。基于 AstrBot 原生事件溯源数据与压缩器，提供只读观测、独立数值统计库与安全手动压缩入口。

## 文档分工

| 文件 | 管什么 | 不管什么 |
|---|---|---|
| `AGENTS.md` | 操作方式、编码规范、提交门槛 | 模块目录树、依赖版本、变更流水、业务规则 |
| `GLOSSARY.md` | 领域词的定义与命名裁决 | 机制描述、类名、默认值 |
| `CHANGELOG.md` | 对使用者有影响的行为、命令、配置变化 | 现状描述 |
| `docs/adr/` | 难逆、不读就反直觉、有真实取舍，三者同时成立才写 | 每次重构都记 |
| 代码 docstring | 接口契约：做什么、参数、返回值、异常 | 实现步骤、历史、跨模块说明 |
| `_conf_schema.json` | 配置项、默认值、可选值 | 语义解释 |

`GLOSSARY.md` 的词条以用户确认过的为准，模型不自行新增。

## 操作

```bash
scripts/check.sh                    # ruff + 无注释 + 无多余装饰符 + pytest
git config core.hooksPath .githooks # 新 clone 后执行一次
docker restart astrbot              # 改动生效
```

所有 Python 与检查命令在 `astrbot` 容器内执行，宿主机不建虚拟环境、不装包。不新建 `pyproject.toml`，`ruff` 直接继承容器内 `/AstrBot/pyproject.toml` 规则。新增依赖先写进 `requirements.txt` 再安装。

## 编码规范

- 无兜底：错误直接抛出，不静默吞掉，不降级运行。
- 注释只保留 docstring；`#` 注释只允许 `# noqa` 与 `# type: ignore`。
- docstring 中文 Google 风格：模块与类必须有；公共函数与方法必须有，按需写 `Args` / `Returns` / `Raises`；私有函数不强制。
- 装饰字符：日志、docstring、配置描述里不出现；用户可见回复只允许 `✅ ❌ ⚠️ 🚫 🟨 🟦 🟩 🟫 →`。
- 日志一律 `from astrbot.api import logger`。
- 函数签名带完整类型注解；不使用通配导入。
- 不写兼容层与转发方法，调用方直接调用真实对象。
- 测试只覆盖用户感知的行为：命令输出、钩子采集与配置生效。不测内部函数与实现步骤。
- 行宽 88 列。

## 测试

- 不写同义测试：同一条规则只保留最有代表性的行为用例，不换种写法反复测同一逻辑。
- 不写结构敏感的测试：不断言内部属性、内部路径、私有符号或内部模块拆分方式，重构内部结构时测试不应变红。
- 不写根本不会失败的测试：不测纯常量、简单构造或永远成立的断言；测试价值看它在真实 bug 存在时能否变红。
- 每个用户可感知的 bug，先写一条修复前会红的回归测试，再修。
- 测试从 AstrBot 实际调用的入口进入：插件初始化、命令方法、钩子。
- 只 fake 外部边界（AstrBot Context、ConversationStore、Provider、事件对象）；不 fake 插件自己的内部模块。
- 测试用临时数据目录，不读写真实的 `data/plugin_data` 与 `data/data_v4.db`。
- 不上覆盖率闸门。

## 提交门槛

- 改代码等「动手」；`git commit` 等「提交」。
- 提交前 `scripts/check.sh` 为绿。
- 结论写进本文件、`GLOSSARY.md` 或 `docs/adr/` 才生效，留在对话里的不算。
