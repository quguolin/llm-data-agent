# LLM Data Agent — Natural Language Data Analysis for Excel / CSV with Pandas Tools 🐼📊

> **中文**：一个基于 LLM 的对话式数据分析 Agent。上传任意 Excel / CSV，用自然语言提问，Agent 自动调用本地 pandas 工具完成计算，返回表格、图表与结论。原始数据**不出本地**，LLM 只看 Schema 摘要与聚合结果。
>
> **English**: An LLM-powered conversational data-analysis agent. Upload any Excel / CSV, ask questions in natural language, and the agent orchestrates local pandas tools to compute answers and render tables / charts. Raw rows **never leave your machine** — the LLM only sees schema summaries and aggregated tool outputs.

**Keywords / 关键词**: LLM, AI Agent, Data Analysis, Pandas, Excel, CSV, Natural Language Query, NL2Pandas, ChatGPT for Spreadsheets, Local Data, Privacy-first, OpenAI, Claude, Gemini, Ollama, LiteLLM

基于 [openai-agents-python](https://github.com/openai/openai-agents-python) + [LiteLLM](https://github.com/BerriAI/litellm) 构建，支持 OpenAI / Claude / Gemini / 本地 Ollama / 任意 OpenAI 兼容网关一键切换。

---

## 🧭 What is this? / 这是什么？

**中文一句话**：把一个会使用 pandas 的资深数据分析师「装进」LLM Agent，你问中文/英文问题，它返回可追溯、可下载的分析结果。

**One-line EN**: Drop-in LLM agent that turns plain-English questions over your spreadsheets into verifiable, reproducible pandas analyses — with tables, Plotly charts, and exports.

**典型场景 / Typical use cases**:

- 业务同学上传销售表，直接问"按地区 TOP10、月度趋势、增长原因" / Business users query sales sheets in natural language
- 研究员上传问卷 CSV，问"男女在满意度上的差异显著吗" / Researchers run group comparisons & significance tests on survey data
- 运营同学上传日志 Excel，问"异常订单的特征画像" / Ops users profile anomalies in operational logs
- 私有数据场景：原始行不出本地，适合合规敏感场景 / Privacy-sensitive: raw rows never leave the local process

---

## ✨ 核心特性

- 🔌 **多模型无缝切换**：LiteLLM 统一接入 OpenAI / Claude / Gemini / Ollama / 自建兼容网关
- 📂 **任意表格数据**：上传 `.xlsx` / `.xls` / `.csv` / `.tsv` / `.parquet`，自动推断 Schema
- 🧠 **通用分析工具集**：`describe` / `value_counts` / `group_aggregate` / `cross_tab` / `time_series` / `significance_test` / `sample_text` / `plot` / `execute_pandas_code`
- 🧩 **数据画像（Profile）机制**：业务专属 prompt 隔离到 `core/profiles.py`，命中才加载，不污染通用场景
- 🪄 **经验记忆 + Few-shot 自学习**：👍 / 👎 显式反馈 + 隐式关键词识别，高置信度样例自动注入下次对话
- 📊 **自动可视化**：工具返回的数据自动渲染为 Plotly 表格 / 柱状图 / 饼图 / 折线图，支持 CSV / Excel / PNG 导出
- 🎛️ **友好 Web UI**：Streamlit 3 Tab 界面（对话 / Dashboard / 原始数据），侧边栏筛选，会话持久化
- 📈 **生命周期观测**：Lifecycle Hooks 全程记录工具耗时、token 使用量（in / out / total）
- 💾 **会话持久化**：对话历史自动保存到 `sessions/*.json`，跨浏览器可恢复
- 🖥️ **双入口**：CLI（Rich 终端）+ Web（Streamlit）

---

## 🔒 数据安全设计

> 原始 DataFrame **永不进入 LLM 上下文**。

LLM 只能看到：
1. **Schema 摘要**（列名 + 每列 TOP 5 取值 + 统计量，PII 字段如手机号 / 身份证 / 邮箱自动脱敏）
2. **工具返回的聚合 JSON**（经 `safe_return` 截断至 8000 字符以内）

所有 pandas 计算都在本地进程内完成，**不经过任何网络**。即使模型幻觉或越权，也无法输出任何一条原始行。

---

## 📁 项目结构

```
llm-data-agent/
├── core/                       # 通用核心模块
│   ├── dataset.py              # Dataset 类、自动 Schema 推断、PII 脱敏
│   ├── tools.py                # 通用 @function_tool 集合
│   ├── profiles.py             # 数据画像注册中心（命中才加载业务提示）
│   ├── experience.py           # 反馈经验库（JSONL 存档 + 置信度门禁）
│   ├── feedback_detector.py    # 隐式反馈关键词分类器
│   └── llm_logger.py           # LiteLLM 请求 / 响应 JSON 日志
├── data/                       # 放你的数据文件（不进 git）
├── sessions/                   # 对话会话持久化（自动生成）
├── experience/                 # 反馈经验库（自动生成）
├── log/                        # 日志目录（自动生成）
├── tests/                      # 工具层单测（无需 LLM）
├── docs/                       # 设计文档与 roadmap
├── demo.py                     # CLI 入口 + Agent 构建 + Hooks
├── app_streamlit.py            # Streamlit Web 入口
├── run.sh / run_web.sh         # 启动脚本
├── install.sh                  # 一键安装依赖
├── .env.example                # 环境变量模板
├── requirements.txt
├── LICENSE                     # MIT
└── README.md
```

---

## 🚀 快速开始

### 1. 克隆 & 安装

```bash
git clone <your-fork-url> llm-data-agent
cd llm-data-agent
./install.sh        # 等价于：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### 2. 配置 `.env`

```bash
cp .env.example .env
# 编辑 .env，至少填入 LLM_API_KEY
```

**模型命名参考**：

| 提供方 | `LLM_MODEL` 示例 | 是否需要 `LLM_BASE_URL` |
|---|---|---|
| OpenAI 官方 | `gpt-4o` / `gpt-4o-mini` / `o3-mini` | 否 |
| OpenAI 兼容网关 | `openai/<model_name>` | 是 |
| Anthropic | `anthropic/claude-sonnet-4-5` | 否 |
| Google Gemini | `gemini/gemini-2.0-flash` | 否 |
| 本地 Ollama | `ollama/qwen2.5` | 是（`http://localhost:11434`） |

### 3. 放入数据

把你的 `.xlsx` / `.csv` 放到 `data/` 目录。

### 4. 启动

```bash
# CLI 模式
./run.sh

# Web 模式（推荐给非技术用户）
./run_web.sh
# 浏览器打开 http://localhost:8501
```

---

## 🧩 架构说明

### 数据流

```
┌──────────────┐      ┌──────────────┐      ┌─────────────┐
│ User Prompt  │ ───► │ openai-agents│ ───► │ LitellmModel│
└──────────────┘      │   + Hooks    │      │  (多厂商)   │
                      └──────┬───────┘      └─────────────┘
                             │ tool_call
                             ▼
                      ┌──────────────┐
                      │  core/tools  │
                      │ (本地 pandas)│
                      └──────┬───────┘
                             │ JSON result
                             ▼
                      ┌──────────────┐
                      │ Streamlit UI │
                      │ 自动渲染图表 │
                      └──────────────┘
```

### 关键组件

- **`core.dataset.Dataset`**：封装 DataFrame + 自动推断 `categorical_cols` / `numeric_cols` / `text_cols` / `date_cols` / `id_like_cols` + `schema_summary`
- **`core.tools.GENERIC_TOOLS`**：通用分析工具，均通过 `@function_tool` 注册
- **`core.profiles`**：数据画像注册中心，按标题 / 列名关键词命中后注入业务提示
- **`core.experience`**：反馈经验库，append-only JSONL + 置信度门禁检索
- **`core.feedback_detector`**：用关键词规则识别隐式 👍 / 👎
- **`demo.build_agent()` / `build_dynamic_instructions()`**：每次 run 动态组装 system prompt：
  基础模板 + 数据特征提示（多选 / 日期列）+ 命中的 Profile 提示 + 高置信度 few-shot 样例

---

## 🛡️ 为什么这个方案可靠

### 1. 原始数据永不进 LLM 上下文

见上面「数据安全设计」章节。所有数字都来自本地 pandas，LLM 只编排工具与组织语言。

### 2. 分析结果可追溯、可复核

- LLM 不"自己算"：所有数字都来自 `@function_tool` 标注的本地函数
- 每次工具调用的入参 + 返回值**全量落到 `log/llm.jsonl`**，可审计、可回放
- 前端自动渲染工具原始数据为表格 + 图表——**用户看到的数字 = LLM 看到的数字 = 代码算出来的数字**
- `🤔 思考过程` 折叠面板展示 LLM 推理全文

### 3. 业务策略与通用能力解耦（Profile 机制）

不同领域有自己的口径（问卷的多选拆分、电商的 GMV 口径、日志的有效行过滤……）。
`core/profiles.py` 用一个 `match -> hint` 闭包的列表，**匹配到才加载**：

- 📋 上传"xxx 满意度问卷" → 自动追加问卷分析规则
- 📦 上传普通销售表 → 只走通用提示，零业务噪音
- ➕ 扩展新业务 → `PROFILES.append(Profile(match, hint))`，**不改 prompt 模板**

### 4. 经验记忆 + Few-shot 自学习

用 **In-Context Learning（ICL）+ 正向样例回放** 提升稳定性：

| 反馈来源 | 触发 | 置信度 |
|---|---|---|
| 显式 👍 / 👎 | 用户点按钮 | 1.0 |
| 隐式强 👍 | 下一句追问深化 | 0.8 |
| 隐式强 👎 | 下一句否定 / 让重来 | 0.9 |
| 隐式弱 | "嗯" / 模糊应答 | 0.5 ~ 0.6 |

**置信度门禁**：`positive_examples(min_confidence=0.8)` 只取干净样例进 prompt。
"1 个错误示例的负面影响 > 3 个正确示例的正向收益"——宁缺毋滥。

**👎 只进档案，不进 prompt**：否定提示在 LLM 上不可靠（pink-elephant 效应）。
👎 用于人工复盘迭代 profile 与工具签名，而非直接喂给模型。

### 5. 可扩展、不锁死

- 换模型：改 `.env` 一行 `LLM_MODEL`
- 加业务：`PROFILES.append(新 Profile)`
- 加工具：`core/tools.py` 挂 `@function_tool`
- 加数据源：`core/dataset.py` 增加 loader（SQL / API / Parquet / ……）

核心链路是标准的 `openai-agents + LiteLLM`，没有自研 runtime，可持续跟进上游迭代。

---

## 💬 使用示例

以一份销售数据为例：

- "整体概况"
- "按地区的销售额 TOP10"
- "月度趋势折线图"
- "高价品 vs 低价品的销量差异显著吗"

以一份满意度问卷为例（内置示例 Profile 会自动识别）：

- "Q1 满意度的分布"
- "男性和女性在满意度上的差异"
- "不满意用户的开放意见举几条原话"
- "各设备平台的不满意率对比柱状图"

---

## 🧱 扩展指南

### 新增业务工具

在 `core/tools.py` 加一个 `@function_tool`，追加到 `GENERIC_TOOLS` 列表。LLM 会自动识别。

### 接入数据库

在 `core/dataset.py` 新增 `load_from_sql()` 等加载器，返回 `Dataset` 实例，调用 `ds.set_active(...)` 切换。

### 修改系统 Prompt

编辑 `demo.py` 中的 `SYSTEM_PROMPT_TEMPLATE`，`{schema}` 占位符会在运行时替换为当前数据集的 Schema 摘要。

---

## 🔧 运维

### 日志

- 主日志：`log/agent.log`（轮转，每 5MB 一个，保留 5 份）
- 错误日志：`log/error.log`
- 关键标签：`[hook]` 生命周期、`[usage]` token 统计、`[streamlit]` Web 事件

### 观察 token 消耗

```bash
tail -f log/agent.log | grep -E '\[usage\]|完成一轮'
```

Web 界面侧边栏「本会话统计」也会实时展示累计 token。

### 常见问题

**Q: tokens 显示 0？**
A: 确认 `litellm >= 1.50`，且 `.env` 没有手动塞 `stream_options`（会与 SDK 内置重复）。

**Q: 上传新文件后 Agent 还用旧 Schema？**
A: 文件上传会自动清 `st.session_state["agent"]`，正常会重建。异常时点侧边栏「🗑️ 清空」或刷新页面。

**Q: 想换模型？**
A: 改 `.env` 中的 `LLM_MODEL`，重启 `./run_web.sh`。

---

## 🧪 运行测试

```bash
./run_tests.sh
```

工具层单测无需 LLM，直接构造 `ToolContext` 驱动 `FunctionTool.on_invoke_tool`。

---

## 🗺️ Roadmap

详见 [`docs/roadmap.md`](docs/roadmap.md)，近期方向：

- Guardrails 入口护栏，拦截跑题与越权问题
- Structured Output（`Insight(conclusion, evidence, recommendations, confidence)`）
- 多数据集管理与数据源切换
- 真沙盒（E2B / Docker）替换 `execute_pandas_code` 的 `exec()`
- 报告一键导出 PDF / PPT

---

## 📜 License

[MIT](LICENSE)

## 🙏 依赖鸣谢

- [openai-agents-python](https://github.com/openai/openai-agents-python)
- [LiteLLM](https://github.com/BerriAI/litellm)
- [Streamlit](https://streamlit.io/)
- [Plotly](https://plotly.com/python/)
- [Pandas](https://pandas.pydata.org/)
- [Rich](https://github.com/Textualize/rich)
