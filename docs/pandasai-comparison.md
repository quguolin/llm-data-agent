# 与 PandasAI 的对比及借鉴记录

本项目是一个基于 **OpenAI Agents SDK + LiteLLM** 的通用数据分析 Agent，面向任意
CSV/Excel/Parquet 数据集，前端用 Streamlit 渲染。本文档记录**哪些 PandasAI 的设计已经被
借鉴落地、哪些仍待跟进**，方便后续增量演进时不重复造轮子、不抄错重点。

---

## 一、架构定位差异

| 维度 | PandasAI | 本项目 |
| --- | --- | --- |
| 运行模式 | 框架自己持有 LLM 客户端，直接 `df.chat(...)` 生成&执行代码 | 以 Agent 框架（OpenAI Agents SDK）为核心，LLM 通过 **function_tool** 调用工具 |
| 工具粒度 | 大粒度：`generate_code → execute → parse` 单通路 | 细粒度：`describe / value_counts / group_aggregate / cross_tab / sample_text / plot / execute_pandas_code` 七个工具 |
| 沙箱 | 框架内受控代码执行 + 有限沙箱 | `execute_pandas_code` 简单关键字黑名单（待升级 AST 白名单） |
| 多轮 | `Agent.chat()` 内置对话记忆 | Streamlit/CLI 侧维护 `history`，Agent 无状态 |
| 前端 | 通常返回字符串 / 图片路径 / DataFrame | 工具统一返回带 `response_type` 的 JSON，前端按类型分发 |

---

## 二、本次已借鉴落地（v1）

### 1. 自愈重试（Self-Healing / Retry-with-Error）

**PandasAI 做法**：代码执行失败时把 traceback 回灌给 LLM，令其修正代码后重跑，最多 N 次。

**本项目落地**（Agent 驱动的等价实现）：

- `core.tools.error_return()` 统一生成结构化错误：
  ```json
  {
    "response_type": "error",
    "error": "...",
    "error_type": "KeyError",
    "traceback_tail": "<最后 6 行>",
    "code_preview": "<最多 500 字>",
    "hint": "请阅读 traceback_tail 后修正重试，最多 2 次..."
  }
  ```
- `execute_pandas_code` / `plot` / 其余所有工具的 `except` 分支全部改用 `error_return`。
- `demo.py` 的系统 Prompt 新增第 5 条：
  > 错误自愈：任何工具返回 `response_type="error"` 时，请阅读 `traceback_tail` 与 `hint` 字段定位原因，修正参数或代码后**最多重试 2 次**；若仍失败，改用其他工具或如实告知用户。
- `app_streamlit.py` 的 `render_tool_result` 新增 error 分支：红色告警 + hint + 可折叠 traceback + 可折叠出错代码，便于开发时肉眼追踪自愈链路。

**为什么不在工具内部做硬重试？** 本项目的 LLM 调用由 Agent 框架持有，工具本身拿不到 LLM
客户端。让工具返回结构化错误、由 Agent 读到后自然再次调用工具，才是 Agents SDK 的惯用
法，也避免把 LLM 依赖下沉到工具层。

### 2. 类型化响应（ResponseParser）

**PandasAI 做法**：`DataFrameResponse / NumberResponse / ChartResponse / StringResponse`
四种响应类型，前端据此分流。

**本项目落地**：

- 在 `core/tools.py` 定义响应类型常量：
  `overview / distribution / table / samples / chart / scalar / text / error`
- `safe_return(result, response_type=...)` 统一把 `response_type` 注入到 JSON payload 顶层。
- 每个工具按语义标记自己的响应类型：

  | 工具 | response_type |
  | --- | --- |
  | `describe` | `overview` |
  | `value_counts` | `distribution` |
  | `group_aggregate` | `table` |
  | `cross_tab` | `table` |
  | `sample_text` | `samples` |
  | `plot` | `chart` |
  | `execute_pandas_code` | 按结果形态自动推断 `table` / `scalar` / `text` |
  | 任意失败 | `error` |

- `app_streamlit.py` 的 `render_tool_result` 在入口按 `resp_type` 优先分发：`error` / `chart` / `scalar` 走专用渲染；其余 fall back 到既有的 `table/items/samples` 启发式检测，**100% 向后兼容**。

### 3. Chart 工具显式化

**PandasAI 做法**：提供 `plot_bar / plot_pie / plot_line / plot_histogram` 一系列显式绘图入口。

**本项目落地**：新增 `plot` 工具（`core/tools.py`）：

- 入参：`kind`（`bar/pie/line/hist`）、`x`、`y`、`color`、`agg`、`filter`、`top_n`、`title`
- 内部在 Python 侧完成分组聚合，返回 **数据 + 图型语义**（而非图片），再由 Streamlit
  端用 Plotly Express 统一渲染：
  ```json
  {
    "response_type": "chart",
    "kind": "pie",
    "title": "...",
    "x": "...", "y": "count(...)", "color": null,
    "data": [{"x": "...", "y": 123}, ...]
  }
  ```
- `hist` 走单独分支，返回采样后的数值向量（上限 2000 点，自动均匀下采样）。
- 系统 Prompt 引导：**饼图 / 折线 / 直方图才调 plot，普通柱状图直接用 value_counts / group_aggregate**（它们前端会自动配柱图），避免工具选择冗余。

---

## 三、进一步演进

后续规划统一落在 `docs/roadmap.md`；已交付变更见根目录 `CHANGELOG.md`。本文只保留**与 PandasAI 对照时的设计决策记录**，不做 TODO 清单。

### 与 PandasAI 仍有差异的几个设计决策

- **自愈是 Agent 驱动，不是工具内硬重试**。工具只返回结构化错误，由 Agent 框架自然触发再调用；这样工具保持纯函数、无状态、无需 LLM 依赖。
- **Chart 工具返回"数据 + 图型语义"而非 PNG**。前端用 Plotly 渲染，用户能交互缩放 + 导出数据；PNG 一次性生成则会锁死。
- **单 Agent + 多细粒度 tool，不拆 Planner/Coder/Reviewer**。当前规模下复杂度换不来收益；未来 token 成本或能力边界到瓶颈时再评估多代理。

---

## 四、文件落点速查

| 变更 | 文件 |
| --- | --- |
| `error_return` / `RESP_*` 常量 / `safe_return(response_type=)` / 小样本 `warnings` 辅助 | `core/tools.py` |
| `plot` / `time_series` / `significance_test` 工具 | `core/tools.py` |
| 日期列自动识别 + schema 摘要 | `core/dataset.py` |
| 系统 Prompt 加入自愈 + 新工具使用 + 小样本 + 文本归纳规则 | `demo.py` `SYSTEM_PROMPT_TEMPLATE` |
| chart / error / scalar 渲染分支 + `_render_chart` + 宽表软闸门 | `app_streamlit.py` |
| 工具层回归测试 | `tests/test_tools.py` |
