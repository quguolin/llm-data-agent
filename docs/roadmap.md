# 产品与工程 Roadmap

本文档只记录**未来想做的事**。已落地的功能写在根目录 `CHANGELOG.md`。

分档标准：
- **P0**：业务核心能力缺口，缺了就是"假分析"
- **P1**：用户日常流程的效率瓶颈，影响留存
- **P2**：质量 / 可靠性 / 体验打磨

> 标记 ✅ = 已实现（挪到 CHANGELOG），❌ = 已评估后放弃，其他 = 待办

---

## P0 业务核心

- [x] ✅ **时间维度分析**（`time_series` 工具） → 0.3.0
- [x] ✅ **显著性检验**（`significance_test` + 小样本 warnings） → 0.3.0
- [x] ✅ **文本题深度分析**（升级 `sample_text` 让 LLM 归纳主题） → 0.3.0
- [ ] **问卷结构语义层**：`Dataset` 加 `question_map: dict[列名 → {qid, title, type, options}]`，让 LLM 认识 `Q1_1` 这种编码列；上传阶段用规则识别"Q\d+"列或让用户 UI 标注；schema Prompt 注入"Q1 即 `1、依据你本次...`"。是所有 LLM 列名幻觉的根源性解法。
- [ ] **异常检测 / 环比告警**：基于 `time_series` 结果做"本周 vs 上周"自动环比，显著下降时高亮提醒。
- [ ] **日期分桶工具 `date_bucket`**：面向"按出生年份/注册月份/年龄段"这类**用日期列派生分组维度**的场景；参数 `(date_col, bucket=year|month|quarter|age_band, age_bands=[0-18,18-30,...])`，输出 value_counts 风格的分布。当前用户这类需求只能走 `execute_pandas_code`，Agent 偶尔会写出空结果代码。已通过空结果 warnings 兜底，但专用工具更可靠。

## P1 效率瓶颈

- [ ] **多数据集管理**：`session_state["datasets"]: dict[name, Dataset]` + 左侧列表切换 + URL query `?ds=xxx` 支持分享。当前 `core.dataset.ACTIVE` 是进程级单例。
- [ ] **报告导出**：侧边栏加"导出本次会话"按钮，生成 Markdown（含结论 + 工具参数 + 关键数据表），或后端渲染 PDF。
- [ ] **会话管理 UI**：`sessions/` 目录已落盘但 UI 没列表 / 重命名 / 搜索；自动用首条问题生成标题。
- [ ] **冷启动引导**：基于 Schema 自动生成 5 个"建议问题"按钮（如"总体满意度分布"、"哪个维度不满最多"），一键发送。

## P2 质量与体验

### 安全性与隐私

- [ ] **AST 白名单沙箱**：`execute_pandas_code` 当前字符串黑名单能被 `__import__('os')` / `getattr` 绕过；换成 `ast.parse` 遍历禁止 `Import / ImportFrom / Attribute(name startswith "__")` 节点。
- [ ] **代码超时保护**：`exec` 无超时，长循环会卡死 Agent。用 `signal.SIGALRM`（Unix）或 worker 进程。
- [ ] **输出/内存上限**：目前只有字符串长度 `MAX_RESULT_CHARS=8000`，DataFrame 中间态仍可能 OOM。

### Prompt / 上下文

- [x] ✅ **数据样本注入 + PII 脱敏**（`Dataset._sample_values` + `mask_pii` + `id_like_cols`） → [Unreleased]
- [ ] **隐私模式全链路**：`sample_text` / `execute_pandas_code` 返回值也过一道 `mask_pii`，防止原始手机号/身份证从 tool 返回流到前端 + 聊天记录（目前仅 schema 层脱敏）。

### 可靠性 / 可观测

- [ ] **Query Cache**：对 `(df 指纹, 用户问题 hash)` 做 LLM 调用与结果双缓存，问卷这种"反复问"场景 ROI 高。
- [ ] **Few-shot 训练**：基于 `core/experience.py` 已有的反馈机制扩展，把"获赞的 Q→代码对"作为 ICL 示例。
- [ ] **追问建议**：LLM 每轮结论末尾输出 2~3 个"你还可以问"的建议，前端渲染成可点击按钮。
- [ ] **反馈闭环升级**：👎 时弹出结构化原因（数字错 / 理解错 / 图错 / 其他），运营侧出周报。

### 工具 / 渲染

- [ ] **Explain 正常结果也带 code_preview**：`execute_pandas_code` 成功时回传 `code`，前端"查看分析代码"折叠面板，便于业务方复核。
- [ ] **plot 扩展**：`scatter / box / heatmap`（后者对 `cross_tab` 结果尤其有用）。
- [ ] **chart 下载按钮**：chart 渲染目前只在"数据明细"折叠里能下载 DataFrame，加一个 PNG 下载。
- [ ] **Agent 多代理**：Planner → Coder → Reviewer 流水线。当前单 Agent+多 tool 已够用，面向更复杂任务时再评估。

### 工程化

- [ ] **工具返回 Pydantic schema 固化**：当前 `response_type` 是文档约定，未来用 Pydantic 模型承接，Streamlit 端拿模型做类型收敛，避免字典 key typo。
- [ ] **Playwright 端到端测试**：`tests/` 目前只盖 `core/tools.py` 纯函数；Agent 和 Streamlit 集成的端到端走 Playwright。

---

## 如何加一条 TODO

1. 用一段不超过 3 行的描述说清**业务价值 + 技术要点**
2. 按影响面判断 P0/P1/P2
3. 落地完成后：
   - 把条目从 roadmap 移除
   - 在 `CHANGELOG.md` 的 `[Unreleased]` 或下个版本号里写一条 `Added / Changed / Fixed`
