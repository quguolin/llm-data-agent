# CHANGELOG

本项目采用 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 风格，版本号遵循 [SemVer](https://semver.org/lang/zh-CN/)。

- 新能力落地写在 `Added`
- 既有能力增强写在 `Changed`
- 缺陷修复写在 `Fixed`
- 未来规划 / 待办统一落在 `docs/roadmap.md`，不在本文件

---

## [Unreleased]

### Added

- **Schema 注入真实样例值 + PII 脱敏**（`@core/dataset.py`）：
  - 新增 `id_like_cols` 第 4 类——收纳高基数短字符串列（之前这类列在 schema 里完全不出现，LLM 对它们的存在和形态都无感）。
  - 新增 `mask_pii()` 辅助 + `Dataset._sample_values()`：文本列 / 标识列在 schema 摘要里附 1–2 个脱敏样例，LLM 可根据样本值自行判断列语义与可用性。
  - 样例上限 80 字符，避免长文本污染 prompt。PII 规则覆盖身份证 / 手机号 / 邮箱。
- **系统 Prompt 第 8 条"缺列处理"**（`@demo.py`）：通用规则——用户问的维度若无同名列，LLM 先看 schema 样例值判断能否从现有列派生；可以就用 `execute_pandas_code` 现场算，不能就**如实告知"无法推导"**，不编造、不强行用无关列凑答案。

### Fixed

- **`significance_test` 结果在 Streamlit 展示为原始 JSON**：返回结构是扁平的 `statistic/p_value/interpretation` 等字段，不含 `table/items/samples`，前端 fallback 到 `st.json` 兜底。新增 `RESP_SIGNIFICANCE = "significance"` 响应类型 + `_render_significance` 专用卡片（检验类型、p/统计量/dof 指标卡、绿橙色结论条、分组样本量与均值表、小样本警告）。
- **`execute_pandas_code` 空结果静默交卷**：代码跑成功但 `result` 是空 DataFrame / Series / list 时，Agent 直接把 `{"result": []}` 交给用户，用户看不出到底是真没数据还是代码写错了。现在检测空结果后在 payload 里附 `warnings: [...]`，提示 Agent 重新 `describe` 或检查 dtype 后重写代码。

## [0.3.0] — 2026-04-19

问卷业务场景补齐：**时间趋势、显著性检验、文本归纳**三大核心分析能力。

### Added

- **`time_series` 工具**（`@core/tools.py`）：按时间维度重采样聚合（D/W/M/Q/Y/H），支持 `agg` 切换、`group_by` 多系列折线；直接输出 `response_type=chart`，Streamlit 自动画折线图。
- **`significance_test` 工具**（`@core/tools.py`）：组间差异显著性检验，自动选择 t 检验 / ANOVA / 卡方；返回 `p_value` + `interpretation` + 每组 `group_sizes`，附小样本警告。
- **`Dataset.date_cols`**（`@core/dataset.py`）：自动识别日期列——原生 datetime 列 & 列名含"时间/日期/date/time/_at/_ts/created/updated"且解析成功率 ≥80% 的列，写入 schema 摘要引导 LLM。
- **小样本警告 `warnings` 字段**：`group_aggregate` / `value_counts` / `significance_test` 当分组 n<30 时在返回 JSON 里附 `warnings: [...]`，系统 Prompt 引导 LLM 主动向用户提示。
- **`group_aggregate` 返回样本量 `n`**：每行除聚合结果外带 `n`（分组样本量），方便下游识别"低置信度的大值"。
- **`scipy>=1.11` 依赖**：为 `significance_test` 提供 `chi2_contingency / ttest_ind / f_oneway`。

### Changed

- **`sample_text` 升级为"主题归纳采样器"**：
  - n 上限 20 → **100**
  - 新增 `min_length=5`（过滤"还行"类无信息量短评）
  - 新增 `dedup=True`（前 15 字指纹粗去重）
  - 新增 `sort_by_length=True`（长评优先，信息量更大）
  - 返回字段从 `samples + matched` 扩展到 `samples + returned + matched + total_non_empty`
- **系统 Prompt 补三条新规则**（`@demo.py`）：
  - 新工具 `time_series` / `significance_test` 的调用时机
  - `warnings` 字段必须向用户透出
  - 文本题要归并主题、估算占比、选代表语录，不要逐条复述

### Fixed

- 无

---

## [0.2.0] — 2026-04-19

借鉴 PandasAI 的三项设计落地。详见 `docs/pandasai-comparison.md`。

### Added

- **Self-Healing 结构化错误**：`core.tools.error_return()` 统一生成 `{response_type, error_type, traceback_tail, code_preview, hint}`；Agent 读到后自行修正重试（最多 2 次）。
- **类型化响应 `response_type`**：`overview/distribution/table/samples/chart/scalar/text/error` 八种；`safe_return(result, response_type=...)` 统一注入。
- **`plot` 工具**：显式生成图表（bar/pie/line/hist），返回图型语义+数据让前端渲染，而非后端生成 PNG。
- **Streamlit 前端按 `response_type` 分发渲染**：error/chart/scalar 专用路径；table 分支加四道软闸门避免"宽表误画柱图"。
- **`tests/` 回归测试包**：`bash run_tests.sh` 一键跑，不依赖 LLM。

### Fixed

- **`value_counts.multi_select` 被序列化成字符串 `"True"`**：`numpy.bool_` 不可 JSON 序列化，落入 `safe_return` 的 `default=str` 兜底。加 `bool(...)` 转换修复。
- **多处早退分支缺 `response_type`**：`value_counts` / `group_aggregate` / `cross_tab` / `sample_text` 的"列不存在 / 参数错"校验失败直接返回裸 dict 而非 `error_return`，前端和 Agent 都识别不到。统一改走 `error_return`。
- **Streamlit 自动柱图把宽表画成乱图（NaN 文字挤在柱顶）**：加四道软闸门——数值列 >6 / 首列 unique >30 / 首列纯数值无重复 / melt 后 dropna，触发时展示灰色提示而非静默吞掉。

---

## [0.1.0] — 更早

初始版本，架构奠基。

### Added

- 基于 **OpenAI Agents SDK + LiteLLM** 的通用数据分析 Agent
- 工具集：`describe / value_counts / group_aggregate / cross_tab / sample_text / execute_pandas_code`
- `Dataset` 自动推断 categorical / numeric / text 列
- Streamlit 前端：上传数据、对话、工具结果自动渲染为表格+柱图、CSV/Excel 下载
- 反馈系统 `experience/feedback.jsonl`：显式 👍👎 + 隐式信号 + 高置信度 few-shot 注入
