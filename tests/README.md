# tests —— 工具层回归测试

不依赖 LLM / 网络，纯本地逻辑验证，适合在每次修改 `core/tools.py` 后做冒烟。

## 目录

```text
tests/
├── __init__.py
├── README.md         # 本文件
└── test_tools.py     # 核心测试：response_type / self-healing / plot
```

## 快速开始

### 方式一：一键脚本（推荐）

在项目根目录执行：

```bash
bash run_tests.sh
```

脚本会：自动定位项目根 → 校验 `.venv` 存在 → 跑 `tests/test_tools.py` → 按退出码透出成功/失败。

### 方式二：直接调用 Python

```bash
# 项目根目录下
.venv/bin/python tests/test_tools.py
```

## 测试覆盖

当前 `test_tools.py` 共 **36 个断言**，分 4 组：

| 分组 | 覆盖 |
| --- | --- |
| `response_type` 类型标注 | 7 个工具各自的 response_type；`execute_pandas_code` 按结果形态推断 `scalar` / `table`；多选列自动识别 |
| self-healing 结构化错误 | 列不存在 / NameError / 安全黑名单三类错误路径；断言 `error_type` / `traceback_tail` / `hint` / `code_preview` 齐全 |
| `plot` 工具 | `bar/pie/line/hist` 四种图型 + `color` / `filter` / `top_n` / `agg` 参数 + 三种非法入参（hist 接分类列、非法 kind、agg 漏 y）落回 error 分支 |
| 辅助函数直连 | `safe_return` / `error_return` 的 payload 结构 |

## 输出示例

成功时：

```text
[1] response_type 类型标注
  ✅ describe → overview
  ...
结果：36/36 通过，0 失败
```

失败时每条断言打印 `❌ 标题  详情`，进程以退出码 `1` 退出。

## 新增测试

- 所有用例都通过同一个 `call(tool_name, **kwargs)` 辅助函数发起调用，内部构造 `ToolContext` 驱动 `FunctionTool.on_invoke_tool`，**无需 Agent / LLM**。
- 断言用内置的 `expect(cond, label, detail="")`，不依赖 pytest；如果未来想接 pytest，把 `expect` 替换为 `assert` 即可，用例结构不用动。
- 新增工具后，追加一段 `async def test_xxx():` 并在 `main()` 里 `await` 一次即可。

## 约定

- 测试不得依赖 `.env` / 外部 API Key / 网络。
- 测试数据全部在文件顶部用 `pd.DataFrame` 构造，**禁止**读 `data/` 目录下的真实文件，避免环境差异。
- 只测 `core/tools.py` 的纯函数行为；Agent / Streamlit 层的集成测试走 Playwright，另起。
