#!/usr/bin/env python3
"""通用数据分析 Agent - Streamlit Web 版

特性：
- 上传任意 xlsx/csv/tsv/parquet，自动推断 Schema
- 3 Tabs：对话分析 / Dashboard / 原始数据
- 侧边栏：文件上传、自动筛选器、会话管理、示例问题
- 工具返回自动渲染为 Plotly 表格 + 柱状图
- 生命周期 Hooks 采集耗时与 token
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from agents import Agent, Runner, set_tracing_disabled

from core import dataset as ds
from core import experience as exp
from core import feedback_detector as fb
from demo import (
    RunStats,
    build_agent,
    collect_usage,
    load_default_dataset,
    log,
)

# ============================================================
# 页面配置
# ============================================================

st.set_page_config(
    page_title="LLM Data Agent · 数据分析助手",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
set_tracing_disabled(True)

# Loading 动画样式（3 点跳动）
st.markdown(
    """
    <style>
    .llm-loading { display:flex; align-items:center; gap:6px; padding:8px 4px; }
    .llm-loading .llm-dot {
        width:8px; height:8px; border-radius:50%;
        background:#6b7bff; display:inline-block;
        animation: llm-bounce 1.2s infinite ease-in-out both;
    }
    .llm-loading .llm-dot:nth-child(1) { animation-delay: -0.32s; }
    .llm-loading .llm-dot:nth-child(2) { animation-delay: -0.16s; }
    .llm-loading .llm-loading-text {
        margin-left:8px; color:#888; font-size:0.9rem;
        animation: llm-fade 1.6s infinite ease-in-out;
    }
    @keyframes llm-bounce {
        0%, 80%, 100% { transform: scale(0.6); opacity: 0.5; }
        40%           { transform: scale(1.0); opacity: 1; }
    }
    @keyframes llm-fade {
        0%, 100% { opacity: 0.5; }
        50%      { opacity: 1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SESSIONS_DIR = Path(__file__).parent / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)


# ============================================================
# 会话持久化
# ============================================================

def _session_file(sid: str) -> Path:
    return SESSIONS_DIR / f"{sid}.json"


def save_session(sid: str, payload: dict) -> None:
    try:
        _session_file(sid).write_text(
            json.dumps(payload, ensure_ascii=False, default=str, indent=2),
            encoding="utf-8",
        )
    except Exception as e:  # noqa: BLE001
        log.warning("save_session 失败：%s", e)


def load_session(sid: str) -> dict | None:
    try:
        return json.loads(_session_file(sid).read_text(encoding="utf-8"))
    except Exception:
        return None


def list_sessions() -> list[dict]:
    out = []
    for p in sorted(SESSIONS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "id": p.stem,
                "title": d.get("title") or "(未命名)",
                "updated": datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M"),
            })
        except Exception:
            continue
    return out


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


# ============================================================
# 数据集加载（Streamlit 启动时 / 用户上传后）
#
# 关键设计：数据集存在 st.session_state 而非模块全局，避免：
#  1. 浏览器强刷后仍沿用上次上传的数据（Streamlit 进程不重启，模块级变量持久）
#  2. 多用户之间互相泄漏数据集（ds.ACTIVE 是进程共享）
# 每次 rerun 都把 session 持有的 Dataset 同步回 ds.ACTIVE 供工具读取。
# ============================================================

@st.cache_resource(show_spinner=False)
def _cached_default_dataset():
    """跨 session 缓存默认数据集，避免每次新会话都重新读 xlsx。"""
    return load_default_dataset()


def ensure_session_dataset() -> None:
    if "dataset" not in st.session_state:
        try:
            st.session_state["dataset"] = _cached_default_dataset()
        except Exception as e:  # noqa: BLE001
            log.warning("未加载默认数据集：%s", e)
            st.session_state["dataset"] = None
    # 把当前 session 的 dataset 同步为进程级 ACTIVE（工具和 prompt 都读它）
    if st.session_state["dataset"] is not None:
        ds.set_active(st.session_state["dataset"])
    else:
        ds.ACTIVE = None


ensure_session_dataset()


@st.cache_resource(show_spinner=False)
def _cached_agent() -> Agent:
    log.info("[streamlit] 初始化 Agent（跨 session 共享）")
    return build_agent()


def get_agent() -> Agent:
    # Agent 自身无状态（instructions 运行时从 ds.ACTIVE 动态生成），可跨 session 共享
    return _cached_agent()


# ============================================================
# 工具输出解析
# ============================================================

def _parse_tool_output(raw: Any) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return None
    if isinstance(raw, list):
        for blk in raw:
            text = blk.get("text") if isinstance(blk, dict) else None
            if text:
                try:
                    return json.loads(text)
                except Exception:
                    continue
    return None


def _download_buttons(df: pd.DataFrame, key: str) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{key}.csv",
            mime="text/csv",
            key=f"dl_csv_{key}",
            width="stretch",
        )
    with col2:
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            df.to_excel(w, index=False, sheet_name="data")
        st.download_button(
            "⬇️ Excel",
            data=buf.getvalue(),
            file_name=f"{key}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"dl_xlsx_{key}",
            width="stretch",
        )


def _render_significance(parsed: dict, msg_key: str) -> None:
    """显著性检验结果卡片：检验类型 + 核心指标 + 结论 + 分组明细。"""
    test = parsed.get("test", "?")
    stat = parsed.get("statistic")
    p = parsed.get("p_value")
    dof = parsed.get("dof")
    alpha = parsed.get("alpha", 0.05)
    significant = parsed.get("significant")
    interp = parsed.get("interpretation") or ""

    # 检验元信息
    st.markdown(
        f"**检验类型：** `{test}`  ·  "
        f"**分组列：** `{parsed.get('group_col', '')}`  ·  "
        f"**指标列：** `{parsed.get('metric_col', '')}`  ·  "
        f"**显著性水平 α：** {alpha}"
    )

    # 核心指标卡片（3~4 个 metric 并排）
    cols = st.columns(4 if dof is not None else 3)
    cols[0].metric("统计量", f"{stat:.4f}" if isinstance(stat, (int, float)) else str(stat))
    cols[1].metric("p 值", f"{p:.4g}" if isinstance(p, (int, float)) else str(p))
    cols[2].metric("是否显著", "✅ 是" if significant else "❌ 否")
    if dof is not None:
        cols[3].metric("自由度 dof", dof)

    # 结论（显著绿、不显著橙）
    if significant:
        st.success(f"📊 结论：{interp}")
    else:
        st.warning(f"📊 结论：{interp}")

    # 分组明细（样本量 + 可选均值）
    group_sizes = parsed.get("group_sizes") or {}
    means = parsed.get("means") or {}
    if group_sizes:
        rows = []
        for g, n in group_sizes.items():
            row = {"分组": g, "样本量 n": n}
            if g in means:
                row["均值"] = means[g]
            rows.append(row)
        df_groups = pd.DataFrame(rows)
        st.markdown("**分组明细**")
        st.dataframe(df_groups, width="stretch", hide_index=True)

    # 小样本警告（若有）
    warnings = parsed.get("warnings") or []
    for w in warnings:
        st.caption(f"⚠️ {w}")


def _render_chart(parsed: dict, msg_key: str) -> None:
    """渲染 plot 工具返回的 chart 载荷（kind + data/values）。"""
    kind = parsed.get("kind") or "bar"
    title = parsed.get("title") or ""
    key_base = f"chart_plot_{msg_key}"
    try:
        if kind == "hist":
            values = parsed.get("values") or []
            if not values:
                st.info("无可用数值数据")
                return
            fig = px.histogram(x=values, nbins=30, title=title)
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10),
                              xaxis_title=parsed.get("x") or "", yaxis_title="频数")
            st.plotly_chart(fig, width="stretch", key=key_base)
            return

        data = parsed.get("data") or []
        if not data:
            st.info("无可用数据")
            return
        df_chart = pd.DataFrame(data)
        color = parsed.get("color")
        x_label = parsed.get("x") or "x"
        y_label = parsed.get("y") or "y"

        if kind == "pie":
            fig = px.pie(df_chart, names="x", values="y", title=title)
        elif kind == "line":
            fig = px.line(df_chart, x="x", y="y", color="color" if color else None,
                          markers=True, title=title)
        else:  # bar
            fig = px.bar(df_chart, x="x", y="y",
                         color="color" if color else None,
                         barmode="group", text="y", title=title)
            fig.update_traces(textposition="outside")

        fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title=x_label, yaxis_title=y_label)
        st.plotly_chart(fig, width="stretch", key=key_base)
        with st.expander("数据明细", expanded=False):
            st.dataframe(df_chart, width="stretch", hide_index=True)
    except Exception as e:  # noqa: BLE001
        log.warning("chart 渲染失败：%s", e)
        st.json(parsed)


def render_tool_result(tool_name: str, tool_args: Any, output: Any, msg_key: str) -> None:
    args_str = tool_args if isinstance(tool_args, str) else json.dumps(tool_args, ensure_ascii=False)
    if len(args_str) > 120:
        args_str = args_str[:120] + "..."

    with st.expander(f"🔧 {tool_name}({args_str})", expanded=True):
        parsed = _parse_tool_output(output)
        if parsed is None:
            st.code(str(output)[:2000], language="text")
            return

        rendered = False  # 是否已有结构化渲染，避免底部再 dump 原始 JSON

        # === response_type 优先分发（借鉴 PandasAI ResponseParser） ===
        resp_type = parsed.get("response_type") if isinstance(parsed, dict) else None

        # error：统一走红色告警 + traceback 折叠，便于 Agent 自愈链路肉眼排查
        if resp_type == "error":
            err_type = parsed.get("error_type") or "Error"
            st.error(f"**[{err_type}]** {parsed.get('error', '')}")
            if parsed.get("hint"):
                st.caption(f"💡 {parsed['hint']}")
            if parsed.get("traceback_tail"):
                with st.expander("traceback", expanded=False):
                    st.code(parsed["traceback_tail"], language="text")
            if parsed.get("code_preview"):
                with st.expander("出错代码", expanded=False):
                    st.code(parsed["code_preview"], language="python")
            return

        # chart：显式图表工具 plot 的输出
        if resp_type == "chart":
            _render_chart(parsed, msg_key)
            return

        # significance：显著性检验结果（专用卡片：指标 + 解读 + 分组明细）
        if resp_type == "significance":
            _render_significance(parsed, msg_key)
            return

        # scalar：单一数值
        if resp_type == "scalar":
            res = parsed.get("result")
            st.metric(label=parsed.get("title") or "结果", value=str(res))
            return

        # table 字段；execute_pandas_code 的自由输出 {"result": [...]} 也等价于 table
        table = parsed.get("table")
        if table is None:
            res = parsed.get("result")
            if isinstance(res, list) and res and isinstance(res[0], dict):
                table = res
        if isinstance(table, list) and table and isinstance(table[0], dict):
            rendered = True
            df_table = pd.DataFrame(table)
            st.dataframe(df_table, width="stretch", hide_index=True)
            _download_buttons(df_table, key=f"{msg_key}_table")
            # 自动柱图：仅对「首列是类别、数值列少」的窄表触发，
            # 异构宽表（如 execute_pandas_code 返回原始行采样）只展示表格，避免乱图。
            try:
                first_col = df_table.columns[0]
                num_cols = [
                    c for c in df_table.columns[1:]
                    if c not in ("总数", "不满意率%") and pd.api.types.is_numeric_dtype(df_table[c])
                ]
                # 三道软闸门：任一不满足就跳过自动柱图，用户仍有表格 + 下载按钮
                reason = None
                if not num_cols:
                    reason = "无可用数值列"
                elif len(num_cols) > 6:
                    reason = f"数值列过多({len(num_cols)}>6)，疑似宽表"
                elif df_table[first_col].nunique(dropna=True) > 30:
                    reason = f"首列唯一值过多({df_table[first_col].nunique()}>30)，疑似 index/ID"
                elif pd.api.types.is_numeric_dtype(df_table[first_col]) \
                        and df_table[first_col].nunique(dropna=True) == len(df_table):
                    reason = "首列是纯数值且无重复，疑似行号"

                if reason:
                    log.debug("table 自动柱图跳过：%s", reason)
                    st.caption(f"ℹ️ 自动柱图已跳过（{reason}）。如需可视化请让 Agent 调 `plot` 工具。")
                else:
                    melt = df_table.melt(id_vars=first_col, value_vars=num_cols,
                                         var_name="类别", value_name="数值")
                    # melt 后 dropna：NaN 值不参与绘图，避免柱顶出现 "NaN" 文字
                    melt = melt.dropna(subset=["数值"])
                    if not melt.empty:
                        fig = px.bar(melt, x=first_col, y="数值", color="类别",
                                     barmode="group", text="数值")
                        fig.update_traces(textposition="outside")
                        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
                        st.plotly_chart(fig, width="stretch", key=f"chart_tbl_{msg_key}")
            except Exception as e:  # noqa: BLE001
                log.debug("table 画图跳过：%s", e)

        # items 字段
        items = parsed.get("items")
        if isinstance(items, list) and items and isinstance(items[0], dict) and "option" in items[0]:
            rendered = True
            df_items = pd.DataFrame(items)
            st.dataframe(df_items, width="stretch", hide_index=True)
            _download_buttons(df_items, key=f"{msg_key}_items")
            try:
                fig = px.bar(df_items, x="option", y="count", text="count",
                             hover_data=[c for c in df_items.columns if c not in ("option", "count")])
                fig.update_traces(textposition="outside")
                fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                                  xaxis_title="", yaxis_title="数量")
                st.plotly_chart(fig, width="stretch", key=f"chart_items_{msg_key}")
            except Exception as e:  # noqa: BLE001
                log.debug("items 画图跳过：%s", e)

        samples = parsed.get("samples")
        if isinstance(samples, list) and samples:
            rendered = True
            for i, s in enumerate(samples, 1):
                st.markdown(f"**{i}.** {s}")

        # 兜底：只有 error 或完全无结构化字段时才原样展示
        if not rendered:
            if isinstance(parsed, dict) and "error" in parsed:
                st.error(parsed["error"])
            else:
                st.json(parsed)


# ============================================================
# 异步 agent 一轮
# ============================================================

async def run_turn(agent: Agent, history, user_input, text_placeholder,
                   tool_container, msg_key, reasoning_placeholder=None,
                   loading_placeholder=None):
    current_input = history + [{"role": "user", "content": user_input}]
    stats = RunStats()
    result = Runner.run_streamed(agent, input=current_input, context=stats)

    accumulated_text = ""
    reasoning_text = ""
    tool_events: list[dict] = []
    pending: dict[str, dict] = {}
    status_widgets: dict[str, Any] = {}

    # 首个可见事件（文本/推理/工具）到达后清掉 loading
    loading_cleared = {"v": False}

    def _clear_loading() -> None:
        if loading_placeholder is not None and not loading_cleared["v"]:
            loading_placeholder.empty()
            loading_cleared["v"] = True

    # reasoning 展示：默认折叠，流式写入内部 placeholder
    reasoning_inner = None
    if reasoning_placeholder is not None:
        reasoning_inner = {"container": reasoning_placeholder, "body": None}

    def _render_reasoning(text: str, streaming: bool) -> None:
        if reasoning_inner is None or not text:
            return
        if reasoning_inner["body"] is None:
            with reasoning_inner["container"].expander("🤔 思考过程", expanded=False):
                reasoning_inner["body"] = st.empty()
        suffix = "▌" if streaming else ""
        reasoning_inner["body"].markdown(text + suffix)

    async for event in result.stream_events():
        if event.type == "raw_response_event":
            data = event.data
            delta = getattr(data, "delta", None)
            ev_type = getattr(data, "type", "")
            if delta and ev_type == "response.output_text.delta":
                _clear_loading()
                accumulated_text += delta
                text_placeholder.markdown(accumulated_text + "▌")
            elif delta and ev_type in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                _clear_loading()
                reasoning_text += delta
                _render_reasoning(reasoning_text, streaming=True)
            continue
        if event.type == "run_item_stream_event":
            item = event.item
            itype = item.type
            if itype == "tool_call_item":
                _clear_loading()
                raw = item.raw_item
                name = getattr(raw, "name", "?")
                args = getattr(raw, "arguments", "")
                call_id = getattr(raw, "call_id", None) or getattr(raw, "id", None) or str(len(tool_events))
                pending[call_id] = {"name": name, "args": args}
                with tool_container:
                    status_widgets[call_id] = st.status(f"🔧 调用 `{name}` ...", state="running")
            elif itype == "tool_call_output_item":
                raw = item.raw_item
                call_id = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
                meta = pending.pop(call_id, {"name": "?", "args": ""})
                output = getattr(item, "output", None)
                tool_events.append({"name": meta["name"], "args": meta["args"], "output": output})
                w = status_widgets.pop(call_id, None)
                if w is not None:
                    w.update(label=f"✅ {meta['name']}", state="complete", expanded=False)

    for w in status_widgets.values():
        try:
            w.update(state="complete")
        except Exception:
            pass

    tool_container.empty()
    with tool_container:
        for i, ev in enumerate(tool_events):
            render_tool_result(ev["name"], ev["args"], ev["output"], msg_key=f"{msg_key}_{i}")

    _clear_loading()  # 兜底：若中途无任何事件（极端情况），结束时也确保清除
    text_placeholder.markdown(accumulated_text)
    _render_reasoning(reasoning_text, streaming=False)
    collect_usage(getattr(result, "raw_responses", None) or [], stats)
    return result.to_input_list(), accumulated_text, tool_events, stats, reasoning_text


# ============================================================
# Session state
# ============================================================

if "session_id" not in st.session_state:
    st.session_state["session_id"] = new_session_id()
if "history" not in st.session_state:
    st.session_state["history"] = []
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "filters" not in st.session_state:
    st.session_state["filters"] = {}
if "feedback" not in st.session_state:
    st.session_state["feedback"] = {}
if "implicit_marked" not in st.session_state:
    # 已经做过隐式反馈判定的 assistant 消息 index 集合，避免每次 rerun 重复落盘
    st.session_state["implicit_marked"] = set()
if "agg_stats" not in st.session_state:
    st.session_state["agg_stats"] = {
        "turns": 0, "tool_calls": 0, "duration": 0.0,
        "tokens_in": 0, "tokens_out": 0, "tokens_total": 0, "tokens_cached": 0,
    }


def _find_paired_user_input(msg_idx: int) -> str:
    """向前找 assistant 消息对应的那条 user 消息。"""
    msgs = st.session_state["messages"]
    for j in range(msg_idx - 1, -1, -1):
        if msgs[j]["role"] == "user":
            return msgs[j].get("content", "") or ""
    return ""


def _record_feedback(msg_idx: int, label: str, source: str, confidence: float) -> None:
    """把一次反馈落盘到 experience/feedback.jsonl。"""
    msgs = st.session_state["messages"]
    if msg_idx < 0 or msg_idx >= len(msgs):
        return
    msg = msgs[msg_idx]
    if msg.get("role") != "assistant":
        return
    dataset_name = ds.ACTIVE.name if ds.ACTIVE else ""
    exp.record(
        dataset_name=dataset_name,
        user_input=_find_paired_user_input(msg_idx),
        final_text=msg.get("content", "") or "",
        tool_calls=msg.get("tools") or [],
        feedback=label,
        source=source,
        confidence=confidence,
        session_id=st.session_state.get("session_id"),
        turn_index=msg_idx,
    )


def persist_current():
    if not st.session_state["messages"]:
        return
    title = st.session_state["messages"][0]["content"][:40] if st.session_state["messages"] else "(空)"
    save_session(st.session_state["session_id"], {
        "title": title,
        "dataset_name": ds.ACTIVE.name if ds.ACTIVE else None,
        "history": st.session_state["history"],
        "messages": st.session_state["messages"],
        "feedback": st.session_state["feedback"],
    })


def reset_session(new: bool = True):
    st.session_state["session_id"] = new_session_id() if new else st.session_state["session_id"]
    st.session_state["history"] = []
    st.session_state["messages"] = []
    st.session_state["feedback"] = {}
    st.session_state["implicit_marked"] = set()
    st.session_state["agg_stats"] = {
        "turns": 0, "tool_calls": 0, "duration": 0.0,
        "tokens_in": 0, "tokens_out": 0, "tokens_total": 0, "tokens_cached": 0,
    }


def load_into_state(sid: str):
    data = load_session(sid)
    if data:
        st.session_state["session_id"] = sid
        st.session_state["history"] = data.get("history", [])
        st.session_state["messages"] = data.get("messages", [])
        st.session_state["feedback"] = data.get("feedback", {})


# ============================================================
# 侧边栏
# ============================================================

with st.sidebar:
    st.markdown("### 📁 数据集")
    # 文件上传
    uploaded = st.file_uploader(
        "上传数据文件（xlsx/csv/tsv/parquet）",
        type=["xlsx", "xls", "csv", "tsv", "parquet"],
        key="uploader",
    )
    if uploaded is not None:
        sig = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("loaded_sig") != sig:
            try:
                new_ds = ds.load_bytes(uploaded.getvalue(), uploaded.name)
                st.session_state["dataset"] = new_ds  # 持有在 session 中
                ds.set_active(new_ds)
                st.session_state["loaded_sig"] = sig
                st.session_state["filters"] = {}
                reset_session(new=True)
                st.session_state.pop("agent", None)
                st.success(f"✅ 已加载 {uploaded.name}")
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"加载失败：{e}")

    # 重置按钮：清当前 session 的数据集，回到默认
    if ds.ACTIVE is not None and st.button("🔄 重置为默认数据", width="stretch"):
        st.session_state.pop("dataset", None)
        st.session_state.pop("loaded_sig", None)
        st.session_state.pop("agent", None)
        st.session_state["filters"] = {}
        reset_session(new=True)
        st.rerun()

    if ds.ACTIVE is not None:
        st.caption(f"**当前**：`{ds.ACTIVE.name}`")
        st.caption(f"{len(ds.ACTIVE.df):,} 行 × {len(ds.ACTIVE.df.columns)} 列")
    else:
        st.warning("尚未加载任何数据集")

    st.divider()
    # 取最后一条 assistant 消息作为"本轮"
    last_stats = None
    for _m in reversed(st.session_state["messages"]):
        if _m.get("role") == "assistant" and _m.get("stats"):
            last_stats = _m["stats"]
            break

    st.markdown("### 🎯 本轮")
    if last_stats:
        lc1, lc2 = st.columns(2)
        lc1.metric("耗时(s)", f"{last_stats.get('duration', 0):.2f}")
        lc2.metric("工具调用", last_stats.get("tool_calls", 0))
        lc1.metric("Tokens 合计", f"{last_stats.get('tokens_total', 0):,}")
        lc2.metric("cached", f"{last_stats.get('tokens_cached', 0):,}")
        st.caption(
            f"in: {last_stats.get('tokens_in', 0):,} · out: {last_stats.get('tokens_out', 0):,}"
        )
    else:
        st.caption("尚未开始对话")

    st.markdown("### 📈 会话合计")
    agg = st.session_state["agg_stats"]
    sc1, sc2 = st.columns(2)
    sc1.metric("对话轮次", agg["turns"])
    sc2.metric("工具调用", agg["tool_calls"])
    sc1.metric("总耗时(s)", f"{agg['duration']:.1f}")
    sc2.metric("Tokens 合计", f"{agg['tokens_total']:,}")
    st.caption(
        f"in: {agg['tokens_in']:,} · out: {agg['tokens_out']:,} · cached: {agg.get('tokens_cached', 0):,}"
    )

    # 快捷筛选：从数据集自动提取分类列
    if ds.ACTIVE is not None and ds.ACTIVE.categorical_cols:
        st.divider()
        st.markdown("### 🔍 快捷筛选")
        st.caption("选中后会自动作为分析条件")
        # 只取唯一值 ≤ 15 的列，避免下拉太长
        for col in ds.ACTIVE.categorical_cols:
            uniq = ds.ACTIVE.df[col].dropna().unique()
            if len(uniq) > 15:
                continue
            opts = [str(x) for x in uniq]
            sel = st.multiselect(col[:40], opts,
                                 default=st.session_state["filters"].get(col, []),
                                 key=f"flt_{col}")
            if sel:
                st.session_state["filters"][col] = sel
            else:
                st.session_state["filters"].pop(col, None)

    st.divider()
    st.markdown("### 💬 会话")
    c1, c2 = st.columns(2)
    if c1.button("➕ 新对话", width="stretch"):
        persist_current()
        reset_session(new=True)
        st.rerun()
    if c2.button("🗑️ 清空", width="stretch"):
        reset_session(new=False)
        st.rerun()

    # 经验库统计（跨 session 全局）
    _exp_stats = exp.stats()
    if _exp_stats["total"] > 0:
        st.caption(
            f"🧠 经验库：👍 **{_exp_stats['up']}** · 👎 **{_exp_stats['down']}** "
            f"（其中显式 {_exp_stats['explicit']} 条，其余来自隐式识别）"
        )
    else:
        st.caption("🧠 经验库：尚无反馈数据")

    sessions = list_sessions()
    if sessions:
        st.caption("历史会话")
        current_sid = st.session_state["session_id"]
        for s in sessions[:15]:
            label = f"{'🟢 ' if s['id'] == current_sid else ''}{s['title'][:22]}  ·  {s['updated']}"
            if st.button(label, key=f"sess_{s['id']}", width="stretch"):
                persist_current()
                load_into_state(s["id"])
                st.rerun()

    st.divider()
    with st.expander("💡 示例问题"):
        for q in [
            "数据集整体概况",
            "告诉我主要分类列的分布情况",
            "举几个文本列的样本",
            "两个主要维度的交叉分析",
        ]:
            if st.button(q, width="stretch", key=f"ex_{q}"):
                st.session_state["pending_input"] = q
                st.rerun()

    if ds.ACTIVE is not None:
        with st.expander("📋 数据 Schema"):
            st.code(ds.ACTIVE.schema_summary, language="text")


# ============================================================
# 顶部：标题 + 指标卡
# ============================================================

st.title("📊 LLM Data Agent · 数据分析助手")
st.caption("LLM-Powered Natural Language Data Analysis · 上传 Excel / CSV 即可用自然语言提问")

if ds.ACTIVE is None:
    st.info("👈 请先在左侧上传数据文件")
    st.stop()

# 顶部指标卡（通用）
df_active = ds.ACTIVE.df
m1, m2, m3, m4 = st.columns(4)
m1.metric("数据行数", f"{len(df_active):,}")
m2.metric("数据列数", len(df_active.columns))
m3.metric("分类列", len(ds.ACTIVE.categorical_cols))
m4.metric("数值列", len(ds.ACTIVE.numeric_cols))


# ============================================================
# Tabs
# ============================================================

tab_chat, tab_dash, tab_raw = st.tabs(["💬 对话分析", "📊 Dashboard", "📁 原始数据"])


# ------------------------------------------------------------
# Tab 1：对话分析
# ------------------------------------------------------------
with tab_chat:
    if st.session_state["filters"]:
        chips = " ".join(f"`{k}={'/'.join(v)}`" for k, v in st.session_state["filters"].items())
        st.info(f"**当前筛选:** {chips}（会自动追加到你的问题中）")

    for idx, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("reasoning"):
                with st.expander("🤔 思考过程", expanded=False):
                    st.markdown(msg["reasoning"])
            if msg["role"] == "assistant" and msg.get("tools"):
                for i, ev in enumerate(msg["tools"]):
                    render_tool_result(ev["name"], ev["args"], ev["output"], msg_key=f"hist_{idx}_{i}")
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                s = msg.get("stats")
                if s:
                    st.caption(
                        f"⏱️ {s.get('duration', 0):.2f}s · 🔧 {s.get('tool_calls', 0)} 次 · "
                        f"🔤 tokens in/out/total = {s.get('tokens_in', 0)}/"
                        f"{s.get('tokens_out', 0)}/{s.get('tokens_total', 0)}"
                        f" · 💾 cached = {s.get('tokens_cached', 0)}"
                    )
                fc1, fc2, _ = st.columns([1, 1, 10])
                cur = st.session_state["feedback"].get(str(idx))
                if fc1.button("👍" if cur != "up" else "✅👍", key=f"up_{idx}"):
                    if cur != "up":
                        _record_feedback(idx, "up", source="explicit", confidence=1.0)
                    st.session_state["feedback"][str(idx)] = "up"
                    persist_current()
                    st.rerun()
                if fc2.button("👎" if cur != "down" else "✅👎", key=f"down_{idx}"):
                    if cur != "down":
                        _record_feedback(idx, "down", source="explicit", confidence=1.0)
                    st.session_state["feedback"][str(idx)] = "down"
                    persist_current()
                    st.rerun()

    user_input = st.chat_input("问点什么（例如：整体分布 / 某列柱状图 / 男性和女性差异）")
    if not user_input and "pending_input" in st.session_state:
        user_input = st.session_state.pop("pending_input")

    if user_input:
        # 隐式反馈：用户新消息若对"上一条 assistant 回答"表达明确肯定/否定，自动归档
        msgs_before = st.session_state["messages"]
        if msgs_before and msgs_before[-1].get("role") == "assistant":
            prev_idx = len(msgs_before) - 1
            if prev_idx not in st.session_state["implicit_marked"]:
                # 若已经有显式反馈，则不再覆盖
                if str(prev_idx) not in st.session_state["feedback"]:
                    label, conf, src = fb.detect(msgs_before[-1].get("content", ""), user_input)
                    if label and src:
                        _record_feedback(prev_idx, label, source=src, confidence=conf)
                        log.info("[streamlit] 隐式反馈命中：idx=%d label=%s conf=%.2f", prev_idx, label, conf)
                st.session_state["implicit_marked"].add(prev_idx)

        if st.session_state["filters"]:
            filter_hint = "（本次分析范围：" + ", ".join(
                f"{k}∈{v}" for k, v in st.session_state["filters"].items()
            ) + "，请在调用工具时把这些作为 filter 参数传入）"
            effective_input = user_input + "\n" + filter_hint
        else:
            effective_input = user_input

        st.session_state["messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            loading_placeholder = st.empty()
            loading_placeholder.markdown(
                """
                <div class="llm-loading">
                    <span class="llm-dot"></span>
                    <span class="llm-dot"></span>
                    <span class="llm-dot"></span>
                    <span class="llm-loading-text">正在思考…</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            reasoning_placeholder = st.empty()
            tool_container = st.container()
            text_placeholder = st.empty()
            agent = get_agent()
            msg_key = f"live_{int(time.time()*1000)}"
            try:
                new_history, final_text, tool_events, stats, reasoning_text = asyncio.run(
                    run_turn(agent, st.session_state["history"], effective_input,
                             text_placeholder, tool_container, msg_key,
                             reasoning_placeholder=reasoning_placeholder,
                             loading_placeholder=loading_placeholder)
                )
                st.session_state["history"] = new_history
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": final_text,
                    "reasoning": reasoning_text,
                    "tools": tool_events,
                    "stats": {
                        "duration": stats.run_duration,
                        "tool_calls": stats.tool_calls,
                        "tokens_in": stats.tokens_in,
                        "tokens_out": stats.tokens_out,
                        "tokens_total": stats.tokens_total,
                        "tokens_cached": stats.tokens_cached,
                    },
                })
                agg = st.session_state["agg_stats"]
                agg["turns"] += 1
                agg["tool_calls"] += stats.tool_calls
                agg["duration"] += stats.run_duration
                agg["tokens_in"] += stats.tokens_in
                agg["tokens_out"] += stats.tokens_out
                agg["tokens_total"] += stats.tokens_total
                agg["tokens_cached"] = agg.get("tokens_cached", 0) + stats.tokens_cached
                persist_current()
                log.info("[streamlit] 完成一轮 duration=%.2fs tools=%d tokens=%d",
                         stats.run_duration, stats.tool_calls, stats.tokens_total)
                st.rerun()
            except Exception as e:  # noqa: BLE001
                log.exception("[streamlit] 主循环异常")
                loading_placeholder.empty()
                st.error(f"调用失败：{e}")


# ------------------------------------------------------------
# Tab 2：Dashboard（自适应当前数据集）
# ------------------------------------------------------------
with tab_dash:
    # 自动挑一个"主指标"分类列：取唯一值 2-10、样本覆盖率最高的列
    primary = None
    candidates = []
    for c in ds.ACTIVE.categorical_cols:
        n = df_active[c].nunique(dropna=True)
        if 2 <= n <= 10:
            coverage = df_active[c].notna().sum() / len(df_active)
            candidates.append((c, n, coverage))
    candidates.sort(key=lambda x: -x[2])
    if candidates:
        # 让用户选一个主指标列
        picked = st.selectbox(
            "主指标列（用于概览图表）",
            [c for c, _, _ in candidates],
            index=0,
        )
        primary = picked

    if primary:
        st.markdown(f"#### `{primary}` 分布")
        vc = df_active[primary].value_counts(dropna=False).reset_index()
        vc.columns = [primary, "人数"]
        fig = px.bar(vc, x=primary, y="人数", text="人数", color=primary)
        fig.update_traces(textposition="outside")
        fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        _download_buttons(vc, key="dash_primary")

        # 其他分类列 × primary 的堆叠分布
        other_dims = [c for c in ds.ACTIVE.categorical_cols
                      if c != primary and 2 <= df_active[c].nunique(dropna=True) <= 15]
        if other_dims:
            st.markdown("#### 按其他维度的分布")
            cols_per_row = 2
            for i in range(0, min(len(other_dims), 4), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, dim in enumerate(other_dims[i:i + cols_per_row]):
                    with cols[j]:
                        try:
                            ct = pd.crosstab(df_active[dim], df_active[primary])
                            ct_long = ct.reset_index().melt(id_vars=dim, var_name=primary, value_name="人数")
                            fig2 = px.bar(ct_long, x=dim, y="人数", color=primary, text="人数")
                            fig2.update_traces(textposition="inside")
                            fig2.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
                            st.plotly_chart(fig2, width="stretch", key=f"dash_{dim}")
                        except Exception:
                            pass
    else:
        st.info("未检测到合适的分类列用于概览（需要有 2-10 个取值的列）。可以直接去「对话分析」提问。")

    # 文本列抽样
    if ds.ACTIVE.text_cols:
        st.markdown("#### 文本列样本（TOP 10）")
        for col in ds.ACTIVE.text_cols[:2]:
            with st.expander(col):
                samples = df_active[col].dropna().astype(str)
                samples = samples[samples.str.strip() != ""].head(10).tolist()
                for i, s in enumerate(samples, 1):
                    st.markdown(f"**{i}.** {s[:200]}")


# ------------------------------------------------------------
# Tab 3：原始数据
# ------------------------------------------------------------
with tab_raw:
    st.caption("可点击列名排序、使用右上角搜索框全文过滤")
    df_view = df_active
    for col, vals in st.session_state["filters"].items():
        if col in df_view.columns:
            df_view = df_view[df_view[col].astype(str).isin(vals)]
    st.caption(f"当前展示 {len(df_view):,} / {len(df_active):,} 行")
    obj_cols = df_view.select_dtypes(include="object").columns
    df_view_safe = df_view.astype({c: "string" for c in obj_cols}) if len(obj_cols) else df_view
    st.dataframe(df_view_safe, width="stretch", height=600)
    _download_buttons(df_view, key="raw_data")
