#!/usr/bin/env python3
"""NLPCC 2026 Task 10 — Experiment Report GUI (Streamlit)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from gui.data_loader import (  # noqa: E402
    BASELINE,
    EXPERIMENTS,
    GOLD_PATH,
    TRACK1_LABELS,
    available_experiments,
    build_sentence_index,
    figure_path,
    load_analysis_summary,
    load_gold_records,
    load_grace_decisions,
)

st.set_page_config(
    page_title="NLPCC Task10 实验报告",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABEL_COLORS = {
    "Supported": "#2ecc71",
    "Unsupported Entity": "#e74c3c",
    "Scope Overgeneralization": "#f39c12",
    "Unsupported Causal Mechanistic": "#9b59b6",
    "Contradiction": "#3498db",
}


def _badge(label: str) -> str:
    color = LABEL_COLORS.get(label, "#95a5a6")
    return f"<span style='background:{color};color:white;padding:2px 8px;border-radius:4px;font-size:0.85em'>{label}</span>"


def page_overview(summary: dict) -> None:
    st.header("📊 实验总览")
    st.caption("dev300 · Score = (Macro-F1 + PEM) / 2")

    rows = summary.get("summary", [])
    if rows:
        df = pd.DataFrame(rows)
        df = df.rename(
            columns={
                "id": "实验",
                "desc": "方法",
                "score": "Score",
                "macro_f1": "Macro-F1",
                "pem": "PEM",
                "sentence_accuracy": "句准确率",
            }
        )
        for col in ("Score", "Macro-F1", "PEM", "句准确率"):
            if col in df.columns:
                df[col] = df[col].map(lambda x: f"{x:.3f}")
        st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        p = figure_path("fig1_all_experiments_metrics.png")
        if p:
            st.image(str(p), caption="全实验指标对比")
    with c2:
        p = figure_path("fig2_focus_metrics.png")
        if p:
            st.image(str(p), caption="E5 / E8 / E10 对比")

    st.info(
        "**提交建议**：E5 Hybrid + Flat LLM（Score 最高，PEM 0.70）。"
        " E10 GRACE Macro-F1 最高但 PEM 极低，体现 Macro-F1 与 PEM 的 trade-off。"
    )


def page_compare(summary: dict) -> None:
    st.header("🔬 实验对比")

    focus = summary.get("focus", {})
    if not focus:
        st.warning("请先运行 `python scripts/analyze_report.py` 生成 analysis_summary.json")
        return

    exp_ids = list(focus.keys())
    selected = st.multiselect("选择实验", exp_ids, default=exp_ids)

    metric = st.radio("指标", ["score", "macro_f1", "pem", "sentence_accuracy"], horizontal=True)
    labels = {
        "score": "Score",
        "macro_f1": "Macro-F1",
        "pem": "PEM",
        "sentence_accuracy": "句准确率",
    }

    data = {labels[metric]: [focus[e][metric] for e in selected]}
    chart_df = pd.DataFrame(data, index=selected)
    st.bar_chart(chart_df)

    st.subheader("负类 Recall 对比")
    neg_labels = [
        ("Scope Overgeneralization", "Scope"),
        ("Unsupported Entity", "Entity"),
        ("Unsupported Causal Mechanistic", "Causal"),
        ("Contradiction", "Contradiction"),
    ]
    recall_rows = []
    for eid in selected:
        pl = focus[eid]["per_label"]
        row = {"实验": eid}
        for full, short in neg_labels:
            row[short] = pl[full]["recall"]
        recall_rows.append(row)
    st.dataframe(
        pd.DataFrame(recall_rows).style.format(
            {s: "{:.3f}" for _, s in neg_labels}
        ),
        use_container_width=True,
    )

    p = figure_path("fig4_per_class_f1.png")
    if p:
        st.image(str(p), caption="各类别 F1 对比")


def page_confusion(summary: dict) -> None:
    st.header("🎯 混淆矩阵 & 分层分析")

    p = figure_path("fig3_confusion_heatmaps.png")
    if p:
        st.image(str(p), caption="E5 / E8 / E10 混淆矩阵")

    focus = summary.get("focus", {})
    pick = st.selectbox("查看单系统混淆矩阵", list(focus.keys()) if focus else [])
    if pick and pick in focus:
        conf = focus[pick]["confusion"]
        labels_short = ["Sup", "Cau", "Ent", "Sco", "Con"]
        matrix = []
        for gold in TRACK1_LABELS:
            matrix.append([conf[gold][pred] for pred in TRACK1_LABELS])
        st.dataframe(
            pd.DataFrame(matrix, index=labels_short, columns=labels_short),
            use_container_width=True,
        )

    st.subheader("Evidence 数量分层")
    p2 = figure_path("fig5_evidence_strata.png")
    if p2:
        st.image(str(p2))


def page_samples() -> None:
    st.header("🔍 样本浏览器")

    avail = available_experiments()
    default_ids = [e["id"] for e in avail if e["id"] in ("E5", "E10", "E8 v2a")]
    exp_ids = st.multiselect(
        "对比系统",
        [e["id"] for e in avail],
        default=default_ids or [e["id"] for e in avail[:2]],
    )
    if not exp_ids:
        st.warning("请至少选择一个实验")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        label_filter = st.selectbox("Gold 标签筛选", ["全部"] + TRACK1_LABELS)
    with c2:
        mismatch_only = st.checkbox("仅显示至少一个系统预测错误", value=False)
    with c3:
        max_show = st.slider("最多显示条数", 10, 200, 30)

    views = build_sentence_index(
        exp_ids,
        label_filter=None if label_filter == "全部" else label_filter,
        mismatch_only=mismatch_only,
    )
    st.caption(f"共 {len(views)} 条匹配")

    for v in views[:max_show]:
        gold_html = " ".join(_badge(t) for t in v.gold_types)
        pred_parts = " · ".join(
            f"**{eid}**: {_badge(p)}" if p in TRACK1_LABELS else f"**{eid}**: {p}"
            for eid, p in v.predictions.items()
        )
        with st.expander(f"`{v.record_id}:{v.sent_idx}` · Gold: {v.gold_types[0]}"):
            st.markdown(f"**Gold:** {gold_html}", unsafe_allow_html=True)
            st.markdown(f"**预测:** {pred_parts}", unsafe_allow_html=True)
            st.write(v.sentence)


def page_grace() -> None:
    st.header("⚖️ GRACE 分析")

    p = figure_path("fig6_e10_override.png")
    if p:
        st.image(str(p), caption="E10 Override 转移 Top 8")

    decisions = load_grace_decisions()
    if not decisions:
        st.warning("未找到 dev300_grace_decisions.jsonl")
        return

    overrides = [d for d in decisions if d.get("overridden")]
    st.metric("Override 总数", len(overrides))
    st.metric("决策总数", len(decisions))

    show = st.selectbox(
        "查看决策类型",
        ["全部", "仅 Override", "Supported→Entity", "E5对/E10错"],
    )

    filtered = decisions
    if show == "仅 Override":
        filtered = overrides
    elif show == "Supported→Entity":
        filtered = [
            d
            for d in overrides
            if d.get("flat_label") == "Supported"
            and d.get("final_label") == "Unsupported Entity"
        ]

    for d in filtered[:50]:
        with st.expander(
            f"{d.get('record_id')}:{d.get('sent_idx')} "
            f"{d.get('flat_label')} → {d.get('final_label')}"
        ):
            st.json(
                {
                    "trigger": d.get("trigger"),
                    "probes": d.get("probes_requested"),
                    "overridden": d.get("overridden"),
                    "sentence": d.get("sentence", "")[:200],
                }
            )


def page_about() -> None:
    st.header("📖 实验设计说明")
    st.markdown(
        """
### 实验树

```
Hybrid Retrieval
       │
   E5 ──┬── E6 (Rerank)
       │
       ├── P3 / P3.5 (多阶段)
       ├── E7 / E7′ (Agentic)
       ├── E10 GRACE (+ ablations)
       └── E8 / E9 (微调)
```

### 评价指标

| 指标 | 含义 |
|------|------|
| **Macro-F1** | 五类均衡 F1 |
| **PEM** | 段落内全句都对才算对 |
| **Score** | (Macro-F1 + PEM) / 2 |

### 启动 GUI

```bash
cd baseline
bash scripts/run_gui.sh
```

### 更新数据

```bash
python scripts/analyze_report.py
```
        """
    )

    st.subheader("可用预测文件")
    for exp in EXPERIMENTS:
        path = BASELINE / exp["pred"]
        ok = "✅" if path.exists() else "⬜"
        st.text(f"{ok} {exp['id']}: {exp['pred']}")


def main() -> None:
    st.sidebar.title("NLPCC Task 10")
    st.sidebar.caption("Scientific Claim Verification · 实验报告")

    summary = load_analysis_summary() or {}

    pages: dict = {
        "总览": lambda: page_overview(summary),
        "实验对比": lambda: page_compare(summary),
        "混淆矩阵": lambda: page_confusion(summary),
        "样本浏览": page_samples,
        "GRACE 分析": page_grace,
        "实验说明": page_about,
    }
    choice = st.sidebar.radio("导航", list(pages.keys()))
    st.sidebar.divider()
    if GOLD_PATH.exists():
        st.sidebar.markdown(f"**Gold:** `{GOLD_PATH.name}`")
    if summary:
        st.sidebar.success("分析报告已加载")
    else:
        st.sidebar.warning("运行 analyze_report.py")

    pages[choice]()


if __name__ == "__main__":
    main()
