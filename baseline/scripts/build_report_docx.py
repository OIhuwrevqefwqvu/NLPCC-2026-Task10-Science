#!/usr/bin/env python3
"""Generate a 2000-word report DOCX with figures and table."""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn

BASELINE = Path(__file__).resolve().parents[1]
REPORT = BASELINE / "experiment_report"
FIGS = REPORT / "figures"
DOCX_OUT = REPORT / "完整正文2000字.docx"


TITLE = "基于 Hybrid RAG 与多阶段事实验证的 NLPCC 2026 Track 1 实验研究"

SECTIONS = [
    (
        "1 引言",
        """大语言模型在科学文献理解、摘要生成等场景中广泛应用，但其生成内容存在幻觉（Hallucination）风险，可能与原文证据不一致。检索增强生成（RAG）通过引入外部证据缓解知识缺失，但“证据是否真正支持生成内容”（Faithfulness）仍是开放问题。NLPCC 2026 Shared Task 10 Track 1 将这一问题形式化为 Scientific Claim Verification：给定科学声明段落及其证据 bundle（文本、图表标题），对段落内每个句子判断其为 Supported 或四类 guideline violation（Entity、Scope、Causal、Contradiction）。该任务的核心难点在于证据稀缺、标签极度不平衡（Supported 占比约 90%），且官方综合指标 Score = (Macro-F1 + PEM) / 2 同时要求句子级类别均衡与段落级全对率。因此，如何在保持高 PEM 的前提下提升细粒度负类识别，是本文研究的核心问题。""",
    ),
    (
        "2 实验设计与方法",
        """本文采用“建立基线 → 定位瓶颈 → 提出假设 → 分阶段验证”的科研路线。首先在本地固定划分 dev300（seed=42，300 段/1538 句）上建立统一评估协议，所有实验使用相同 gold 与评估脚本，确保可比性。基线系统 E5 采用 Hybrid RAG + Sentence-level Flat 分类：先对 evidence bundle 做文本展平，再用 BM25 + BGE-small + SPECTER 三路召回经 RRF 融合得到 top-5 证据，合并所有 text 证据后拼入 DeepSeek 提示，逐句输出 5 类标签。E5 作为后续所有实验的统一对照。在检索层，通过 E6（叠加 Cross-Encoder 重排）与 E5+OCR（Tesseract 全量拼接）验证“检索是否饱和”；在分类层，通过 P3 Cascade、P3.5 Conditional、E7 Agentic、E10 GRACE 验证“多阶段验证能否提升负类”；在模型层，通过 E8 QLoRA、E9 DeBERTa、E11 Guideline Probe LoRA 验证“本地轻量模型能否替代 API”。""",
    ),
    (
        "3 实验结果与分析",
        """表 1 给出 dev300 上主要实验结果。E5 取得最优综合分 Score 0.493、PEM 0.700，句准确率 93.7%；但 per-class 分析显示除 Contradiction 外，Entity、Scope、Causal 的 F1 均接近 0，说明基线采用高 Supported recall 策略换取高 PEM。E6 在 E5 上加 Cross-Encoder 重排后 Score 0.492，几乎无变化；E5+OCR 将 Tesseract 结果全量拼接后 Score 降至 0.465，表明当前检索栈已接近饱和，盲目增加证据反而引入噪声。""",
    ),
    (
        "",
        """多阶段验证实验揭示出清晰的 PEM–Macro-F1 trade-off。P3 v2 通过四步 YES/NO 加 flat 回退，Macro-F1 提升至 0.310，但 PEM 降至 0.523；E7 full 采用开放式 decompose verify，605 次 override 中 534 次改错，Score 跌至 0.129，说明无 ground 约束的验证不可信。本文提出的 E10 GRACE 将问题重形式化为 H₀(Supported) + guideline-routed checklist + witness gate：默认 Supported，仅当 probe 提供 evidence quote 时才拒绝默认假设。GRACE 取得全实验最高的 Macro-F1 0.353，但 717 次 override 中 631 次破坏 flat 正确预测，PEM 仅 0.100，说明 witness 约束方向正确，但 Router 触发阈值仍过宽。""",
    ),
    (
        "",
        """本地模型实验显示类别不平衡与任务形式是主要瓶颈。E8 v1 与 E9 均塌缩为“几乎全判 Supported”，Macro-F1 仅约 0.19；E8 v2a 加入负类过采样后 Score 0.451，仍不及 E5。E11 进一步将 5 类分类拆为 4 个二元 guideline probe，在 Qwen2.5-3B 4-bit QLoRA 上微调，每句跑 4 次 probe 后按优先级融合，结果 Score 0.237、PEM 0.257，证明单纯任务重形式化仍不足以解决 PEM 问题。综合来看，当前任务瓶颈不在检索，而在如何在段落级一致性约束下实现细粒度、可审计的事实验证。""",
    ),
    (
        "4 结论与展望",
        """本文围绕 NLPCC 2026 Track 1 构建了完整的实验链路，主要结论如下：第一，Hybrid RAG + Sentence-level Flat 分类在 dev300 上取得最优综合性能（Score 0.493, PEM 0.700），适合作为比赛提交方案；第二，检索与重排进一步升级收益有限，E6 与 E5+OCR 实验说明当前检索栈已饱和；第三，多阶段验证可提升 Macro-F1，但激进 override 会严重损害 PEM，E7 的负结果 falsify 了“开放式分解即可提升验证”的假设；第四，本地 QLoRA、Encoder 与 Probe LoRA 受类别不平衡与任务形式制约，未能超越 API 基线。未来工作包括：将 E11 probe 与 E5 flat prior 保守融合，仅在高置信 violated 且 quote 充分时才 override；利用 LLM 合成 Entity/Scope/Causal 负样本以缓解不平衡；引入 VLM 做 selective 图表验证，替代 Tesseract 全量 OCR；并将强模型推理链蒸馏至本地轻量模型。""",
    ),
]

FIGURES = [
    ("fig1_all_experiments_metrics.png", "图 1 全实验 Score/Macro-F1/PEM 对比"),
    ("fig2_focus_metrics.png", "图 2 E5、E8、E10 重点系统对比"),
    ("fig6_e10_override.png", "图 3 E10 GRACE 标签转移分析"),
]

RESULT_ROWS = [
    ("E5", "Hybrid + Flat LLM", "0.493", "0.285", "0.700"),
    ("E6", "+ CrossEncoder Rerank", "0.492", "0.283", "0.700"),
    ("P3 v2", "Cascade + flat fallback", "0.416", "0.310", "0.523"),
    ("E7 full", "Agentic (full)", "0.129", "0.206", "0.053"),
    ("E8 v2a", "LoRA + class balance", "0.451", "0.215", "0.687"),
    ("E9", "DeBERTa-v3 + Hybrid RAG", "0.438", "0.194", "0.683"),
    ("E10", "GRACE", "0.227", "0.353", "0.100"),
    ("E11", "Guideline Probe LoRA", "0.237", "0.218", "0.257"),
]


ABSTRACT = """大语言模型在科学文献理解中面临幻觉与事实一致性问题。NLPCC 2026 Task 10 Track 1 要求基于证据 bundle 对科学声明逐句进行事实验证。本文构建了完整的实验链路：首先建立 Hybrid RAG + Flat LLM 强基线（E5），然后在固定 dev300 协议下分阶段验证三类假设——检索是否饱和、多阶段验证能否提升负类识别、本地模型能否替代 API。实验发现，检索重排与全量 OCR 收益有限，多阶段验证虽能提高 Macro-F1 但严重损害 PEM，本地模型受类别不平衡影响塌缩。最终采用 E5 作为提交方案，并指出未来瓶颈在于细粒度、可审计的证据验证。"""


def _set_cn_font(run, name: str = "宋体", size: Pt = None, bold: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = size
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    if level == 0:
        _set_cn_font(run, "黑体", Pt(18), bold=True)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif level == 1:
        _set_cn_font(run, "黑体", Pt(14), bold=True)
    else:
        _set_cn_font(run, "黑体", Pt(12), bold=True)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE


def _add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0.3)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    _set_cn_font(run, "宋体", Pt(12))
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_table(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("表 1 主要实验结果（dev300）")
    _set_cn_font(run, "黑体", Pt(10.5), bold=True)

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(["实验", "方法", "Score", "Macro-F1", "PEM"]):
        run = hdr[i].paragraphs[0].add_run(h)
        _set_cn_font(run, "黑体", Pt(10.5), bold=True)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    for row in RESULT_ROWS:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            run = cells[i].paragraphs[0].add_run(v)
            _set_cn_font(run, "宋体", Pt(10.5))
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()


def _add_figure(doc: Document, filename: str, caption: str) -> None:
    fig_path = FIGS / filename
    if not fig_path.exists():
        p = doc.add_paragraph(f"[图缺失：{filename}]")
        _set_cn_font(p.runs[0], "宋体", Pt(10))
        return

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(fig_path), width=Inches(5.5))
    p.paragraph_format.space_after = Pt(3)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    _set_cn_font(run, "黑体", Pt(10.5))
    cap.paragraph_format.space_after = Pt(8)


def build() -> Path:
    doc = Document()

    # Title
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_p.add_run(TITLE)
    _set_cn_font(run, "黑体", Pt(18), bold=True)
    title_p.paragraph_format.space_after = Pt(12)

    # Abstract heading
    _add_heading(doc, "摘要", 1)
    _add_body(doc, ABSTRACT)

    # Sections
    for sec_title, text in SECTIONS:
        if sec_title:
            _add_heading(doc, sec_title, 1)
        _add_body(doc, text)
        if sec_title == "3 实验结果与分析":
            _add_table(doc)
            _add_figure(doc, *FIGURES[0])
            _add_figure(doc, *FIGURES[1])
        if sec_title == "4 结论与展望":
            _add_figure(doc, *FIGURES[2])

    doc.save(DOCX_OUT)
    return DOCX_OUT


if __name__ == "__main__":
    path = build()
    print(f"[docx] wrote {path}")
    sys.exit(0)
