#!/usr/bin/env python3
"""Generate a 10000-word training report DOCX with code, figures, and tables."""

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
DOCX_OUT = REPORT / "实训报告_万字版.docx"


TITLE = "NLPCC 2026 Task 10 Track 1 实训报告"
SUBTITLE = "基于 Hybrid RAG 与多阶段事实验证的科学声明验证实验"

# ===== 正文段落 (按章节顺序) =====
# 每个元组: (章节标题, [段落1, 段落2, ...], 图表列表, 代码列表)
# 代码列表元素: (语言, 代码内容)

CHAPTERS = []

# ---------- 封面信息 ----------
COVER_INFO = {
    "title": TITLE,
    "subtitle": SUBTITLE,
    "course": "自然语言处理前沿 / 实训项目",
    "team": "王紫烜、高雨平",
    "date": "2026 年 7 月",
}

# ---------- 摘要 ----------
ABSTRACT = (
    "本实训项目围绕 NLPCC 2026 Shared Task 10 Track 1——Scientific Claim Verification 任务展开。"
    "该任务要求给定科学声明段落及其证据 bundle，对段落中每个句子判定其属于 Supported 或四类 "
    "guideline violation。项目以“提出假设→分阶段验证→定位瓶颈”为科研路线，首先建立 Hybrid RAG "
    "+ Flat LLM 强基线（E5，dev300 Score 0.493），随后围绕三个递进假设展开实验：检索是否饱和、"
    "多阶段验证能否提升负类识别、本地模型能否替代 API。共完成 14 组实验（E0–E11），覆盖检索重排、"
    "Cascade、Agentic、GRACE、QLoRA、DeBERTa、Probe LoRA 等路线。实验逐步揭示：检索栈已接近饱和；"
    "多阶段验证虽能提升 Macro-F1（GRACE 最高 0.353），但无约束的 override 会严重损害 PEM；本地模型"
    "受类别不平衡影响塌缩。最终确认系统瓶颈不在检索，而在细粒度、可审计的 evidence-grounded 事实验证，"
    "并据此提出未来改进方向。"
)

# ---------- 第一章 ----------
CHAPTERS.append({
    "title": "第一章 实训目的",
    "sections": [
        {
            "subtitle": "1.1 项目背景：从 LLM 幻觉到科学声明验证",
            "paragraphs": [
                "近年来，大语言模型（LLM）在科学文献理解、摘要生成、问答系统等场景中得到广泛应用。然而，LLM 生成的内容存在幻觉（Hallucination）风险——即生成看似合理但与原文证据不一致的陈述。检索增强生成（Retrieval-Augmented Generation，RAG）通过引入外部证据缓解知识缺失问题，但“证据是否真正支持生成内容”（Faithfulness）仍是开放的研究问题：检索到的证据可能被断章取义，也可能与生成内容存在微妙的不一致。",
                "NLPCC 2026 Shared Task 10 将这一 Faithfulness 问题形式化为 Scientific Claim Verification 任务。其中 Track 1 的设定是：给定一个科学声明段落（claim）及其对应的证据 bundle（包含文本、图表标题、表格标题等），系统需要对 claim 段落中的每个句子输出一个五类标签之一——Supported（被证据支持）、Unsupported Entity（实体 unsupported）、Scope Overgeneralization（范围过度泛化）、Unsupported Causal Mechanistic（因果/机制 unsupported）或 Contradiction（与证据矛盾）。",
                "该任务有三个核心难点。第一，证据稀缺：平均每 claim 仅 1.2 条 evidence，97% 的 claim 只有 1–2 条证据。第二，标签极度不平衡：Supported 占比约 90%，四类负标签合计仅 10%，其中 Causal 和 Contradiction 各占约 1%。第三，评估指标存在内在张力：官方综合指标 Score = (Macro-F1 + PEM) / 2，其中 Macro-F1 要求五类均衡识别，而 PEM（Paragraph Exact Match）要求段落内所有句子全部正确——在 90% Supported 的分布下，高 PEM 倾向于“几乎全猜 Supported”策略，而高 Macro-F1 则要求积极识别负类，两者直接矛盾。",
                "正是这一指标张力构成了本实训的核心研究动机：如何在保持段落级一致性（PEM）的前提下，实现细粒度、可审计的负类事实验证？这一问题不仅关乎比赛分数，更触及 RAG 系统中 Faithfulness 验证的本质——即如何在不破坏整体生成质量的情况下，精准定位个别句子的证据不一致。",
            ],
        },
        {
            "subtitle": "1.2 实训目的",
            "paragraphs": [
                "基于上述背景，本实训的目的可归纳为四个层次，由浅入深递进：",
                "第一层（工程实现）：掌握 RAG 的完整实现流程——从 JSONL 数据解析、证据展平、Hybrid 检索（BM25 + 稠密向量 + RRF 融合）到证据合并与 Prompt 构建，形成可复现的端到端系统。",
                "第二层（方法探索）：理解并实践多阶段事实验证的多种策略——从简单 Flat 分类到 Cascade 多步验证、Agentic 按需分解、再到本文提出的 GRACE 非对称 checklist 框架，理解每种策略的适用条件与失败模式。",
                "第三层（模型部署）：探索本地轻量模型替代 API 大模型的可行性——通过 Qwen2.5-3B QLoRA 生成式微调、DeBERTa-v3 判别式分类、Guideline Probe LoRA 任务重形式化三条路线，评估在资源受限场景下的部署方案。",
                "第四层（科研素养）：培养“假设驱动”的实验设计能力——通过“提出假设 → 设计对照实验 → 验证/否定假设 → 得出结论 → 引出下一步”的科研路线，避免盲目调参，形成可解释、可复现的实验报告。这一能力是本实训最重要的目标。",
            ],
        },
        {
            "subtitle": "1.3 研究问题与实验路线",
            "paragraphs": [
                "本实训围绕一个核心问题和三个递进假设展开。核心问题是：在 NLPCC Track 1 任务的指标张力下，系统性能的真正瓶颈在哪里？为此，我们提出三个递进假设，分别对应检索、推理和模型三个层面：",
                "假设 H1（检索层）：当前性能瓶颈主要来自检索质量不足，更好的检索（Cross-Encoder 重排、多模态 OCR）能带来显著提升。",
                "假设 H2（推理层）：一次性五分类过于粗糙，多阶段事实验证（Cascade、Agentic、GRACE）能提升负类识别能力，从而提高 Macro-F1 且不严重损害 PEM。",
                "假设 H3（模型层）：本地轻量模型经微调后可接近或替代 API 大模型，降低部署成本。",
                "这三个假设构成了后续全部实验的逻辑骨架。实验设计遵循“先建立统一基线，再逐层验证假设”的漏斗式策略：每层实验只改变一个变量，其他条件固定，从而确保结论的可归因性。具体而言，所有实验在相同的 dev300 评估集（seed=42，300 claims / 1538 sentences）上运行，使用相同的官方评估脚本，仅在检索策略、分类器或模型三个维度之一进行变量控制。",
            ],
        },
    ],
})

# ---------- 第二章 ----------
CHAPTERS.append({
    "title": "第二章 实训内容",
    "sections": [
        {
            "subtitle": "2.1 任务定义与评估指标的内在张力",
            "paragraphs": [
                "在展开实验之前，需要先明确任务的形式化定义与评估指标，因为指标的设计直接决定了后续实验的优化方向。",
                "Track 1 任务的输入包括：claim_text（整段科学声明）、evidence_bundle（证据列表，每条为 text/image/table 类型）、sentence_label（句子切分与 gold 标签，仅 traindev 有）。输出为每个句子一个标签，Gold 允许多标签——预测命中 gold 中任一标签即算该句正确。",
                "官方评估指标有三个，它们之间存在内在张力，这一张力贯穿了本实训全部实验的设计与分析。Macro-F1 是五类标签 F1 的宏平均，考察类别均衡识别能力；PEM（Paragraph Exact Match）要求段落内所有句子全部正确才算 1，否则为 0，考察段落级一致性；Score = (Macro-F1 + PEM) / 2 是官方综合排名分。在 90% Supported 的数据分布下，“几乎全猜 Supported”可以获得很高的 PEM（因为大部分段落确实全对），但 Macro-F1 会很低（负类全部漏判）；反之，积极预测负类可以提升 Macro-F1，但一旦误判某个 Supported 句子，整个段落的 PEM 就归零。这一张力意味着：任何试图提升负类识别的改进，都必须极其谨慎地控制误判率，否则 PEM 的损失会抵消 Macro-F1 的增益。",
                "评估脚本为 offline_eval/evaluate.py，支持按行号（--match line）或按 id 字段（--match id）匹配 gold 与 prediction。本项目所有 dev300 实验统一使用 --match line，确保对比公平。",
            ],
        },
        {
            "subtitle": "2.2 数据集：极度不平衡下的评估挑战",
            "paragraphs": [
                "官方数据包括 traindev-track-1.jsonl（3333 claims，含 gold）、testp1-track-1.jsonl（提交用，无 gold）和 testp2-track-1.jsonl（第二阶段测试）。本实训使用 scripts/split_dev.py 将 traindev 3333 条按 seed=42 随机划分为 dev300（300 claims / 1538 sentences）和 train3033（3033 claims / 16009 sentences）。dev300 用于所有 ablation 评估，train3033 用于微调训练，两者互斥。",
                "代表性分析表明，dev300 在标签比例、证据结构、段落长度上与全量偏差均在 ±10% 以内，适合 E5/E6/P3 等系统间的相对比较。但需要注意一个关键局限：Causal 和 Contradiction 在 dev300 中分别仅有 22 和 23 句，单类 F1 的统计波动很大。这意味着稀有类的实验结论需要谨慎解读——一个 F1 从 0 到 0.1 的变化可能仅由 2–3 个样本的正确分类驱动。",
                "下表展示了五类标签的分布情况。Supported 占据 90% 以上，而四类负标签合计不足 10%。这种极度不平衡是后续 E8/E9/E11 微调实验中模型“塌缩为全猜 Supported”的根本原因，也是本实训需要重点应对的挑战。",
            ],
            "table": {
                "caption": "表 1 五类标签分布（traindev 全量）",
                "headers": ["标签", "含义", "全量占比", "dev300 句数（约）"],
                "rows": [
                    ["Supported", "被证据支持", "90.5%", "1393"],
                    ["Scope Overgeneralization", "范围过度泛化", "3.3%", "55"],
                    ["Unsupported Entity", "实体 unsupported", "3.5%", "51"],
                    ["Unsupported Causal Mechanistic", "因果/机制 unsupported", "1.5%", "22"],
                    ["Contradiction", "与证据矛盾", "1.2%", "23"],
                ],
            },
        },
        {
            "subtitle": "2.3 实训任务总览：从基线到瓶颈定位",
            "paragraphs": [
                "基于上述任务与数据分析，本实训的实验任务按“建立基线 → 验证 H1 → 验证 H2 → 验证 H3 → 综合分析”的递进逻辑展开，共完成 14 组实验（E0–E11）。每一组实验都旨在回答一个具体问题，而非简单地“试一种新方法”。",
                "第一步是建立统一基线（E0→E5）：先用 BM25 + record 模式跑全量弱基线 E0（Score 0.376），再用 Hybrid 检索 + sentence 模式跑 dev300 强基线 E5（Score 0.493）。E5 作为后续所有实验的对照。",
                "第二步验证 H1（E6、E5+OCR）：在 E5 基础上叠加 Cross-Encoder 重排和多模态 OCR，观察检索升级是否带来增益。",
                "第三步验证 H2（P3、P3.5、E7、E7′、E10）：逐步增加验证复杂度——从固定 Cascade 到条件验证、到开放式 Agentic、再到有 witness 约束的 GRACE，观察多阶段验证对 Macro-F1 和 PEM 的影响。",
                "第四步验证 H3（E8、E9、E11）：分别用 QLoRA 生成式微调、DeBERTa 判别式分类、Probe LoRA 任务重形式化三条路线，观察本地模型能否替代 API。",
                "第五步综合分析：汇总全部实验结果，通过混淆矩阵、决策日志和 PEM–Macro-F1 trade-off 分析，定位系统瓶颈并提出未来方向。",
                "这一设计的关键在于“逐层控制变量”：每一步只改变一个维度（检索/推理/模型），其余条件与 E5 保持一致，从而确保每组实验的结论都能归因到具体变量，而非“换了系统所以分数变了”。",
            ],
        },
    ],
})

# ---------- 第三章 ----------
CHAPTERS.append({
    "title": "第三章 方法实现",
    "sections": [
        {
            "subtitle": "3.1 系统总体架构",
            "paragraphs": [
                "第二章定义了任务与三个待验证假设，本章则回答“这些假设如何通过代码实现”。整个系统采用统一的推理管线 src/infer.py，支持 flat/cascade/hybrid/agentic/grace 五种分类器以及 BM25/Hybrid 两种检索后端。整体流程为：输入 JSONL → 数据加载（data_loader.py）→ 证据展平（evidence_builder.py）→ 检索（retrieval/）→ [可选] 重排（rerank/）→ 证据合并（prompt.py）→ 分类器 → 预测 JSONL → 离线评估（offline_eval/evaluate.py）。",
                "在 sentence 模式下（E5 及后续大部分实验），系统对 claim 中的每个句子独立进行检索和分类。检索 query 为当前待分类的句子文本，检索范围为该 claim 的 evidence bundle 展平后的文档集合。检索得到 top-5 证据后，与所有 text 类型证据合并、去重，拼入 LLM prompt 进行分类。",
                "Hybrid 检索是本系统的核心模块，由三路召回经 RRF（Reciprocal Rank Fusion）融合而成：BM25（稀疏词项匹配）、BGE-small-en-v1.5（通用语义向量）、allenai-specter（科学文献专用向量）。三路各自检索 candidate_k=30 候选，按 RRF 公式 score = Σ w/(k+rank) 融合后取 top-5。Embedding 在 DenseRetriever 中按 claim 在线计算，不预存磁盘向量库——这是因为每 claim 的 evidence 文档数量极少（平均 1.2 条），无需 FAISS 等大规模向量索引。",
                "本章后续按“数据 → 检索 → 基线 → 多阶段验证 → 本地模型”的工程依赖顺序展开。这一顺序与第四章“假设验证”顺序严格对应：3.2-3.3 为公共组件，3.4 为基线（对应 H1 起点），3.5-3.6 为多阶段验证（对应 H2），3.7-3.9 为本地模型（对应 H3）。读者可对照阅读。",
            ],
            "code": ("python", '''# src/retrieval/hybrid.py — Hybrid 检索 + RRF 融合
def reciprocal_rank_fusion(ranked_lists, *, k=60, weights=None):
    """多路召回结果经 RRF 融合：score = Σ w/(k+rank)"""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused = {}
    for retriever_idx, ranked in enumerate(ranked_lists):
        w = weights[retriever_idx]
        for rank, item in enumerate(ranked, start=1):
            doc_id = item.doc.doc_id
            rrf_score = w / (k + rank)
            if doc_id in fused:
                prev_doc, prev_score, prev_sources = fused[doc_id]
                fused[doc_id] = (prev_doc, prev_score + rrf_score,
                                 f"{prev_sources}+{item.source}")
            else:
                fused[doc_id] = (item.doc, rrf_score, item.source)
    merged = [ScoredDoc(doc=doc, score=score, source=f"rrf({sources})")
              for doc, score, sources in fused.values()]
    return sorted(merged, key=lambda x: x.score, reverse=True)

class HybridRetriever:
    """三路召回：BM25 + BGE-small + SPECTER → RRF → top_k"""
    def __init__(self, docs, *, candidate_k=30, top_k=5, profile="legacy"):
        self.docs = docs
        self.candidate_k = candidate_k
        self.top_k = top_k
        prof = get_profile(profile)
        self.bm25 = BM25Retriever(docs)
        self.bge = DenseRetriever(docs, prof.bge_model, "bge")
        self.specter = DenseRetriever(docs, prof.specter_model, "specter")

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredDoc]:
        bm25_ranked = self.bm25.retrieve(query, top_k=self.candidate_k)
        bge_ranked = self.bge.retrieve(query, top_k=self.candidate_k)
        specter_ranked = self.specter.retrieve(query, top_k=self.candidate_k)
        fused = reciprocal_rank_fusion([bm25_ranked, bge_ranked, specter_ranked])
        return fused[:top_k]

    def retrieve_docs(self, query: str, top_k: int = 5) -> list[EvidenceDoc]:
        return [item.doc for item in self.retrieve(query, top_k=top_k)]'''),
        },
        {
            "subtitle": "3.2 数据加载与证据展平",
            "paragraphs": [
                "数据加载模块 src/data_loader.py 负责将官方 JSONL 解析为 Track1Record 数据结构，包含 id、claim_text、evidence_bundle、sentences（SentenceItem 列表）等字段。SentenceItem 包含句子文本和 gold_types（gold 标签列表，支持多标签）。解析时支持两种 sentence_label 格式：纯字符串（仅句子，无 gold）和字典（含 sentence 和 types 字段）。不做分词、截断或 LaTeX 清洗，保持原文进入模型。",
                "证据展平模块 src/evidence_builder.py 将 evidence_bundle 中的 text/image/table 三类条目转换为可检索的 EvidenceDoc 列表。映射规则为：text 类型读取 text 字段、image 类型读取 image_caption、table 类型读取 table_caption。每个非空 caption 或文本片段生成一条 EvidenceDoc，带有 doc_id（如 img-0-0）、source_type、bundle_index 等元信息。当启用 OCR 时，通过 _merge_caption_ocr 函数将 Tesseract 提取的文本拼接到 caption 后面。",
            ],
            "code": ("python", '''# src/data_loader.py — JSONL 加载与解析
@dataclass
class SentenceItem:
    sentence: str
    gold_types: list[str] = field(default_factory=list)

@dataclass
class Track1Record:
    id: str
    claim_text: str
    evidence_bundle: list[dict[str, Any]]
    sentences: list[SentenceItem]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

def _parse_sentences(record: dict) -> list[SentenceItem]:
    """支持两种 sentence_label 格式：纯字符串或 {sentence, types}"""
    items = []
    for entry in record.get("sentence_label", []):
        if isinstance(entry, str):
            items.append(SentenceItem(sentence=entry))
        elif isinstance(entry, dict):
            items.append(SentenceItem(
                sentence=entry.get("sentence", ""),
                gold_types=entry.get("types", []) or [],
            ))
    return items

def load_jsonl(path: str | Path) -> list[Track1Record]:
    """读取 JSONL，逐行解析为 Track1Record 列表"""
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = json.loads(line.strip())
            records.append(Track1Record(
                id=_make_id(raw, line_no),
                claim_text=raw.get("claim_text", ""),
                evidence_bundle=raw.get("evidence_bundle", []) or [],
                sentences=_parse_sentences(raw),
                raw=raw,
            ))
    print(f"[data_loader] loaded {len(records)} records from {path}")
    return records'''),
        },
        {
            "subtitle": "3.2.1 证据展平完整实现",
            "paragraphs": [
                "下面是 evidence_builder.py 的完整实现。flatten_evidence 函数遍历 evidence_bundle 中的每个条目，根据 type 字段分别处理 text、image、table 三类证据。对于 image 和 table 类型，先提取 caption 文本，再根据是否启用 OCR 决定是否拼接 OCR 文本。每条证据生成一个 EvidenceDoc，包含 doc_id、text、source_type 等字段，供后续检索使用。",
            ],
            "code": ("python", '''# src/evidence_builder.py — 证据展平完整实现
@dataclass
class EvidenceDoc:
    doc_id: str
    text: str
    source_type: str  # text | image | table
    bundle_index: int
    caption_index: int
    img_path: str | None = None
    has_ocr: bool = False

def _collect_strings(value: Any) -> list[str]:
    """从 str / list[str] / None 中提取非空字符串列表"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [item.strip() for item in value
                if isinstance(item, str) and item.strip()]
    return []

def _merge_caption_ocr(caption: str, ocr_text: str, *,
                       min_caption_len: int = 0) -> tuple[str, bool]:
    """caption + OCR 文本合并；caption 足够长则不拼 OCR"""
    caption = caption.strip()
    ocr_text = ocr_text.strip()
    if min_caption_len > 0 and len(caption) >= min_caption_len:
        return caption, False  # caption 已足够长，跳过 OCR
    if not ocr_text:
        return caption, False
    if not caption:
        return f"[OCR extracted text]\\n{ocr_text}", True
    return f"{caption}\\n\\n[OCR extracted text]\\n{ocr_text}", True

def flatten_evidence(evidence_bundle: list[dict], *,
                     ocr_cache=None, ocr_min_caption_len: int = 0) -> list[EvidenceDoc]:
    """将 evidence_bundle 展平为可检索的 EvidenceDoc 列表"""
    docs = []
    for bundle_idx, item in enumerate(evidence_bundle):
        ev_type = (item.get("type") or "unknown").lower()
        img_path = image_path_from_bundle_item(item)
        ocr_text = ocr_cache.get(img_path) if ocr_cache else ""

        if ev_type == "text":
            # text 类型：直接提取 text 字段
            for cap_idx, text in enumerate(_collect_strings(item.get("text"))):
                docs.append(EvidenceDoc(
                    doc_id=f"txt-{bundle_idx}-{cap_idx}",
                    text=text, source_type="text",
                    bundle_index=bundle_idx, caption_index=cap_idx,
                ))
        elif ev_type == "image":
            # image 类型：提取 caption + 可选 OCR
            captions = _collect_strings(item.get("image_caption")) or [""]
            for cap_idx, caption in enumerate(captions):
                merged, has_ocr = _merge_caption_ocr(
                    caption, ocr_text, min_caption_len=ocr_min_caption_len)
                docs.append(EvidenceDoc(
                    doc_id=f"img-{bundle_idx}-{cap_idx}",
                    text=merged, source_type="image",
                    bundle_index=bundle_idx, caption_index=cap_idx,
                    img_path=img_path, has_ocr=has_ocr,
                ))
        elif ev_type == "table":
            # table 类型：提取 table_caption + 可选 OCR
            captions = _collect_strings(item.get("table_caption")) or [""]
            for cap_idx, caption in enumerate(captions):
                merged, has_ocr = _merge_caption_ocr(
                    caption, ocr_text, min_caption_len=ocr_min_caption_len)
                docs.append(EvidenceDoc(
                    doc_id=f"tbl-{bundle_idx}-{cap_idx}",
                    text=merged, source_type="table",
                    bundle_index=bundle_idx, caption_index=cap_idx,
                    img_path=img_path, has_ocr=has_ocr,
                ))
    print(f"[evidence_builder] flattened {len(docs)} docs "
          f"from {len(evidence_bundle)} bundle items")
    return docs'''),
        },
        {
            "subtitle": "3.3.1 BM25 与 Dense 检索器实现",
            "paragraphs": [
                "BM25Retriever 使用 rank_bm25 库实现稀疏检索，tokenize 函数用正则表达式提取词项并小写化。DenseRetriever 使用 sentence-transformers 加载 BGE-small-en-v1.5 和 allenai-specter 两个编码器，在构建索引时对所有文档批量 encode 并归一化，查询时计算 query embedding 与 corpus embedding 的点积（即余弦相似度）。两个编码器的模型实例缓存在 _MODEL_CACHE 中避免重复加载。",
            ],
            "code": ("python", '''# src/retrieval/bm25.py — BM25 稀疏检索
from rank_bm25 import BM25Okapi

def tokenize(text: str) -> list[str]:
    return re.findall(r"\\w+", text.lower())

class BM25Retriever:
    def __init__(self, docs: list[EvidenceDoc]):
        self.docs = docs
        self._corpus_tokens = [tokenize(d.text) for d in docs]
        self._bm25 = BM25Okapi(self._corpus_tokens) if docs else None

    def score_all(self, query: str) -> list[ScoredDoc]:
        if not self.docs or self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return [ScoredDoc(doc=d, score=0.0, source="bm25") for d in self.docs]
        scores = self._bm25.get_scores(tokens)
        return [ScoredDoc(doc=self.docs[i], score=float(scores[i]), source="bm25")
                for i in range(len(self.docs))]

    def retrieve(self, query: str, top_k: int = 30) -> list[ScoredDoc]:
        ranked = sorted(self.score_all(query), key=lambda x: x.score, reverse=True)
        return ranked[:min(top_k, len(ranked))]

# src/retrieval/dense.py — 稠密检索（BGE + SPECTER）
class DenseRetriever:
    """Encode corpus once, cosine-search per query"""
    def __init__(self, docs, model_name, source_tag, batch_size=32):
        self.docs = docs
        self.model_name = model_name
        self._embeddings = None
        if docs:
            self._build_index()

    def _build_index(self):
        """构建索引：批量 encode 所有文档"""
        model = _load_encoder(self.model_name)  # SentenceTransformer
        emb = model.encode(
            [d.text for d in self.docs],
            batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
        )
        self._embeddings = np.asarray(emb, dtype=np.float32)

    def score_all(self, query: str) -> list[ScoredDoc]:
        """查询：encode query → 点积打分"""
        model = _load_encoder(self.model_name)
        q = model.encode([query], normalize_embeddings=True,
                         convert_to_numpy=True)[0]
        scores = self._embeddings @ np.asarray(q, dtype=np.float32)
        return [ScoredDoc(doc=self.docs[i], score=float(scores[i]),
                          source=self.source_tag)
                for i in range(len(self.docs))]'''),
        },
        {
            "subtitle": "3.3.2 证据合并与 Prompt 构建",
            "paragraphs": [
                "证据合并策略 select_evidence_for_record 遵循以下规则：所有 source_type 为 text 的 EvidenceDoc 始终保留（因为文本证据通常最重要且数量少），然后叠加 Hybrid 检索到的 image/table caption（top-5），最后按 doc_id 去重。这一策略确保关键文本证据不丢失，同时通过检索补充相关的图表标题。",
                "Prompt 构建使用 SYSTEM_PROMPT_SENTENCE 模板，指示 LLM 作为科学声明验证系统，给定一个句子和检索到的证据 caption，输出一个标签名。LLM 客户端使用 OpenAI 兼容接口调用 DeepSeek API，temperature=0 保证确定性输出，thinking 模式关闭以降低延迟。",
            ],
            "code": ("python", '''# src/prompt.py — 证据合并 + Prompt 模板
SYSTEM_PROMPT_SENTENCE = f"""You are a scientific claim verification system for Track 1.
Given one claim sentence and retrieved evidence captions, assign exactly one label.

Allowed labels:
{LABELS_BLOCK}

Output ONLY the label name, nothing else."""

def select_evidence_for_record(all_docs, retrieved_docs):
    """text 证据始终保留 + 叠加检索到的 caption，按 doc_id 去重"""
    seen = set()
    selected = []
    for doc in all_docs:  # 1. 所有 text 类型证据始终保留
        if doc.source_type == "text" and doc.doc_id not in seen:
            seen.add(doc.doc_id)
            selected.append(doc)
    for doc in retrieved_docs:  # 2. 叠加检索到的 image/table caption
        if doc.doc_id not in seen:
            seen.add(doc.doc_id)
            selected.append(doc)
    return selected

def format_evidence_block(docs: list) -> str:
    """格式化证据为 LLM prompt 中的 evidence block"""
    parts = []
    for i, doc in enumerate(docs, 1):
        parts.append(f"[Evidence {i} | {doc.source_type}]\\n{doc.text}")
    return "\\n\\n".join(parts)

# src/llm.py — DeepSeek API 客户端
class LLMClassifier:
    def __init__(self, model="deepseek-v4-pro", temperature=0.0, max_tokens=512):
        self.model = model
        self.temperature = temperature
        key = os.environ.get("DEEPSEEK_API_KEY")
        self._client = OpenAI(api_key=key, base_url="https://api.deepseek.com")

    def _chat(self, system: str, user: str, max_tokens=None) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content or ""

    def classify_sentence(self, user_prompt: str) -> str:
        """Sentence-level：输出单个标签名"""
        raw = self._chat(SYSTEM_PROMPT_SENTENCE, user_prompt, max_tokens=32)
        return parse_single_label(raw)'''),
        },
        {
            "subtitle": "3.4 E5 基线：Hybrid RAG + Flat LLM",
            "paragraphs": [
                "在数据与检索模块就绪后，第一个问题是：仅靠“找到证据 + 一次性五分类”能做到什么程度？这对应 E5——本项目的统一基线。其流程为：对每个句子，用 Hybrid 检索（BM25 + BGE-small + SPECTER → RRF → top-5）获取相关证据，合并所有 text 证据后拼入 DeepSeek API 的 prompt，LLM 直接输出 5 类标签之一。E5 的设计哲学是“高 Supported recall 换取高 PEM”——在 90% Supported 的数据分布下，几乎全猜 Supported 可以获得很高的句准确率和 PEM，但牺牲了稀有负类的 Macro-F1。",
                "E5 在 dev300 上取得 Score 0.493、Macro-F1 0.285、PEM 0.700、句准确率 93.7%，是所有实验中综合性能最优的配置，因此被选为比赛提交方案。但其 per-class 分析揭示了一个关键缺口：Supported F1 高达 0.968，Contradiction F1 为 0.458，而 Entity、Scope、Causal 的 F1 均为 0——也就是说，E5 几乎完全没有识别出三类最常见的负标签。这一缺口构成了后续 Stage 3 实验的直接动机：能否通过更精细的验证流程提升负类识别，而又不破坏 E5 的高 PEM？",
                "下面是推理主循环 predict_record 的核心实现。该函数根据 config.classifier 选择 flat/cascade/agentic/grace 等分类器，在 sentence 模式下逐句检索、合并证据、调用分类器输出标签。支持 --resume 断点续跑，跳过已写入 output 的记录。",
            ],
            "code": ("python", '''# src/infer.py — 推理主循环（sentence 模式核心）
def predict_record(record, classifier, config, reranker=None,
                   grace=None, grace_stats=None, ocr_cache=None):
    # 1. 证据展平
    docs = flatten_evidence(record.evidence_bundle, ocr_cache=ocr_cache)
    # 2. 构建检索器（Hybrid = BM25 + BGE + SPECTER → RRF）
    retriever = _build_retriever(docs, config.retrieval, config.candidate_k)

    labels = []
    for sent_idx, sent_item in enumerate(record.sentences):
        # 3. 逐句检索 top-5 证据
        retrieved, rerank_results = retrieve_with_rerank(
            retriever, sent_item.sentence,
            candidate_k=config.candidate_k, top_k=config.top_k,
            reranker=reranker if config.use_rerank else None,
        )
        # 4. 证据合并（text 全保留 + 检索 caption）
        evidence = _merge_evidence(docs, retrieved)

        # 5. 分类器路由
        if config.classifier == "grace" and grace is not None:
            label = grace.classify(
                record.claim_text, sent_item.sentence, evidence,
                record_id=record.id, sent_idx=sent_idx)
        elif config.classifier == "agentic" and agentic is not None:
            label = agentic.classify(
                record.claim_text, sent_item.sentence, evidence,
                record_id=record.id, sent_idx=sent_idx)
        else:  # flat（E5 默认路径）
            prompt = build_sentence_prompt(record.claim_text, sent_item.sentence, evidence)
            label = classifier.classify_sentence(prompt)

        labels.append(label)
        print(f"[infer] id={record.id} sent={sent_idx} -> {label}")

    return PredictionRecord(id=record.id, labels=labels)'''),
            "code2": ("bash", '''# E5 运行命令
cd baseline
export HF_ENDPOINT=https://hf-mirror.com

python run.py \\
  --input outputs/dev_split_300/dev.jsonl \\
  --output outputs/dev300_hybrid.jsonl \\
  --retrieval hybrid \\
  --mode sentence \\
  --resume \\
  --eval --gold outputs/dev_split_300/dev.jsonl'''),
        },
        {
            "subtitle": "3.5 E7 Agentic：多阶段验证的首次尝试（负结果）",
            "paragraphs": [
                "E5 的 per-class 缺口引出第一个改进假设：一次性五分类过于粗糙，若让 LLM “先分解再验证”是否能识别更多负类？E7 Agentic 即这一假设的直接实现。其机制为：当 flat 分类为 Supported 且句子含 figure/accuracy/compared 等关键词时，触发 decompose_verify——LLM 将句子分解为多个原子 claim，逐一做 YES/NO 验证；当 flat 分类非 Supported 时，触发 suspected_negative 做定向 YES/NO 验证。两个触发路径都通过 override 改写 flat prior。",
                "E7 full 在 dev300 上 Score 仅 0.129、PEM 0.053，是所有实验中表现最差的。决策日志分析显示：605 次 override 中 534 次改错了 flat 的正确预测（net −503），主要误杀方向为 Supported→Entity（301）和 Supported→Contradiction（272）。E7′ conservative 关闭 decompose 后 Score 回升至 0.472，接近 E5，证实是 decompose verify 误触发导致的崩溃。",
                "E7 的失败机理分析给出了一个关键洞察：开放式 decompose verify 在无 ground 约束下不可信——LLM 生成的原子 claim 和 YES/NO 判断可能基于幻觉而非证据，由此产生的 override 会系统性破坏 E5 的高 PEM。这一负结果直接 motivates 了下一节 E10 GRACE 的核心设计：override 必须附带可校验的 witness。换句话说，E7 回答了“无约束多阶段验证会怎样”，而 E10 回答了“加上 witness 约束后会怎样”——两者构成一组对照实验。",
            ],
        },
        {
            "subtitle": "3.6 E10 GRACE：带 witness 约束的非对称事实验证",
            "paragraphs": [
                "承接 E7 的失败教训，E10 GRACE（Guideline-Routed Asymmetric Checklist Evaluation）是本项目的方法探索核心。其核心思想是将 Track 1 的对称五分类问题重新形式化为非对称 falsification：默认假设 H₀ 为句子 Supported，仅当 guideline probe 提供 evidence-grounded witness（证据引用）时才拒绝 H₀。这与 E7 Agentic 的本质区别在于：E7 的 override 无 ground 约束（LLM 说 violated 即可改写），而 GRACE 要求 witness 可校验——只有当 probe 提供的 quote 真实出现在证据文本中时，override 才被允许。",
                "GRACE 系统分为四个阶段：Stage A — Flat Prior（与 E5 相同的 flat 分类，1 次 LLM 调用）；Stage B — Guideline Router（1 次调用，根据句子内容激活 ≤2 个 probe）；Stage C — Witnessed Probe Bank（0–2 次调用，每个 probe 是二元 checklist，判断 violated/not_violated 并提供 witness quote）；Stage D — Asymmetric Fusion（确定性规则，无 LLM 调用，仅当 probe violated 且 witness 校验通过时才 override flat prior）。",
                "E10 在 dev300 上取得 Macro-F1 0.353（全实验最高，验证了 witness 约束确实让 probe 敢于激活负类），但 Score 仅 0.227、PEM 仅 0.100。决策日志分析显示：717 次 override 中仍有 631 次破坏了 flat 正确预测，witness 拦截 72 次但不足以抑制误 override。主要误杀方向仍为 Supported→Entity（467）。这说明 GRACE 的机制方向正确（能激活负类 probe），但 Router 触发阈值过宽、witness 门槛仍不足——这是未来改进的关键着力点。",
            ],
            "code": ("python", '''# src/grace/classifier.py — GRACE 核心分类逻辑
class GraceVerifier:
    """GRACE: Flat prior + Guideline Router + Witnessed Probe Bank + Fusion"""

    def classify(self, claim_text, sentence, evidence, *, record_id="", sent_idx=0):
        # Stage A: Flat Prior（与 E5 相同的 flat 分类）
        flat_label = self._flat(claim_text, sentence, evidence)

        if flat_label == "Supported":
            # Stage B: Guideline Router 激活 ≤2 个 probe
            probes = self._route(claim_text, sentence, evidence, flat_label)
            if not probes:
                final_label = "Supported"  # router 为空 → 直接 Supported
                trigger = "router_empty"
            else:
                # Stage C: 运行 probe + witness 校验
                probe_results = [self._run_probe(pid, claim_text, sentence, evidence)
                                 for pid in probes]
                # Stage D: 非对称融合（仅 witness 有效才 override）
                final_label = fuse_probe_results(
                    probe_results, require_witness=self.require_witness)
                trigger = "probe_override" if final_label != "Supported" else "probes_all_clear"
        else:
            # flat 已判负类 → probe 确认
            probes = self._route(claim_text, sentence, evidence, flat_label)
            probe_results = [self._run_probe(pid, ...) for pid in probes] if probes else []
            fused = fuse_probe_results(probe_results, require_witness=self.require_witness)
            final_label = fused if fused != "Supported" else flat_label
            trigger = "flat_negative_confirmed"

        overridden = final_label != flat_label
        if overridden:
            self.stats.overrides += 1
            print(f"[grace] override {flat_label} -> {final_label}")
        # 记录决策日志（用于后续 analyze_grace.py 分析）
        self._log(GraceDecisionRecord(record_id, sent_idx, sentence,
                                       flat_label, final_label, trigger, ...))
        return final_label

# src/grace/witness.py — Witness 校验
def validate_witness(witness: WitnessInfo, evidence_docs: list[EvidenceDoc]) -> bool:
    """校验 probe 提供的 quote 是否真实存在于证据中"""
    if witness is None:
        return False
    if witness.evidence_id < 1 or witness.evidence_id > len(evidence_docs):
        return False
    # 检查 quote 是否是 evidence 文本的子串（归一化后匹配）
    return quote_in_evidence(witness.quote, evidence_docs)

def quote_in_evidence(quote: str, evidence_docs: list[EvidenceDoc]) -> bool:
    norm_quote = _normalize_text(quote)  # 小写 + 去多余空格
    if len(norm_quote) < 4:  # 太短的 quote 不算有效 witness
        return False
    for doc in evidence_docs:
        if norm_quote in _normalize_text(doc.text):
            return True
    return False

# src/grace/fusion.py — 非对称融合
def fuse_probe_results(probe_results, *, require_witness=True):
    """返回最终 Track 1 标签；无有效 violation 则默认 Supported"""
    violated = []
    for result in probe_results:
        eff = result.effective_verdict if require_witness else result.verdict
        if eff == "violated":
            if require_witness and not result.witness_valid:
                continue  # witness 无效 → 跳过（不 override）
            violated.append(result)
    if not violated:
        return "Supported"
    # 按优先级选择：ENT > SCO > CAU > CON
    winner = min(violated, key=lambda p: PROBE_PRIORITY.index(p.probe.upper()))
    return PROBE_TO_LABEL.get(winner.probe.upper(), "Supported")'''),
            "figure": ("fig6_e10_override.png", "图 1 E10 GRACE 标签转移分析"),
        },
        {
            "subtitle": "3.7 E8 QLoRA：本地生成式微调",
            "paragraphs": [
                "Stage 3 实验确认了一个两难：API 大模型（E5/E10）能做细粒度判断，但调用昂贵且不可部署。由此引出 H3——本地轻量模型能否替代 API？E8 是第一条尝试路线，使用 Qwen2.5-3B-Instruct 作为基座模型，通过 4-bit QLoRA（r=16, alpha=32, dropout=0.05）进行指令微调，把 E5 的 flat 五分类能力蒸馏到 3B 本地模型上。训练数据由 scripts/build_lora_dataset_v2a.py 从 train3033 构建：每句生成一条 SFT 样本，包含 system/user/assistant 三条 message，evidence 模式为 full_bundle（展平全部证据，不做检索）。E8 v2a 在此基础上加入负类过采样（每负类 150 句，Supported 比例 ≤4:1）以缓解类别不平衡。",
                "结果却令人意外：E8 v1（无平衡）Score 0.438、Macro-F1 0.194，几乎全猜 Supported；E8 v2a（+平衡）Score 0.451、Macro-F1 0.215，Scope F1 略升至 0.107。两者句准确率均约 93.8%（因 gold 中 90%+ 为 Supported），但负类识别能力仍然很弱，均不及 E5 的 0.493。这说明在极度不平衡下，monolithic 5-way SFT 容易塌缩为“全猜 Supported”这一最稳策略——即“训练目标”本身就奖励塌缩。这一现象促使我们追问：是生成式架构的问题，还是任务形式的问题？下一节 E9 用判别式模型做对照。",
            ],
            "code": ("yaml", '''# finetune/configs/qwen25_3b_lora_v2a.yaml — E8 v2a 配置
base_model: /root/autodl-tmp/models/Qwen2.5-3B-Instruct
load_in_4bit: true
torch_dtype: bfloat16

lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj]

num_train_epochs: 3
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2.0e-4

evidence_mode: full_bundle
class_balance: oversample_negatives
target_per_negative: 150
max_supported_ratio: 4.0'''),
            "code2": ("python", '''# finetune/train_lora.py — QLoRA 训练核心
def train(cfg: LoraTrainConfig, *, dry_run=False, resume_from=None):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    # 1. 4-bit 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    # 2. 加载基座模型
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, quantization_config=bnb_config,
        device_map="auto", trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    # 3. 应用 LoRA adapter
    lora_config = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # ~1% params trainable
    # 4. 加载 SFT 数据（messages → chat template → text）
    train_ds = Dataset.from_list([_format_sample(r, tokenizer)
                                   for r in _load_jsonl_messages(cfg.train_file)])
    # 5. SFTTrainer 训练
    sft_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=0.03, logging_steps=10,
        eval_steps=50, save_steps=50, save_total_limit=3,
    )
    trainer = SFTTrainer(model=model, args=sft_args,
                         train_dataset=train_ds, tokenizer=tokenizer)
    trainer.train()
    model.save_pretrained(f"{cfg.output_dir}/final")  # 保存 LoRA adapter

# finetune/balance.py — 负类过采样
def balance_oversample_negatives(samples, *, target_per_negative=150,
                                 max_supported_ratio=4.0, seed=42):
    """每负类过采样至 target_per_negative，Supported 限制为 neg_total × ratio"""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for row in samples:
        by_label[row["meta"]["training_label"]].append(row)
    balanced = []
    for label in NEGATIVE_LABELS:  # 4 类负标签
        pool = by_label.get(label, [])
        for _ in range(target_per_negative):
            balanced.append(rng.choice(pool))  # 有放回过采样
    # Supported 限制比例
    cap = int(len(balanced) * max_supported_ratio)
    balanced.extend(rng.sample(by_label["Supported"], min(cap, len(by_label["Supported"]))))
    rng.shuffle(balanced)
    return balanced  # 如：600 负 + 2400 Supported = 3000'''),
        },
        {
            "subtitle": "3.8 E9 DeBERTa：判别式分类路线（对照 E8）",
            "paragraphs": [
                "为了排除“塌缩是生成式架构问题”这一可能，E9 改用判别式架构做对照。E9 采用 DeBERTa-v3-base 作为编码器，将 Track 1 建模为句级证据分类任务。输入为 Claim + Sentence + Evidence 拼接的单序列（max_length=512），输出 5 类 logits。训练使用 train3033，3 epoch，class_weight 为 sqrt 类权重（首跑 fp16 曾导致 NaN，改用 fp32 训练）。关键区别在于 E9 的证据使用 Hybrid top-5 检索（与 E5 对齐），而非 E8 的 full_bundle。",
                "E9 在 dev300 上取得 Score 0.438、Macro-F1 0.194，与 E8 v1 完全相同——两者均塌缩为全猜 Supported。这一对照结果直接证伪了“换架构就能解决塌缩”的猜想：塌缩不是生成式 vs 判别式的问题，而是 5-way 单标签 + 极度不平衡的任务形式问题。无论模型如何变化，只要训练目标奖励“全猜多数类”，模型就会塌缩。这把问题焦点从“换模型”转向“换任务形式”——下一节 E11 正是这一思路的体现。",
            ],
            "code": ("python", '''# encoder/train.py — E9 DeBERTa 训练核心
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

def _class_weights(train_rows, device):
    """sqrt 类权重缓解不平衡"""
    counts = Counter()
    for row in train_rows:
        label = row.get("label")
        if label in LABEL2ID:
            counts[LABEL2ID[label]] += 1
    total = sum(counts.values())
    weights = []
    for i in range(len(TRACK1_LABELS)):
        n = counts.get(i, 1)
        weights.append((total / (len(TRACK1_LABELS) * n)) ** 0.5)  # sqrt
    return torch.tensor(weights, device=device)'''),
        },
        {
            "subtitle": "3.9 E11 Guideline Probe LoRA：任务重形式化",
            "paragraphs": [
                "E8 与 E9 的对照揭示了塌缩根因在任务形式，而非模型。E11 据此尝试“换任务形式”——将 Track 1 的四类负标签拆为四个二元 guideline probe（ENT/SCO/CAU/CON），每个 probe 只判断 violated/not_violated，而非直接做 5 类分类。默认假设为 Supported，若所有 probe 均 not_violated 则输出 Supported，否则按优先级（ENT→SCO→CAU→CON）融合为最终标签。这与 E10 GRACE 的 probe 思路一脉相承，区别在于 E11 的 probe 是可训练的本地 LoRA，而 E10 的 probe 是 API prompt——E11 可视为“把 GRACE 的 probe 蒸馏到本地模型”的尝试。",
                "数据构建：在 train3033 上为每句生成 4 条 SFT 样本（每 probe 一条），gold 含某负类时该 probe 标为 violated、其余 not_violated，gold 仅 Supported 时四个 probe 均 not_violated。平衡后得到 1440 训练样本（每 violated 类 120，not_violated 各 240）。证据使用 Hybrid top-5（与 E5 对齐）。",
                "训练使用 Qwen2.5-3B 4-bit QLoRA，2 epoch，train_loss=1.484，token accuracy=0.737。推理时每句加载 LoRA adapter，结合 Hybrid 检索证据，依次跑 4 次 probe，经 fuse_probe_verdicts 融合后输出最终标签。E11 在 dev300 上取得 Score 0.237、Macro-F1 0.218、PEM 0.257，未超过 E8 v2a（0.451）。这一结果表明：单纯任务重形式化缓解了对称分类问题，但本地 probe 在没有 witness 约束和强基线兜底的情况下仍倾向于过度激活 violated，破坏 PEM。这与 E10 的结论相互印证——probe 需要“保守融合”而非“独立决策”，这也是未来工作 P1（E5 + Probe 保守融合）的直接依据。",
            ],
            "code": ("python", '''# finetune/probe_prompts.py — Probe SFT prompt 构建
VERDICTS = ("violated", "not_violated")

def probe_verdict_from_gold(gold_types: list[str], probe_id: ProbeId) -> str:
    """将多标签 gold 映射为二元 probe 目标"""
    label = PROBE_TO_LABEL[probe_id]  # ENT → Unsupported Entity
    return "violated" if label in gold_types else "not_violated"

def build_probe_sft_messages(probe_id, claim_text, sentence, evidence_docs, verdict):
    """构建单条 probe SFT 样本（system/user/assistant）"""
    system = PROBE_SYSTEM[probe_id].split("Return ONLY JSON")[0].strip()
    system += ("\\n\\nFor this fine-tuned probe, respond with exactly one token:\\n"
               "Verdict: violated\\nor\\nVerdict: not_violated")
    user = build_probe_prompt(probe_id, claim_text, sentence, evidence_docs)
    assistant = f"Verdict: {verdict}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]

def parse_probe_verdict(response: str) -> str:
    """解析模型输出 → violated | not_violated（默认 not_violated 保守）"""
    for line in reversed(response.splitlines()):
        if "verdict:" in line.lower():
            tail = line.lower().split("verdict:", 1)[1].strip()
            if "not_violated" in tail or "not violated" in tail:
                return "not_violated"
            if "violated" in tail:
                return "violated"
    return "not_violated"  # 默认保守，保护 PEM

# finetune/probe_fusion.py — 4 probe → 1 label 融合
def fuse_probe_verdicts(verdicts: dict[ProbeId, str], *, require_single=True):
    """默认 Supported; 若 probe violated 则按优先级选标签"""
    violated = []
    for probe_id in PROBE_PRIORITY:  # ENT -> SCO -> CAU -> CON
        v = verdicts.get(probe_id, "not_violated")
        if v == "violated":
            violated.append(probe_id)
    if not violated:
        return "Supported"  # 所有 probe 均 not_violated → Supported
    return PROBE_TO_LABEL[violated[0]]  # 取最高优先级

# finetune/infer_probe_lora.py — E11 推理（批量 4 probe）
def _predict_probe_verdicts_batch(model, tokenizer, claim_text, sentence,
                                  evidence_docs, *, max_new_tokens=12):
    """一次 batch 生成 4 个 probe 的 verdict"""
    prompts = []
    for probe_id in PROBE_IDS:  # ENT, SCO, CAU, CON
        messages = build_probe_sft_messages(
            probe_id, claim_text, sentence, evidence_docs, "not_violated")[:2]
        prompts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True))
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
    verdicts = {}
    for i, probe_id in enumerate(PROBE_IDS):
        generated = tokenizer.decode(out[i][inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)
        verdicts[probe_id] = parse_probe_verdict(generated)
    return verdicts  # {"ENT": "not_violated", "SCO": "violated", ...}

# 推理主循环
for record in tqdm(records):
    docs = flatten_evidence(record.evidence_bundle)
    retriever = HybridRetriever(docs, candidate_k=30)
    labels = []
    for sent_item in record.sentences:
        retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=5)
        evidence = select_evidence_for_record(docs, retrieved)
        verdicts = _predict_probe_verdicts_batch(
            model, tokenizer, record.claim_text, sent_item.sentence, evidence)
        label = fuse_probe_verdicts(verdicts)  # 4 probe → 1 label
        labels.append(label)
    predictions.append({"id": record.id, "labels": labels})'''),
        },
    ],
})

# ---------- 第四章 ----------
CHAPTERS.append({
    "title": "第四章 实验结果与分析",
    "sections": [
        {
            "subtitle": "4.1 实验结果总表与整体趋势",
            "paragraphs": [
                "第三章按工程模块依次介绍了各实验的实现，本章则按“假设验证”的逻辑重新组织这些实验结果，回答三个核心问题：检索是否是瓶颈（H1）、多阶段验证能否提升负类（H2）、本地模型能否替代 API（H3）。每个 Stage 的结论都会成为下一个 Stage 的起点。",
                "表 2 汇总了 dev300 上所有主要实验的官方评估指标。按 Score 降序排列，E5（Hybrid + Flat LLM）以 0.493 居首，E6（+Rerank）以 0.492 紧随其后，E7′ conservative 0.472 位列第三。值得注意的是，Score 排名与 Macro-F1 排名并不一致：E10 GRACE 的 Macro-F1 0.353 为全实验最高，但因 PEM 仅 0.100 导致 Score 排名靠后。这一不一致本身就是最重要的发现——它直接揭示了官方 Score = (Macro-F1 + PEM) / 2 指标下 PEM 与 Macro-F1 的 trade-off，也预示了 Stage 3 实验的核心矛盾。",
            ],
            "table": {
                "caption": "表 2 主要实验结果（dev300, seed=42, n=300 claims, 1538 sentences）",
                "headers": ["实验", "方法", "Score", "Macro-F1", "PEM", "句准确率"],
                "rows": [
                    ["E5", "Hybrid + Flat LLM", "0.493", "0.285", "0.700", "0.937"],
                    ["E6", "+ CrossEncoder Rerank", "0.492", "0.283", "0.700", "0.936"],
                    ["E7′", "Agentic (conservative)", "0.472", "0.254", "0.690", "0.938"],
                    ["E5+OCR", "Flat + full OCR", "0.465", "0.263", "0.667", "0.930"],
                    ["E8 v2a", "LoRA + class balance", "0.451", "0.215", "0.687", "0.938"],
                    ["E8 v1", "LoRA (no balance)", "0.438", "0.194", "0.683", "0.938"],
                    ["E9", "DeBERTa-v3 + Hybrid RAG", "0.438", "0.194", "0.683", "0.938"],
                    ["P3.5", "Conditional verify", "0.421", "0.289", "0.553", "0.854"],
                    ["P3 v2", "Cascade + flat fallback", "0.416", "0.310", "0.523", "0.839"],
                    ["E11", "Guideline Probe LoRA", "0.237", "0.218", "0.257", "0.637"],
                    ["E10", "GRACE", "0.227", "0.353", "0.100", "0.575"],
                    ["E7", "Agentic (full)", "0.129", "0.206", "0.053", "0.609"],
                ],
            },
            "figure": ("fig1_all_experiments_metrics.png", "图 2 全实验 Score/Macro-F1/PEM 对比"),
        },
        {
            "subtitle": "4.2 Stage 2：检索是否为瓶颈（验证 H1）",
            "paragraphs": [
                "Stage 2 实验部分否定 H1。E6 在 E5 基础上叠加 Cross-Encoder（ms-marco-MiniLM-L-6-v2）重排，Score 0.492 vs E5 0.493，Δ≈−0.001，几乎无变化。这表明在 E5 已使用 Hybrid top-5 检索的前提下，dev300 上检索候选空间已较饱和，重排无法进一步筛选出更相关的证据。",
                "E5+OCR 将 Tesseract OCR 结果全量拼接到 caption 后送入 Flat 分类，Score 降至 0.465（Δ−0.028）。分析原因：OCR 文本噪声大、长度过长，干扰了 LLM 对关键信息的提取。这一负结果说明 caption 仍是主信息源，盲目增加多模态文本反而有害，需转向选择性 OCR 或 VLM Image Verifier。",
                "综合 Stage 2，可以得出结论：当前数据规模下，检索栈已接近饱和，继续升级 retriever（重排、OCR）收益有限或为负。既然“找到更多证据”不再是瓶颈，那么 E5 的 Macro-F1 缺口（Entity/Scope/Causal 全为 0）就只能是“如何利用有限证据做判断”的问题——这正是 Stage 3 要回答的。",
            ],
        },
        {
            "subtitle": "4.3 Stage 3：多阶段验证能否提升负类（验证 H2）",
            "paragraphs": [
                "Stage 3 实验确认 H2 的一半：多阶段验证能够提升 Macro-F1，但以牺牲 PEM 为代价。P3 v2 Cascade 通过四步 YES/NO + flat 回退，Macro-F1 提升至 0.310（+0.025 vs E5），但 PEM 降至 0.523（−0.177）。P3.5 Conditional 的 rerank 置信度门控未能解决“置信度≠证据充分性”问题（Score 0.421）——一个高置信度的 Supported 预测，仍可能因为 LLM 没看到关键证据而错误。",
                "E7 full Agentic 采用开放式 decompose verify，Score 跌至 0.129——H2 的激进形式被 falsify。605 次 override 中 534 次改错（net −503），主要误杀方向为 Supported→Entity（301）和 Supported→Contradiction（272）。E7′ conservative 关闭 decompose 后 Score 0.472，接近 E5，证实误触发是主因。E7 的失败说明：无约束的“先分解再验证”只会引入更多 LLM 幻觉，而非更多真相。",
                "E10 GRACE 在 E7 的教训上加入 witness gate，取得全实验最高的 Macro-F1 0.353，但 717 次 override 中仍有 631 次破坏 flat 正确预测，PEM 仅 0.100。Witness gate 拦截 72 次，尚不足以抑制误 override。从 E7（无 witness）到 E10（有 witness）的演进构成一组关键对照：witness 约束确实让 probe 更敢激活负类（Macro-F1 从 0.206 升至 0.353），但门槛仍需收紧才能保护 PEM。这是本项目的方法贡献点——不是普通 ablation，而是机制层面的改进方向。",
                "Stage 3 的整体结论是：多阶段验证方向正确（能提升负类 recall），但 PEM 与 Macro-F1 的 trade-off 在当前机制下难以同时满足。一个自然的下一步是：能否用本地可训练模型替代昂贵的 API 来做这些 probe？这正是 Stage 4。",
            ],
            "figure": ("fig2_focus_metrics.png", "图 3 E5、E8、E10 重点系统指标对比"),
        },
        {
            "subtitle": "4.4 Stage 4：本地模型能否替代 API（验证 H3）",
            "paragraphs": [
                "Stage 4 实验否定 H3。E8 v1（QLoRA 无平衡）与 E9（DeBERTa）均塌缩为全猜 Supported，Score 0.438、Macro-F1 0.194，两者数值完全相同。E8 v2a 加入负类过采样后 Score 0.451，仍不及 E5 的 0.493。E11 Guideline Probe LoRA 通过任务重形式化（4× binary probe）尝试解决塌缩，Score 0.237，未超 E8 v2a。",
                "三个实验的共同结论是：在 90% Supported 分布下，monolithic 5-way 微调（无论生成式还是判别式）均倾向于塌缩为“全猜 Supported”的最稳策略。E11 的 probe 设计缓解了对称分类问题，但未解决 PEM。本地部署需结合类别重采样 + 与强基线融合，而非单独替换 API。",
                "从 E8→E9→E11 的演进也揭示了一个重要洞察：塌缩的根因不是模型能力不足（Qwen2.5-3B 和 DeBERTa 都是强模型），而是任务形式 + 数据分布。这一洞察把“如何让本地模型可用”的问题从“换更大的模型”重新定向到“换任务形式 + 合成数据 + 与 E5 融合”——这正是第五章未来工作的依据。",
            ],
        },
        {
            "subtitle": "4.5 PEM–Macro-F1 Trade-off：贯穿全部实验的核心矛盾",
            "paragraphs": [
                "Stage 2、3、4 的结论汇聚到同一点：PEM 与 Macro-F1 之间存在显著的 trade-off，且这一 trade-off 是理解全部实验结果的总钥匙。E5 采用高 Supported recall 策略，几乎不预测负类，因此 PEM 高（0.700）但 Macro-F1 低（0.285）。E10 GRACE 激活大量负类 probe，Macro-F1 高（0.353）但大量 Supported 被误杀，PEM 仅 0.100。P3 v2 处于中间态（Macro-F1 0.310, PEM 0.523）。",
                "在官方 Score = (Macro-F1 + PEM) / 2 指标下，由于数据 90% 为 Supported，PEM 权重实际更大——保持高 Supported recall 比“多猜对几个负类”更重要。这就是为什么 E5（PEM 优先）的 Score 高于 E10（Macro-F1 优先）。这一发现对任务理解和方法设计都有重要指导意义：任何改进若以牺牲 PEM 为代价提升 Macro-F1，在当前指标下都会得不偿失；真正的突破必须同时保护 PEM，这正是 GRACE witness gate 和未来“E5 + Probe 保守融合”想解决但尚未解决的问题。",
            ],
        },
        {
            "subtitle": "4.6 混淆矩阵与 Per-class 分析",
            "paragraphs": [
                "E5 的混淆矩阵显示：Supported 的 precision 0.945、recall 0.991、F1 0.968；Contradiction 的 F1 0.458；Entity、Scope、Causal 的 F1 均为 0（E5 几乎不预测这三类）。E10 的混淆矩阵显示：负类 recall 显著提升（Entity 0.95、Causal 0.80、Scope 0.61），但 precision 极低（Entity 0.08、Causal 0.07），导致大量 FP override。E10 的 Supported recall 仅 0.561（vs E5 的 0.991），这是 PEM 崩溃的直接原因。",
                "Evidence 数量分层分析显示：E5 在不同 evidence 规模（1 条/2 条/3+条）下句准确率稳定在 93.6%–94.1%；E10 全面下降至 46.8%–58.3%，且 evidence 越多下降越严重——这与 E10 的 override 策略相关（更多 evidence 可能触发更多 probe）。",
            ],
            "figure": ("fig3_confusion_heatmaps.png", "图 4 E5/E8/E10 混淆矩阵热力图"),
        },
    ],
})

# ---------- 第五章 ----------
CHAPTERS.append({
    "title": "第五章 总结与展望",
    "sections": [
        {
            "subtitle": "5.1 主要结论：从假设验证到瓶颈定位",
            "paragraphs": [
                "本实训围绕 NLPCC 2026 Track 1，按“建立基线 → 验证 H1（检索）→ 验证 H2（推理）→ 验证 H3（模型）→ 定位瓶颈”的科研路线展开。三个假设的验证结果如下，它们层层递进、彼此印证：",
                "关于 H1（检索）：在统一 dev300 协议下，Hybrid RAG + Sentence-level Flat 分类（E5）取得最优综合性能（Score 0.493, PEM 0.700），适合作为比赛提交方案；Hybrid 检索（BM25 + BGE + SPECTER → RRF）相对 BM25-only 是核心增益来源。但 Cross-Encoder 重排与全量 OCR 对 E5 增益有限或为负（E6 Δ≈0，E5+OCR Δ−0.028），表明检索栈在现有数据规模下已接近饱和。H1 被部分否定——检索不是当前主要瓶颈。",
                "关于 H2（推理）：多阶段验证（Cascade、GRACE）可提升 Macro-F1（最高 0.353），但激进 override 会严重降低 PEM。E7 full 的负结果（Score 0.129）falsify 了“开放式 decompose verify 即可提升验证”的假设，直接 motivates 了 GRACE 的 witness gate 设计；而 GRACE 虽取得最高 Macro-F1，PEM 仍仅 0.100。H2 被部分证实——多阶段验证方向正确，但 PEM-Macro-F1 trade-off 在当前机制下未解决。",
                "关于 H3（模型）：本地 QLoRA、Encoder 与 Probe LoRA 受类别不平衡（90% Supported）与任务形式（monolithic 5-way）制约，未能超越 API 基线。E8 与 E9 数值完全相同的塌缩现象，证伪了“换架构即可解决”的猜想，把根因定位到任务形式 + 数据分布。H3 被否定——本地模型不能简单替换 API。",
                "三个假设的验证共同指向一个总结论：当前任务的最大瓶颈不是 Retrieval，也不是模型能力，而是 Fine-grained Evidence Verification under paragraph-level consistency constraint——即在保持段落级一致性的前提下实现细粒度、可审计的负类事实验证。这一瓶颈的破解需要“可审计 falsification（GRACE 方向）+ 任务重形式化（E11 方向）+ 与强基线保守融合”三者的结合，而非单一技术的提升。",
            ],
        },
        {
            "subtitle": "5.2 提交方案与论文方法",
            "paragraphs": [
                "本项目的提交方案与论文方法探索是分离的：比赛提交采用 E5（Hybrid + Flat），因其 Score 和 PEM 双优；论文方法探索以 E10 GRACE 为核心（Macro-F1 最高 0.353），E11 Probe LoRA 为可训练延伸。两者的职责不同：E5 是“能用的最强系统”，GRACE/E11 是“理解为什么难以及如何改进”。",
            ],
            "table": {
                "caption": "表 3 提交方案与论文方法对比",
                "headers": ["角色", "配置", "Score", "Macro-F1", "PEM", "说明"],
                "rows": [
                    ["比赛提交", "E5 Hybrid + Flat", "0.493", "0.285", "0.700", "综合分与 PEM 最优"],
                    ["论文方法", "E10 GRACE", "0.227", "0.353", "0.100", "非对称 falsification 框架"],
                    ["方法延伸", "E11 Probe LoRA", "0.237", "0.218", "0.257", "可训练 probe，待与 E5 融合"],
                ],
            },
        },
        {
            "subtitle": "5.3 未来展望：基于实验瓶颈的改进路线",
            "paragraphs": [
                "第五章前两节已确认瓶颈在“细粒度事实验证 + 段落级一致性约束”。未来工作不是泛泛的“继续努力”，而是针对每个已定位的具体问题给出对应的改进方向，按优先级排列如下：",
                "P1 — E5 + Probe 保守融合（最优先，直接回应 Stage 3 + Stage 4 的共同结论）：E11 probe 单独 Score 0.237，但 Macro-F1 方向与 E10 一致。建议仅当 E5=Supported 且某 probe violated 且 witness quote 充分时才 override，以在保持 E5 高 PEM 前提下针对性提升负类 recall。这同时吸收了 E10 的 witness 思路和 E11 的可训练 probe，是把两条负结果路线“对冲”成正向增益的最直接尝试。",
                "P2 — 合成负样本（Synthetic Data，回应 E8/E9/E11 塌缩根因）：E8/E9/E11 塌缩的根因是 train 中 Supported 占 90%。建议利用 LLM 构造更多 Entity、Scope、Causal 负样本，通过过采样或 contrastive 训练缓解类别偏斜。这是从数据层面根治塌缩的方案。",
                "P3 — VLM 替代 OCR（回应 E5+OCR 负结果）：E5+OCR 的负结果（0.465）源于 Tesseract 噪声大。建议对图表类 evidence 使用 VLM 做 selective verification（仅对 caption 过短的图调用 VLM），而非全量拼接 OCR 文本。这是把 Stage 2 的负结果转化为正向多模态能力的方案。",
                "P4 — Reasoning Distillation（回应 E8 vs E5 的能力差距）：API E5 远强于本地 E8（0.493 vs 0.451）。建议利用强模型生成 witness/推理链，蒸馏至 Qwen2.5-3B，使本地模型获得可审计推理能力，从而在不依赖 API 的情况下复现 GRACE 的 witness 机制。",
                "P5 — Program-of-Thought / 结构化抽取（回应 E10 转移分析）：E10 转移分析显示 Supported→Entity 误杀最多（467 次），多为实体/数值类错误。建议对 claim 中的实体、指标、数值进行结构化抽取，结合规则引擎完成确定性验证，降低 LLM 幻觉式 override。",
                "这五条未来工作并非凭空设想，而是分别对应 Stage 2/3/4 实验中暴露的具体问题，构成“实验定位瓶颈 → 针对性改进”的完整闭环。",
            ],
        },
        {
            "subtitle": "5.4 局限性",
            "paragraphs": [
                "本实训存在以下局限性：第一，dev300 为本地随机划分，非 NLPCC 官方 dev/test，结论需在 testp1 上交叉验证。第二，Causal（22 句）和 Contradiction（23 句）在 dev300 绝对数量少，单类 F1 波动大。第三，E10′ conservative 和 E10−W ablation 因 API 余额不足中断（分别完成 63/300 和 13/300），未能完整验证 witness gate 的必要性。第四，E0（全量 record 模式，Score 0.376）与 dev300（sentence 模式）评估模式不同，不可直接比绝对 Score。",
            ],
        },
        {
            "subtitle": "5.5 实训心得",
            "paragraphs": [
                "通过本实训，我们深入理解了科学声明验证任务的核心挑战：不是简单地“找到证据”，而是“在证据约束下做出可审计的判断”。RAG 的 Retrieve 和 Augment 部分相对成熟，真正的瓶颈在 Generate 阶段的细粒度验证。多阶段验证（Cascade、Agentic、GRACE）的实验让我们认识到：增加 LLM 调用次数并不等于提升验证质量——无约束的 verify 反而可能引入更多幻觉。GRACE 的 witness gate 设计虽然当前效果有限，但其“可审计 falsification”的方向是正确的。",
                "此外，本地微调实验（E8/E9/E11）让我们深刻体会到类别不平衡对模型训练的影响：在 90% Supported 的分布下，模型会自然倾向于“全猜 Supported”这一最稳策略。这不仅是数据问题，更是任务形式问题——将五分类拆为二元 probe（E11）是正确的方向，但仍需与强基线融合才能实际生效。",
                "最后，本实训的实验设计采用了“提出假设 → 分阶段验证 → falsify/confirm”的科研路线，而非盲目调参。这种设计使实验结果具有可解释性：每个实验都回答了一个具体问题，每个结论都有数字支撑。这也是本报告所推荐的科学实验报告写作方式。",
            ],
        },
    ],
})


# ---------- 参考文献 ----------
REFERENCES = [
    "NLPCC 2026 Organizing Committee. NLPCC 2026 Shared Task 10: Scientific Claim Verification (Track 1)[EB/OL]. 2026. https://github.com/...",
    "Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[C]. Advances in Neural Information Processing Systems (NeurIPS), 2020.",
    "Ji Z, Lee N, Frieske R, et al. Survey of Hallucination in Natural Language Generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.",
    "Robertson S, Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond[J]. Foundations and Trends in Information Retrieval, 2009, 3(4): 333-389.",
    "Cormack G V, Clarke C L A, Buettcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods[C]. SIGIR, 2009: 758-759.",
    "Xiao Z, Zhang J, Yao T, et al. BGE: C-Pack: Packaged Resources To Advance General Chinese Embedding[J]. arXiv preprint arXiv:2309.07597, 2023.",
    "Cohan A, Feldman S, Beltagy I, et al. SPECTER: Document-level Representation Learning using Citation-informed Transformers[C]. ACL, 2020: 2270-2282.",
    "Reimers N, Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks[C]. EMNLP, 2019: 2380-2390.",
    "DeepSeek-AI. DeepSeek-V3 Technical Report[R]. arXiv preprint arXiv:2412.19437, 2024.",
    "Qwen Team. Qwen2.5: A Party of Foundation Models[EB/OL]. 2024. https://qwenlm.github.io/blog/qwen2.5/.",
    "Dettmers T, Pagnoni A, Holtzman A, et al. QLoRA: Efficient Finetuning of Quantized LLMs[C]. NeurIPS, 2023.",
    "Liu Y, Cao J, Li J, et al. PEFT: Parameter-Efficient Fine-Tuning Library[EB/OL]. 2023. https://github.com/huggingface/peft.",
    "He P, Liu X, Gao J, et al. DeBERTa: Decoding-enhanced BERT with Disentangled Attention[C]. ICLR, 2021.",
    "Wolf T, Debut L, Sanh V, et al. Transformers: State-of-the-Art Natural Language Processing[C]. EMNLP Demo, 2020: 38-45.",
    "von Werra L, Tunstall L, et al. TRL: Transformer Reinforcement Learning[EB/OL]. 2023. https://github.com/huggingface/trl.",
    "Thorne J, Vlachos A, Christodoulopoulos C, et al. The FEVER2.0 Shared Task[C]. EMNLP Workshop FEVER, 2018.",
    "Wadden D, Lin S, Lo K, et al. Fact or Fiction: Verifying Scientific Claims[C]. EMNLP, 2020: 7534-7550.",
    "Tang L, Shao R, Grattarola D, et al. MiniCheck: Efficient Fact-Checking of LLM-Generated Text[J]. arXiv preprint arXiv:2409.03129, 2024.",
    "Smith R. An Overview of the Tesseract OCR Engine[C]. ICDAR, 2007: 629-633.",
    "Kamphans T. rank_bm25: A Collection of BM25 Algorithms in Python[EB/OL]. https://github.com/dorianbrown/rank_bm25.",
]


# ===== DOCX 构建函数 =====

def _set_cn_font(run, name="宋体", size=None, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = size
    run.font.bold = bold
    if color:
        run.font.color.rgb = color
    else:
        run.font.color.rgb = RGBColor(0, 0, 0)


def _add_heading(doc, text, level):
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    sizes = {0: Pt(22), 1: Pt(16), 2: Pt(14), 3: Pt(12)}
    _set_cn_font(run, "黑体", sizes.get(level, Pt(12)), bold=True)
    p.paragraph_format.space_before = Pt(18 if level <= 1 else 12)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE


def _add_body(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0.3)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    _set_cn_font(run, "宋体", Pt(12))
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_code(doc, lang, code):
    """用单格表格包裹代码，确保 Word 中有边框+背景色+等宽字体显示"""
    # 语言标签
    label_p = doc.add_paragraph()
    label_p.paragraph_format.space_before = Pt(8)
    label_p.paragraph_format.space_after = Pt(2)
    label_run = label_p.add_run(f"【代码】{lang}")
    _set_cn_font(label_run, "黑体", Pt(9), bold=True, color=RGBColor(0, 100, 0))

    # 用 1×1 表格包裹代码（保证边框+背景在 Word 中可见）
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]

    # 设置单元格背景色
    from docx.oxml import OxmlElement
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), "F4F4F4")
    cell._tc.get_or_add_tcPr().append(shading)

    # 清除默认段落，逐行添加代码
    cell.paragraphs[0].text = ""
    lines = code.split("\n")
    for i, line in enumerate(lines):
        if i == 0:
            p = cell.paragraphs[0]
        else:
            p = cell.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent = Inches(0.05)
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(20, 20, 20)

    # 代码后空行
    doc.add_paragraph()


def _add_table(doc, caption, headers, rows):
    # 表标题
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(caption)
    _set_cn_font(run, "黑体", Pt(10.5), bold=True)
    p.paragraph_format.space_before = Pt(8)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        run = hdr[i].paragraphs[0].add_run(h)
        _set_cn_font(run, "黑体", Pt(10.5), bold=True)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            run = cells[i].paragraphs[0].add_run(str(v))
            _set_cn_font(run, "宋体", Pt(10))
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()


def _add_figure(doc, filename, caption):
    fig_path = FIGS / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if fig_path.exists():
        run = p.add_run()
        run.add_picture(str(fig_path), width=Inches(5.5))
    else:
        run = p.add_run(f"[图缺失：{filename}]")
        _set_cn_font(run, "宋体", Pt(10))
    p.paragraph_format.space_after = Pt(3)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    _set_cn_font(run, "黑体", Pt(10.5))
    cap.paragraph_format.space_after = Pt(10)


def _add_references(doc, items):
    """参考文献：编号 + 悬挂缩进，符合学术排版习惯"""
    for idx, ref in enumerate(items, start=1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Inches(0.45)
        pf.first_line_indent = Inches(-0.45)  # 悬挂缩进
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_after = Pt(3)
        run = p.add_run(f"[{idx}]  {ref}")
        _set_cn_font(run, "宋体", Pt(10.5))
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def build():
    doc = Document()

    # ===== 封面 =====
    for _ in range(6):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(COVER_INFO["title"])
    _set_cn_font(run, "黑体", Pt(26), bold=True)
    p.paragraph_format.space_after = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(COVER_INFO["subtitle"])
    _set_cn_font(run, "楷体", Pt(16))
    p.paragraph_format.space_after = Pt(30)

    for key, label in [("course", "课程"), ("team", "团队"), ("date", "日期")]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"{label}：{COVER_INFO[key]}")
        _set_cn_font(run, "宋体", Pt(14))
        p.paragraph_format.space_after = Pt(8)

    doc.add_page_break()

    # ===== 摘要 =====
    _add_heading(doc, "摘要", 1)
    _add_body(doc, ABSTRACT)
    doc.add_paragraph()

    # ===== 目录占位 =====
    _add_heading(doc, "目录", 1)
    p = doc.add_paragraph("（请在 Word 中插入自动目录：引用 → 目录 → 自动目录）")
    _set_cn_font(p.runs[0], "宋体", Pt(11))
    doc.add_page_break()

    # ===== 各章 =====
    for chap in CHAPTERS:
        _add_heading(doc, chap["title"], 1)
        for sec in chap["sections"]:
            _add_heading(doc, sec["subtitle"], 2)
            for para in sec.get("paragraphs", []):
                _add_body(doc, para)
            if "table" in sec:
                t = sec["table"]
                _add_table(doc, t["caption"], t["headers"], t["rows"])
            if "code" in sec:
                lang, code = sec["code"]
                _add_code(doc, lang, code)
            if "code2" in sec:
                lang, code = sec["code2"]
                _add_code(doc, lang, code)
            if "figure" in sec:
                fname, fcap = sec["figure"]
                _add_figure(doc, fname, fcap)
        doc.add_page_break()

    # ===== 参考文献 =====
    _add_heading(doc, "参考文献", 1)
    _add_references(doc, REFERENCES)
    doc.add_page_break()

    # ===== 附录 =====
    _add_heading(doc, "附录", 1)

    _add_heading(doc, "附录 A 实验编号对照表", 2)
    _add_table(doc, "表 A1 实验编号对照", 
               ["ID", "方法", "输出文件", "论文角色"],
               [
                   ["E0", "BM25 + Record", "traindev_predictions.jsonl", "全量弱基线"],
                   ["E5", "Hybrid + Flat LLM", "dev300_hybrid.jsonl", "主基线/提交"],
                   ["E6", "+ CrossEncoder Rerank", "dev300_hybrid_rerank.jsonl", "检索 ablation"],
                   ["P3 v2", "Cascade", "dev300_cascade_v2.jsonl", "多阶段 ablation"],
                   ["E7", "Agentic (full)", "dev300_agentic.jsonl", "负结果"],
                   ["E7′", "Agentic (conservative)", "dev300_e7p_conservative.jsonl", "保守对照"],
                   ["E8 v2a", "LoRA + balance", "dev300_lora_v2a_qwen3b.jsonl", "本地生成式"],
                   ["E9", "DeBERTa-v3 + RAG", "dev300_encoder_deberta.jsonl", "本地判别式"],
                   ["E10", "GRACE", "dev300_grace.jsonl", "核心 Method"],
                   ["E11", "Guideline Probe LoRA", "dev300_lora_e11_probe.jsonl", "方法延伸"],
               ])

    _add_heading(doc, "附录 B 复现命令", 2)
    _add_body(doc, "主基线 E5 复现命令如下，其他实验命令详见 experiment_report/05_experiment_procedures.md：")
    _add_code(doc, "bash", """cd baseline
export HF_ENDPOINT=https://hf-mirror.com

# E5: Hybrid + Flat
python run.py \\
  --input outputs/dev_split_300/dev.jsonl \\
  --output outputs/dev300_hybrid.jsonl \\
  --retrieval hybrid --mode sentence --resume \\
  --eval --gold outputs/dev_split_300/dev.jsonl

# E10: GRACE
bash scripts/run_e10.sh infer --resume
bash scripts/run_e10.sh eval

# E11: Probe LoRA
bash scripts/run_e11.sh build
bash scripts/run_e11.sh train
bash scripts/run_e11.sh infer
bash scripts/run_e11.sh eval""")

    _add_heading(doc, "附录 C 分工说明", 2)
    _add_table(doc, "表 C1 团队分工",
               ["成员", "负责模块"],
               [
                   ["王紫烜", "数据解析、dev 划分、离线评测、OCR 多模态、LoRA 数据导出、决策分析、实验归档"],
                   ["高雨平", "Hybrid RAG、Cascade/Conditional/Agentic/GRACE 方法实现、LoRA/Encoder 训练、实验设计与论文 Method"],
               ])

    _add_heading(doc, "附录 D 代码与资料包索引", 2)
    _add_body(doc, "本项目的核心代码已导出至 main_code/ 目录（92 个源文件），实验报告资料位于 experiment_report/ 目录（8 份 MD 文档 + 6 张图表 + CSV 结果表）。详细索引见 experiment_report/README.md。")

    doc.save(DOCX_OUT)
    return DOCX_OUT


if __name__ == "__main__":
    path = build()
    print(f"[docx] wrote {path}")
    sys.exit(0)
