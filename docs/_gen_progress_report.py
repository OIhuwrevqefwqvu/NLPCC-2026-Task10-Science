#!/usr/bin/env python3
"""Generate Track 1 progress report — compatible DOCX + HTML fallback."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm
from docx.oxml.ns import qn

DOCS = Path(__file__).resolve().parent
DOCX_OUT = DOCS / "20260703_2037_track1_progress_report.docx"
HTML_OUT = DOCS / "20260703_2037_track1_progress_report.html"


def setup_document(doc: Document) -> None:
    """Set default Chinese-friendly font on Normal style."""
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(3.0)


def add_center_title(doc: Document, text: str, size: int = 22) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_center_sub(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def add_heading1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14)
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)


def add_heading2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(12)
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)


def add_text(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    hdr = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for ri, row in enumerate(rows):
        cells = tbl.rows[ri + 1].cells
        for ci, val in enumerate(row):
            cells[ci].text = val
    doc.add_paragraph("")


CONTENT = {
    "title": "NLPCC 2026 Task 10 Track 1 进度报告",
    "subtitle": "科学声明验证 — 从数据集到可运行 Baseline 的完整实现记录",
    "date": "2026年07月03日",
}


def build_docx() -> Path:
    doc = Document()
    setup_document(doc)

    add_center_title(doc, CONTENT["title"])
    add_center_sub(doc, CONTENT["subtitle"])
    add_center_sub(doc, f"报告日期：{CONTENT['date']}")
    doc.add_paragraph("")

    add_heading1(doc, "一、选题方向与任务定位")
    add_text(
        doc,
        "本课题参与 NLPCC 2026 共享任务 10「AI 辅助科学报告的可靠性」，"
        "聚焦 Track 1：面向实验结果的陈述级忠实性判定（Scientific Claim Verification）。"
        "项目起点：仅有官方数据集（traindev / testp1）与 GUIDELINES 任务文档，无任何代码。"
    )

    add_heading2(doc, "1.1 为什么选择 Track 1")
    add_bullets(
        doc,
        [
            "任务目标清晰：判断 claim 段落中每个句子是否被实验证据忠实支持。",
            "数据完整可用：训练开发集 3,333 条、17,547 句，含 5 类标签，支持本地离线评测。",
            "技术路线可渐进：先「检索 + 大模型 Prompt」快速 baseline，再升级微调模型。",
            "与现有能力匹配：BM25、Prompt Engineering、JSONL 处理均为成熟技术栈。",
        ],
    )

    add_heading2(doc, "1.2 任务定义")
    add_table(
        doc,
        ["维度", "说明"],
        [
            ["输入", "claim_text + evidence_bundle + sentence_label（句子列表）"],
            ["输出", "每句一个标签，官方 5 类"],
            ["评测", "Macro-F1 + PEM，Score = (F1 + PEM) / 2"],
            ["提交", "testp1/testp2 预测 JSONL → Codabench（测试集标签隐藏）"],
        ],
    )

    add_heading2(doc, "1.3 五类官方标签")
    add_table(
        doc,
        ["标签", "含义"],
        [
            ["Supported", "句子被证据充分支持"],
            ["Unsupported Causal Mechanistic", "因果/机制解释超出证据"],
            ["Unsupported Entity", "提及证据不支持的实体"],
            ["Scope Overgeneralization", "结论推广超出证据范围"],
            ["Contradiction", "与证据直接矛盾"],
        ],
    )

    add_heading1(doc, "二、整体设计思路")
    add_text(doc, "采用「先跑通、再对齐、后优化」三阶段策略，核心范式：Retrieve → Classify。")
    add_bullets(
        doc,
        [
            "证据展平：从 evidence_bundle 提取 text / image_caption / table_caption。",
            "BM25 检索：按 claim 或句子检索 top-k 证据，压缩 LLM 上下文。",
            "LLM 分类：DeepSeek deepseek-v4-pro 输出官方 5 类标签。",
            "格式输出：{id, labels} JSONL，对接 offline_eval 与 Codabench。",
        ],
    )

    add_heading2(doc, "2.1 双路线规划")
    add_table(
        doc,
        ["路线", "目录", "定位"],
        [
            ["Route A（主线）", "baseline/", "BM25 + DeepSeek，快速跑通与提交"],
            ["Route B（冲分）", "track1/", "DeBERTa + EvidenceFusion 微调"],
        ],
    )

    add_heading2(doc, "2.2 关键设计决策")
    add_bullets(
        doc,
        [
            "初版仅用 caption 文本，降低多模态复杂度。",
            "record 模式：整段 claim 一次 LLM 调用，减少 API 次数。",
            "text 证据始终保留，不依赖 BM25 命中。",
            "traindev 本地评测，testp 提交 Codabench。",
        ],
    )

    add_heading1(doc, "三、已实现内容")
    add_heading2(doc, "3.1 baseline/ 模块清单")
    add_table(
        doc,
        ["模块", "功能"],
        [
            ["run.py", "CLI：--mode / --eval / --gold / --dry-run"],
            ["data_loader.py", "JSONL 加载与字段解析"],
            ["evidence_builder.py", "证据展平"],
            ["retriever.py", "BM25 检索"],
            ["prompt.py", "5 类 Prompt（record / sentence）"],
            ["llm.py", "DeepSeek API（OpenAI 兼容）"],
            ["infer.py", "端到端推理流水线"],
            ["labels.py", "官方标签定义"],
        ],
    )

    add_heading2(doc, "3.2 今日实现时间线（2026-07-03）")
    add_table(
        doc,
        ["时间", "里程碑", "状态"],
        [
            ["16:00", "从零搭建 BM25 + LLM 二分类 baseline", "完成"],
            ["16:11", "接入 DeepSeek，修复 thinking 空回复", "完成"],
            ["17:43", "testp1 全量推理 586 条", "完成"],
            ["19:52", "升级 5 类标签 + record 模式 + 自动评测", "完成"],
            ["19:55", "traindev 20 条小样评测 Score 20.74%", "完成"],
            ["19:55+", "traindev 全量 3333 条推理", "进行中"],
        ],
    )

    add_heading1(doc, "四、结果与产出")
    add_heading2(doc, "4.1 离线评测（traindev 20 条，5 类版本）")
    add_table(
        doc,
        ["指标", "数值"],
        [
            ["Score（排名分）", "20.74%"],
            ["Macro-F1", "31.49%"],
            ["PEM（段落完全匹配）", "10.00%"],
            ["句子准确率", "69.23%"],
        ],
    )
    add_text(
        doc,
        "观察：Supported F1 约 81.7%；Scope Overgeneralization、Unsupported Entity 的 F1 为 0，"
        "是当前主要瓶颈。"
    )

    add_heading2(doc, "4.2 产出文件")
    add_table(
        doc,
        ["文件", "说明"],
        [
            ["baseline/outputs/testp1_predictions.jsonl", "586 条 testp1 预测（可提交）"],
            ["baseline/outputs/traindev_pred_20_eval_result.json", "20 条小样评测报告"],
            ["baseline/outputs/traindev_predictions.jsonl", "全量 traindev 推理（进行中）"],
            ["docs/20260703_2013_track1_implementation.md", "实现思路文档"],
        ],
    )

    add_heading2(doc, "4.3 已完成事项")
    add_bullets(
        doc,
        [
            "完整 baseline 代码库（7 模块 + CLI + .env 配置）",
            "DeepSeek API 接入与稳定性修复",
            "testp1 全量预测 586 条",
            "5 类官方标签对齐 GUIDELINES",
            "离线评测流程打通",
            "20 条小样量化评分",
        ],
    )

    add_heading1(doc, "五、问题与经验")
    add_bullets(
        doc,
        [
            "负类识别弱：LLM 倾向预测 Supported，Scope/Entity 几乎无法识别。",
            "PEM 极严格：一句错整段作废。",
            "DeepSeek thinking 模型需关闭 thinking 或增大 max_tokens。",
            "测试集无标签，必须在 traindev 上建立评测闭环。",
        ],
    )

    add_heading1(doc, "六、明日工作计划（2026-07-04）")
    add_heading2(doc, "6.1 P0 — 完成评测闭环")
    add_bullets(
        doc,
        [
            "等待 traindev 全量推理完成，获取完整 Score。",
            "分析 per_label 混淆，定位低 F1 类别。",
            "5 类版本重跑 testp1，提交 Codabench。",
        ],
    )
    add_heading2(doc, "6.2 P1 — Prompt 优化")
    add_bullets(
        doc,
        [
            "加入 few-shot 示例与 5 类边界定义。",
            "对比 record vs sentence 模式。",
            "尝试 cross-encoder rerank 提升检索。",
        ],
    )
    add_heading2(doc, "6.3 P2 — 模型路线")
    add_bullets(
        doc,
        [
            "评估 DeBERTa EvidenceFusion 微调（仓库已有框架）。",
            "探索 LLM + 微调模型集成方案。",
        ],
    )

    add_heading1(doc, "七、总结")
    add_text(
        doc,
        "2026年07月03日，从「零代码 + 仅有数据集」出发，完成了 Track 1 完整 BM25 + DeepSeek baseline："
        "数据加载、证据检索、5 类 LLM 分类、离线评测与提交格式均已打通。"
        "testp1 586 条预测已产出；traindev 小样 Score 20.74%；全量评测进行中。"
        "明日重点：全量评分、Prompt 优化、平台提交。"
    )

    doc.save(DOCX_OUT)
    print(f"[docx] {DOCX_OUT}")
    return DOCX_OUT


def build_html() -> Path:
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{CONTENT['title']}</title>
<style>
body {{ font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; line-height: 1.8; color: #222; }}
h1 {{ text-align: center; font-size: 24px; border-bottom: 2px solid #333; padding-bottom: 10px; }}
h2 {{ font-size: 18px; margin-top: 28px; color: #1a1a1a; border-left: 4px solid #2563eb; padding-left: 10px; }}
h3 {{ font-size: 15px; margin-top: 18px; }}
.subtitle {{ text-align: center; color: #666; font-size: 14px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 14px; }}
th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
th {{ background: #f0f4ff; font-weight: bold; }}
ul {{ padding-left: 24px; }}
li {{ margin: 4px 0; }}
.note {{ background: #fffbeb; border: 1px solid #f59e0b; padding: 12px 16px; border-radius: 6px; font-size: 14px; }}
</style>
</head>
<body>
<h1>{CONTENT['title']}</h1>
<p class="subtitle">{CONTENT['subtitle']}<br>报告日期：{CONTENT['date']}</p>

<div class="note">
<b>打开说明：</b>请用 Microsoft Word、WPS 或 LibreOffice 打开 .docx 文件。
若在 Cursor/VS Code 中打开 docx 会显示乱码（那是压缩包内部 XML，不是文档内容）。
也可直接打开同目录下的 .html 文件在浏览器中阅读。
</div>

<h2>一、选题方向与任务定位</h2>
<p>本课题参与 NLPCC 2026 共享任务 10，聚焦 Track 1：陈述级科学声明验证。起点：仅有数据集与 GUIDELINES，零代码。</p>
<h3>1.1 为什么选 Track 1</h3>
<ul>
<li>任务目标清晰，数据完整（3333 条 / 17547 句）</li>
<li>可渐进：检索+Prompt → 微调模型</li>
<li>技术栈成熟：BM25、LLM、JSONL</li>
</ul>

<h3>1.2 五类标签</h3>
<table>
<tr><th>标签</th><th>含义</th></tr>
<tr><td>Supported</td><td>被证据充分支持</td></tr>
<tr><td>Unsupported Causal Mechanistic</td><td>因果/机制超出证据</td></tr>
<tr><td>Unsupported Entity</td><td>实体不被证据支持</td></tr>
<tr><td>Scope Overgeneralization</td><td>结论过度泛化</td></tr>
<tr><td>Contradiction</td><td>与证据矛盾</td></tr>
</table>

<h2>二、整体设计思路</h2>
<p><b>Retrieve → Classify</b>：证据展平 → BM25 检索 → DeepSeek 5 类分类 → JSONL 输出</p>
<table>
<tr><th>路线</th><th>目录</th><th>定位</th></tr>
<tr><td>Route A</td><td>baseline/</td><td>BM25 + DeepSeek，快速跑通</td></tr>
<tr><td>Route B</td><td>track1/</td><td>DeBERTa 微调冲分</td></tr>
</table>

<h2>三、已实现内容</h2>
<table>
<tr><th>模块</th><th>功能</th></tr>
<tr><td>run.py</td><td>CLI 入口</td></tr>
<tr><td>data_loader.py</td><td>JSONL 加载</td></tr>
<tr><td>evidence_builder.py</td><td>证据展平</td></tr>
<tr><td>retriever.py</td><td>BM25 检索</td></tr>
<tr><td>prompt.py / llm.py / infer.py</td><td>5 类分类推理</td></tr>
</table>

<h3>今日时间线</h3>
<table>
<tr><th>时间</th><th>里程碑</th><th>状态</th></tr>
<tr><td>16:00</td><td>搭建 baseline</td><td>完成</td></tr>
<tr><td>16:11</td><td>接入 DeepSeek</td><td>完成</td></tr>
<tr><td>17:43</td><td>testp1 586 条</td><td>完成</td></tr>
<tr><td>19:52</td><td>升级 5 类标签</td><td>完成</td></tr>
<tr><td>19:55</td><td>20 条评测 20.74%</td><td>完成</td></tr>
<tr><td>19:55+</td><td>traindev 全量推理</td><td>进行中</td></tr>
</table>

<h2>四、结果与产出</h2>
<table>
<tr><th>指标</th><th>数值（20条小样）</th></tr>
<tr><td>Score</td><td>20.74%</td></tr>
<tr><td>Macro-F1</td><td>31.49%</td></tr>
<tr><td>PEM</td><td>10.00%</td></tr>
<tr><td>句子准确率</td><td>69.23%</td></tr>
</table>

<h2>五、明日计划</h2>
<ul>
<li>P0：traindev 全量评分 + Codabench 提交</li>
<li>P1：few-shot Prompt 优化 + 检索增强</li>
<li>P2：DeBERTa 微调路线评估</li>
</ul>

<h2>七、总结</h2>
<p>从零到可运行 Track 1 baseline：代码、testp1 预测、离线评测均已打通。明日重点：全量评分与平台提交。</p>
</body>
</html>"""
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"[html] {HTML_OUT}")
    return HTML_OUT


if __name__ == "__main__":
    build_docx()
    build_html()
