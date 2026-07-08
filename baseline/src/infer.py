"""Inference pipeline for Track 1 baseline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Union

from tqdm import tqdm

from .agents.agentic import AgenticStats, AgenticVerifier
from .grace import GraceStats, GraceVerifier
from .agents.cascade import CascadeStats, CascadeVerifier
from .agents.conditional import ConditionalStats, ConditionalVerifier
from .data_loader import Track1Record, load_jsonl
from .evidence_builder import EvidenceDoc, flatten_evidence
from .vision.ocr_cache import OcrCache, load_ocr_cache
from .llm import LLMClassifier
from .pipeline.retrieve_rerank import retrieve_with_rerank
from .prompt import (
    build_record_prompt,
    build_sentence_prompt,
    select_evidence_for_record,
)
from .rerank.cross_encoder import CrossEncoderReranker
from .retrieval.bm25 import BM25Retriever
from .retrieval.hybrid import HybridRetriever
from .routing.confidence import RoutingStats, route_by_rerank

Mode = Literal["record", "sentence"]
RetrievalBackend = Literal["bm25", "hybrid"]
ClassifierBackend = Literal["flat", "cascade", "hybrid", "agentic", "grace"]
AgenticModeConfig = Literal["full", "conservative"]
GraceModeConfig = Literal["full", "conservative"]
RetrievalProfileName = Literal["legacy", "2026"]

Retriever = Union[BM25Retriever, HybridRetriever]


@dataclass
class PredictionRecord:
    id: str
    labels: list[str]


@dataclass
class InferConfig:
    mode: Mode = "record"
    retrieval: RetrievalBackend = "bm25"
    top_k: int = 5
    candidate_k: int = 30
    use_rerank: bool = False
    use_routing: bool = False
    route_high: float = 2.5
    route_low: float = -999.0
    route_margin: float = 0.5
    route_negative: bool = False
    classifier: ClassifierBackend = "flat"
    use_reflection: bool = False
    verify_rerank_conf_threshold: float = 0.85
    use_ocr: bool = False
    ocr_cache_path: str = "outputs/ocr_cache.jsonl"
    ocr_min_caption_len: int = 0
    retrieval_profile: RetrievalProfileName = "legacy"
    agentic_mode: AgenticModeConfig = "full"
    grace_require_witness: bool = True
    grace_skip_router: bool = False
    grace_mode: GraceModeConfig = "full"


def _build_retriever(
    docs: list[EvidenceDoc],
    backend: RetrievalBackend,
    candidate_k: int,
    profile: str = "legacy",
) -> Retriever:
    if backend == "hybrid":
        return HybridRetriever(docs, candidate_k=candidate_k, profile=profile)
    return BM25Retriever(docs)


def _merge_evidence(all_docs: list[EvidenceDoc], retrieved: list[EvidenceDoc]) -> list[EvidenceDoc]:
    return select_evidence_for_record(all_docs, retrieved)


def _classify_sentence(
    record: Track1Record,
    sent: str,
    evidence: list[EvidenceDoc],
    classifier: LLMClassifier,
) -> str:
    prompt = build_sentence_prompt(record.claim_text, sent, evidence)
    return classifier.classify_sentence(prompt)


def predict_record(
    record: Track1Record,
    classifier: LLMClassifier,
    config: InferConfig,
    reranker: Optional[CrossEncoderReranker] = None,
    routing_stats: Optional[RoutingStats] = None,
    cascade: Optional[CascadeVerifier] = None,
    cascade_stats: Optional[CascadeStats] = None,
    conditional: Optional[ConditionalVerifier] = None,
    conditional_stats: Optional[ConditionalStats] = None,
    agentic: Optional[AgenticVerifier] = None,
    agentic_stats: Optional[AgenticStats] = None,
    grace: Optional[GraceVerifier] = None,
    grace_stats: Optional[GraceStats] = None,
    ocr_cache: Optional[OcrCache] = None,
) -> PredictionRecord:
    docs = flatten_evidence(
        record.evidence_bundle,
        ocr_cache=ocr_cache if ocr_cache is not None else None,
        ocr_min_caption_len=config.ocr_min_caption_len if config.use_ocr else 0,
    )
    retriever = _build_retriever(
        docs, config.retrieval, config.candidate_k, profile=config.retrieval_profile
    )
    sentences = [s.sentence for s in record.sentences]

    use_rerank = config.use_rerank and reranker is not None
    use_cascade = config.classifier == "cascade" and cascade is not None
    use_conditional = config.classifier == "hybrid" and conditional is not None
    use_agentic = config.classifier == "agentic" and agentic is not None
    use_grace = config.classifier == "grace" and grace is not None
    effective_mode = (
        "sentence"
        if config.retrieval == "hybrid"
        or use_rerank
        or config.use_routing
        or use_cascade
        or use_conditional
        or use_agentic
        or use_grace
        else config.mode
    )

    if effective_mode == "record":
        retrieved, rerank_results = retrieve_with_rerank(
            retriever,
            record.claim_text,
            candidate_k=config.candidate_k,
            top_k=config.top_k,
            reranker=reranker if use_rerank else None,
        )
        evidence = _merge_evidence(docs, retrieved)
        prompt = build_record_prompt(record.claim_text, sentences, evidence)
        labels = classifier.classify_record(prompt, num_sentences=len(sentences))
        if routing_stats:
            routing_stats.llm_calls += 1
        print(f"[infer] id={record.id} mode=record labels={labels}")
        return PredictionRecord(id=record.id, labels=labels)

    labels: list[str] = []
    for sent_idx, sent_item in enumerate(record.sentences):
        retrieved, rerank_results = retrieve_with_rerank(
            retriever,
            sent_item.sentence,
            candidate_k=config.candidate_k,
            top_k=config.top_k,
            reranker=reranker if use_rerank else None,
        )
        evidence = _merge_evidence(docs, retrieved)

        label: str | None = None
        if config.use_routing and rerank_results:
            decision = route_by_rerank(
                rerank_results,
                high_threshold=config.route_high,
                low_threshold=config.route_low,
                margin_threshold=config.route_margin,
                route_negative=config.route_negative,
            )
            if not decision.use_llm and decision.label:
                label = decision.label
                if routing_stats:
                    if label == "Supported":
                        routing_stats.routed_supported += 1
                    else:
                        routing_stats.routed_negative += 1
                print(
                    f"[infer] id={record.id} ROUTE {label} "
                    f"({decision.reason}) sent={sent_item.sentence[:35]!r}..."
                )

        if label is None:
            if use_grace and grace is not None:
                label = grace.classify(
                    record.claim_text,
                    sent_item.sentence,
                    evidence,
                    record_id=record.id,
                    sent_idx=sent_idx,
                )
                print(
                    f"[infer] id={record.id} GRACE -> {label} "
                    f"sent={sent_item.sentence[:35]!r}..."
                )
            elif use_agentic and agentic is not None:
                label = agentic.classify(
                    record.claim_text,
                    sent_item.sentence,
                    evidence,
                    record_id=record.id,
                    sent_idx=sent_idx,
                )
                print(
                    f"[infer] id={record.id} AGENTIC -> {label} "
                    f"sent={sent_item.sentence[:35]!r}..."
                )
            elif use_conditional and conditional is not None:
                label = conditional.classify(
                    record.claim_text,
                    sent_item.sentence,
                    evidence,
                    rerank_results=rerank_results,
                    record_id=record.id,
                    sent_idx=sent_idx,
                )
                print(
                    f"[infer] id={record.id} CONDITIONAL -> {label} "
                    f"sent={sent_item.sentence[:35]!r}..."
                )
            elif use_cascade and cascade is not None:
                label = cascade.classify(
                    record.claim_text, sent_item.sentence, evidence
                )
                print(
                    f"[infer] id={record.id} CASCADE -> {label} "
                    f"sent={sent_item.sentence[:35]!r}..."
                )
            else:
                label = _classify_sentence(
                    record, sent_item.sentence, evidence, classifier
                )
                if routing_stats:
                    routing_stats.llm_calls += 1
                print(
                    f"[infer] id={record.id} LLM -> {label} "
                    f"sent={sent_item.sentence[:35]!r}..."
                )
        labels.append(label)

    return PredictionRecord(id=record.id, labels=labels)


def load_existing_predictions(path: Path) -> dict[str, list[str]]:
    existing: dict[str, list[str]] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_id = obj.get("id")
            labels = obj.get("labels")
            if isinstance(rec_id, str) and isinstance(labels, list):
                existing[rec_id] = labels
    print(f"[infer] loaded {len(existing)} existing predictions from {path}")
    return existing


def write_predictions(path: Path, predictions: list[PredictionRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps({"id": pred.id, "labels": pred.labels}, ensure_ascii=False) + "\n")


def run_inference(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model: str = "deepseek-v4-pro",
    base_url: Optional[str] = None,
    config: Optional[InferConfig] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    api_key: Optional[str] = None,
    resume: bool = False,
    cross_encoder_model: Optional[str] = None,
    decision_log_path: Optional[str] = None,
) -> list[PredictionRecord]:
    cfg = config or InferConfig()
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
        print(f"[infer] limited to {limit} records")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_predictions(output_path) if resume else {}

    log_path = decision_log_path
    if log_path is None and cfg.classifier in ("hybrid", "agentic", "grace"):
        log_path = str(output_path.with_name(output_path.stem + "_decisions.jsonl"))
    if log_path and not resume:
        Path(log_path).write_text("", encoding="utf-8")
        print(f"[infer] decision log -> {log_path}")

    reranker: Optional[CrossEncoderReranker] = None
    if cfg.use_rerank:
        from .retrieval.profiles import get_profile

        prof = get_profile(cfg.retrieval_profile)
        reranker = CrossEncoderReranker(
            model_name=cross_encoder_model or prof.rerank_model
        )

    classifier = LLMClassifier(
        model=model, api_key=api_key, base_url=base_url, dry_run=dry_run
    )
    cascade_stats = CascadeStats()
    cascade: Optional[CascadeVerifier] = None
    if cfg.classifier == "cascade":
        cascade = CascadeVerifier(
            classifier,
            use_reflection=cfg.use_reflection,
            stats=cascade_stats,
        )

    conditional_stats = ConditionalStats()
    conditional: Optional[ConditionalVerifier] = None
    if cfg.classifier == "hybrid":
        conditional = ConditionalVerifier(
            classifier,
            rerank_conf_threshold=cfg.verify_rerank_conf_threshold,
            use_reflection=cfg.use_reflection,
            stats=conditional_stats,
            decision_log_path=log_path,
        )

    agentic_stats = AgenticStats()
    agentic: Optional[AgenticVerifier] = None
    if cfg.classifier == "agentic":
        agentic = AgenticVerifier(
            classifier,
            mode=cfg.agentic_mode,
            stats=agentic_stats,
            decision_log_path=log_path,
        )

    grace_stats = GraceStats()
    grace: Optional[GraceVerifier] = None
    if cfg.classifier == "grace":
        grace = GraceVerifier(
            classifier,
            require_witness=cfg.grace_require_witness,
            skip_router=cfg.grace_skip_router,
            mode=cfg.grace_mode,
            stats=grace_stats,
            decision_log_path=log_path,
        )

    routing_stats = RoutingStats()
    ocr_cache: Optional[OcrCache] = None
    if cfg.use_ocr:
        ocr_cache = load_ocr_cache(cfg.ocr_cache_path)

    predictions: list[PredictionRecord] = []
    skipped = 0

    print(
        f"[infer] retrieval={cfg.retrieval} rerank={cfg.use_rerank} "
        f"classifier={cfg.classifier} reflection={cfg.use_reflection} "
        f"verify_conf_threshold={cfg.verify_rerank_conf_threshold} "
        f"ocr={cfg.use_ocr} profile={cfg.retrieval_profile} "
        f"agentic_mode={cfg.agentic_mode} grace_witness={cfg.grace_require_witness} "
        f"grace_mode={cfg.grace_mode} grace_skip_router={cfg.grace_skip_router} "
        f"routing={cfg.use_routing} "
        f"candidate_k={cfg.candidate_k} top_k={cfg.top_k}"
    )

    for record in tqdm(records, desc="infer", unit="record"):
        if resume and record.id in existing:
            pred = PredictionRecord(id=record.id, labels=existing[record.id])
            skipped += 1
        else:
            pred = predict_record(
                record,
                classifier,
                cfg,
                reranker=reranker,
                routing_stats=routing_stats,
                cascade=cascade,
                cascade_stats=cascade_stats,
                conditional=conditional,
                conditional_stats=conditional_stats,
                agentic=agentic,
                agentic_stats=agentic_stats,
                grace=grace,
                grace_stats=grace_stats,
                ocr_cache=ocr_cache if cfg.use_ocr else None,
            )
        predictions.append(pred)
        write_predictions(output_path, predictions)

    new_count = len(predictions) - skipped
    print(f"[infer] wrote {len(predictions)} predictions to {output_path} (new={new_count})")
    if cfg.use_routing:
        print(f"[infer] {routing_stats.summary()}")
    if cfg.classifier == "cascade":
        print(f"[infer] {cascade_stats.summary()}")
    if cfg.classifier == "hybrid":
        print(f"[infer] {conditional_stats.summary()}")
    if cfg.classifier == "agentic":
        print(f"[infer] {agentic_stats.summary()}")
    if cfg.classifier == "grace":
        print(f"[infer] {grace_stats.summary()}")
    return predictions
