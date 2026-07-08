"""Build encoder classifier JSONL with E5-aligned Hybrid top-5 evidence."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.data_loader import Track1Record, load_jsonl
from src.evidence_builder import flatten_evidence
from src.prompt import format_evidence_block, select_evidence_for_record

from finetune.balance import balance_oversample_negatives, label_distribution
from finetune.dataset_builder import DatasetStats, _collect_stubs, _stub_from_sentence
from finetune.labels import pick_training_label

EvidenceMode = Literal["hybrid_top5"]
BalanceMode = Literal["none", "oversample_negatives"]
RetrievalProfileName = Literal["legacy", "2026"]


def build_input_text(claim_text: str, sentence: str, evidence_text: str) -> str:
    parts = ["Claim:", claim_text.strip(), "Sentence:", sentence.strip()]
    if evidence_text.strip():
        parts.extend(["Evidence:", evidence_text.strip()])
    return " \n ".join(parts)


def _stub_to_encoder_sample(
    record: Track1Record,
    stub: dict[str, Any],
    *,
    evidence_mode: EvidenceMode,
    retriever: Any | None,
    docs: list,
    top_k: int,
) -> dict[str, Any]:
    sent_idx = stub["meta"]["sent_idx"]
    sent_item = record.sentences[sent_idx]
    label = stub["meta"]["training_label"]

    if evidence_mode == "hybrid_top5":
        assert retriever is not None
        retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=top_k)
        evidence = select_evidence_for_record(docs, retrieved)
    else:
        raise ValueError(f"E9 requires hybrid_top5, got {evidence_mode!r}")

    evidence_text = format_evidence_block(evidence)
    claim_text = record.claim_text
    sentence = sent_item.sentence
    return {
        "id": stub["id"],
        "meta": {
            **stub["meta"],
            "evidence_mode": evidence_mode,
        },
        "claim_text": claim_text,
        "sentence": sentence,
        "evidence_text": evidence_text,
        "input_text": build_input_text(claim_text, sentence, evidence_text),
        "label": label,
    }


def _materialize_encoder_stubs(
    stubs: list[dict[str, Any]],
    record_by_id: dict[str, Track1Record],
    *,
    evidence_mode: EvidenceMode,
    top_k: int,
    candidate_k: int,
    retrieval_profile: RetrievalProfileName,
) -> list[dict[str, Any]]:
    from src.retrieval.hybrid import HybridRetriever

    by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stub in stubs:
        by_record[stub["meta"]["record_id"]].append(stub)

    unique_cache: dict[str, dict[str, Any]] = {}
    records_touched = 0

    for record_id, rec_stubs in by_record.items():
        record = record_by_id[record_id]
        docs = flatten_evidence(record.evidence_bundle)
        retriever = HybridRetriever(
            docs,
            candidate_k=candidate_k,
            profile=retrieval_profile,
        )
        records_touched += 1
        for stub in rec_stubs:
            if stub["id"] in unique_cache:
                continue
            unique_cache[stub["id"]] = _stub_to_encoder_sample(
                record,
                stub,
                evidence_mode=evidence_mode,
                retriever=retriever,
                docs=docs,
                top_k=top_k,
            )

    print(
        f"[encoder-dataset] materialize stubs={len(stubs)} "
        f"unique={len(unique_cache)} records={records_touched}"
    )
    return [unique_cache[stub["id"]] for stub in stubs]


def _apply_balance(
    samples: list[dict[str, Any]],
    *,
    balance_mode: BalanceMode,
    target_per_negative: int,
    max_supported_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    if balance_mode == "none":
        return samples
    if balance_mode == "oversample_negatives":
        return balance_oversample_negatives(
            samples,
            target_per_negative=target_per_negative,
            max_supported_ratio=max_supported_ratio,
            seed=seed,
        )
    raise ValueError(f"unknown balance_mode={balance_mode!r}")


def build_encoder_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: RetrievalProfileName = "legacy",
    balance_mode: BalanceMode = "none",
    balance_before_retrieval: bool = True,
    target_per_negative: int = 150,
    max_supported_ratio: float = 4.0,
    seed: int = 42,
    limit: int | None = None,
) -> DatasetStats:
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
        print(f"[encoder-dataset] limited to {limit} records")

    record_by_id = {r.id: r for r in records}
    stats = DatasetStats(records=len(records))
    evidence_mode: EvidenceMode = "hybrid_top5"

    use_balance_first = balance_before_retrieval and balance_mode != "none"

    if use_balance_first:
        stubs = _collect_stubs(records)
        print(f"[encoder-dataset] balance-first: stubs={len(stubs)} (no retrieval yet)")
        before = len(stubs)
        stubs = _apply_balance(
            stubs,
            balance_mode=balance_mode,
            target_per_negative=target_per_negative,
            max_supported_ratio=max_supported_ratio,
            seed=seed,
        )
        print(f"[encoder-dataset] balance {balance_mode}: {before} -> {len(stubs)}")
        all_samples = _materialize_encoder_stubs(
            stubs,
            record_by_id,
            evidence_mode=evidence_mode,
            top_k=top_k,
            candidate_k=candidate_k,
            retrieval_profile=retrieval_profile,
        )
    else:
        stubs = _collect_stubs(records)
        all_samples = _materialize_encoder_stubs(
            stubs,
            record_by_id,
            evidence_mode=evidence_mode,
            top_k=top_k,
            candidate_k=candidate_k,
            retrieval_profile=retrieval_profile,
        )
        if balance_mode != "none":
            before = len(all_samples)
            all_samples = _apply_balance(
                all_samples,
                balance_mode=balance_mode,
                target_per_negative=target_per_negative,
                max_supported_ratio=max_supported_ratio,
                seed=seed,
            )
            print(f"[encoder-dataset] balance after retrieval: {before} -> {len(all_samples)}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for sample in all_samples:
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stats.sentences += 1

    stats.label_counts = label_distribution(all_samples)
    print(f"[encoder-dataset] wrote {stats.sentences} samples -> {output_path}")
    print(
        f"[encoder-dataset] hybrid_top5 balance_first={use_balance_first} "
        f"{stats.summary()}"
    )
    return stats
