"""Build instruction-tuning JSONL from Track 1 records."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.data_loader import Track1Record, load_jsonl
from src.evidence_builder import EvidenceDoc, flatten_evidence
from src.prompt import select_evidence_for_record

from .balance import balance_oversample_negatives, label_distribution
from .labels import pick_training_label
from .prompts import build_sft_messages

EvidenceMode = Literal["full_bundle", "text_plus_captions", "hybrid_top5"]
RetrievalProfileName = Literal["legacy", "2026"]
BalanceMode = Literal["none", "oversample_negatives"]


@dataclass
class DatasetStats:
    records: int = 0
    sentences: int = 0
    label_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.label_counts is None:
            self.label_counts = {}

    def summary(self) -> str:
        top = sorted(self.label_counts.items(), key=lambda x: -x[1])[:5]
        return (
            f"records={self.records} sentences={self.sentences} "
            f"labels={dict(top)}"
        )


def _stub_from_sentence(
    record: Track1Record,
    sent_idx: int,
) -> dict[str, Any]:
    sent_item = record.sentences[sent_idx]
    label = pick_training_label(sent_item.gold_types)
    return {
        "id": f"{record.id}:{sent_idx}",
        "meta": {
            "record_id": record.id,
            "sent_idx": sent_idx,
            "gold_types": sent_item.gold_types,
            "training_label": label,
        },
    }


def _collect_stubs(records: list[Track1Record]) -> list[dict[str, Any]]:
    stubs: list[dict[str, Any]] = []
    for record in records:
        for sent_idx in range(len(record.sentences)):
            stubs.append(_stub_from_sentence(record, sent_idx))
    return stubs


def _select_evidence(
    docs: list[EvidenceDoc],
    mode: EvidenceMode,
) -> list[EvidenceDoc]:
    if mode == "full_bundle":
        return docs
    return select_evidence_for_record(docs, retrieved_docs=[])


def _stub_to_sample(
    record: Track1Record,
    stub: dict[str, Any],
    *,
    evidence_mode: EvidenceMode,
    retriever: Any | None,
    docs: list[EvidenceDoc],
    top_k: int,
    short_reason: bool,
) -> dict[str, Any]:
    sent_idx = stub["meta"]["sent_idx"]
    sent_item = record.sentences[sent_idx]
    label = stub["meta"]["training_label"]

    if evidence_mode == "hybrid_top5":
        assert retriever is not None
        retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=top_k)
        evidence = select_evidence_for_record(docs, retrieved)
    else:
        evidence = _select_evidence(docs, evidence_mode)

    messages = build_sft_messages(
        record.claim_text,
        sent_item.sentence,
        evidence,
        label,
        short_reason=short_reason,
    )
    return {
        "id": stub["id"],
        "messages": messages,
        "meta": {
            **stub["meta"],
            "evidence_mode": evidence_mode,
        },
    }


def _materialize_stubs(
    stubs: list[dict[str, Any]],
    record_by_id: dict[str, Track1Record],
    *,
    evidence_mode: EvidenceMode,
    top_k: int,
    candidate_k: int,
    retrieval_profile: RetrievalProfileName,
    short_reason: bool,
) -> list[dict[str, Any]]:
    """Run retrieval + prompt only for the given sentence stubs."""
    by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stub in stubs:
        by_record[stub["meta"]["record_id"]].append(stub)

    unique_cache: dict[str, dict[str, Any]] = {}
    records_touched = 0

    for record_id, rec_stubs in by_record.items():
        record = record_by_id[record_id]
        docs = flatten_evidence(record.evidence_bundle)
        retriever = None
        if evidence_mode == "hybrid_top5":
            from src.retrieval.hybrid import HybridRetriever

            retriever = HybridRetriever(
                docs,
                candidate_k=candidate_k,
                profile=retrieval_profile,
            )
        records_touched += 1
        for stub in rec_stubs:
            if stub["id"] in unique_cache:
                continue
            unique_cache[stub["id"]] = _stub_to_sample(
                record,
                stub,
                evidence_mode=evidence_mode,
                retriever=retriever,
                docs=docs,
                top_k=top_k,
                short_reason=short_reason,
            )

    print(
        f"[lora-dataset] materialize stubs={len(stubs)} "
        f"unique={len(unique_cache)} records={records_touched}"
    )
    return [unique_cache[stub["id"]] for stub in stubs]


def record_to_samples(
    record: Track1Record,
    *,
    evidence_mode: EvidenceMode = "full_bundle",
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: RetrievalProfileName = "legacy",
    short_reason: bool = False,
) -> list[dict[str, Any]]:
    stubs = [_stub_from_sentence(record, i) for i in range(len(record.sentences))]
    return _materialize_stubs(
        stubs,
        {record.id: record},
        evidence_mode=evidence_mode,
        top_k=top_k,
        candidate_k=candidate_k,
        retrieval_profile=retrieval_profile,
        short_reason=short_reason,
    )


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


def build_sft_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    evidence_mode: EvidenceMode = "full_bundle",
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: RetrievalProfileName = "legacy",
    short_reason: bool = False,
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
        print(f"[lora-dataset] limited to {limit} records")

    record_by_id = {r.id: r for r in records}
    stats = DatasetStats(records=len(records))

    use_balance_first = balance_before_retrieval and balance_mode != "none"

    if use_balance_first:
        stubs = _collect_stubs(records)
        print(f"[lora-dataset] balance-first: stubs={len(stubs)} (no retrieval yet)")
        before = len(stubs)
        stubs = _apply_balance(
            stubs,
            balance_mode=balance_mode,
            target_per_negative=target_per_negative,
            max_supported_ratio=max_supported_ratio,
            seed=seed,
        )
        print(f"[lora-dataset] balance {balance_mode}: {before} -> {len(stubs)}")
        all_samples = _materialize_stubs(
            stubs,
            record_by_id,
            evidence_mode=evidence_mode,
            top_k=top_k,
            candidate_k=candidate_k,
            retrieval_profile=retrieval_profile,
            short_reason=short_reason,
        )
    else:
        all_samples = []
        for record in records:
            all_samples.extend(
                record_to_samples(
                    record,
                    evidence_mode=evidence_mode,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    retrieval_profile=retrieval_profile,
                    short_reason=short_reason,
                )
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
            print(f"[lora-dataset] balance after retrieval: {before} -> {len(all_samples)}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for sample in all_samples:
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stats.sentences += 1

    stats.label_counts = label_distribution(all_samples)
    print(f"[lora-dataset] wrote {stats.sentences} samples -> {output_path}")
    print(
        f"[lora-dataset] mode={evidence_mode} balance_first={use_balance_first} "
        f"short_reason={short_reason} {stats.summary()}"
    )
    return stats
