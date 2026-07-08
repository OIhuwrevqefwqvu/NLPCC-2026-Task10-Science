"""Build E11 guideline-probe SFT JSONL (4 probes × sentence, hybrid top-5)."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.data_loader import Track1Record, load_jsonl
from src.evidence_builder import EvidenceDoc, flatten_evidence
from src.grace.probes import PROBE_IDS, ProbeId
from src.prompt import select_evidence_for_record

from .probe_balance import balance_probe_samples, probe_distribution
from .probe_prompts import build_probe_sft_messages, probe_ids_for_training, probe_verdict_from_gold

EvidenceMode = Literal["hybrid_top5"]
BalanceMode = Literal["none", "oversample_violated"]
RetrievalProfileName = Literal["legacy", "2026"]


@dataclass
class ProbeDatasetStats:
    records: int = 0
    sentences: int = 0
    probe_samples: int = 0

    def summary(self) -> str:
        return (
            f"records={self.records} sentences={self.sentences} "
            f"probe_samples={self.probe_samples}"
        )


def _sentence_stubs(record: Track1Record) -> list[dict[str, Any]]:
    stubs: list[dict[str, Any]] = []
    for sent_idx, sent_item in enumerate(record.sentences):
        stubs.append(
            {
                "id": f"{record.id}:{sent_idx}",
                "meta": {
                    "record_id": record.id,
                    "sent_idx": sent_idx,
                    "gold_types": list(sent_item.gold_types),
                },
            }
        )
    return stubs


def _expand_stub_to_probe_stubs(stub: dict[str, Any]) -> list[dict[str, Any]]:
    gold = stub["meta"]["gold_types"]
    out: list[dict[str, Any]] = []
    for probe_id in probe_ids_for_training():
        verdict = probe_verdict_from_gold(gold, probe_id)
        out.append(
            {
                "id": f"{stub['id']}:{probe_id}",
                "parent_id": stub["id"],
                "meta": {
                    **stub["meta"],
                    "probe_id": probe_id,
                    "verdict": verdict,
                },
            }
        )
    return out


def _materialize_probe_sample(
    record: Track1Record,
    stub: dict[str, Any],
    *,
    evidence_mode: EvidenceMode,
    retriever: Any | None,
    docs: list[EvidenceDoc],
    top_k: int,
) -> dict[str, Any]:
    sent_idx = stub["meta"]["sent_idx"]
    probe_id: ProbeId = stub["meta"]["probe_id"]
    verdict = stub["meta"]["verdict"]
    sent_item = record.sentences[sent_idx]

    if evidence_mode == "hybrid_top5":
        assert retriever is not None
        retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=top_k)
        evidence = select_evidence_for_record(docs, retrieved)
    else:
        raise ValueError(f"E11 requires hybrid_top5, got {evidence_mode!r}")

    messages = build_probe_sft_messages(
        probe_id,
        record.claim_text,
        sent_item.sentence,
        evidence,
        verdict,
    )
    return {
        "id": stub["id"],
        "messages": messages,
        "meta": {
            **stub["meta"],
            "evidence_mode": evidence_mode,
        },
    }


def _materialize_probe_stubs(
    stubs: list[dict[str, Any]],
    record_by_id: dict[str, Track1Record],
    *,
    evidence_mode: EvidenceMode,
    top_k: int,
    candidate_k: int,
    retrieval_profile: RetrievalProfileName,
) -> list[dict[str, Any]]:
    by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stub in stubs:
        by_record[stub["meta"]["record_id"]].append(stub)

    cache: dict[str, dict[str, Any]] = {}
    for record_id, rec_stubs in by_record.items():
        record = record_by_id[record_id]
        docs = flatten_evidence(record.evidence_bundle)
        from src.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(
            docs,
            candidate_k=candidate_k,
            profile=retrieval_profile,
        )
        for stub in rec_stubs:
            if stub["id"] in cache:
                continue
            cache[stub["id"]] = _materialize_probe_sample(
                record,
                stub,
                evidence_mode=evidence_mode,
                retriever=retriever,
                docs=docs,
                top_k=top_k,
            )
    return [cache[s["id"]] for s in stubs]


def build_probe_sft_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    evidence_mode: EvidenceMode = "hybrid_top5",
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: RetrievalProfileName = "legacy",
    balance_mode: BalanceMode = "oversample_violated",
    balance_before_retrieval: bool = True,
    target_violated_per_probe: int = 120,
    max_not_violated_ratio: float = 2.0,
    seed: int = 42,
    limit: int | None = None,
) -> ProbeDatasetStats:
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
        print(f"[probe-dataset] limited to {limit} records")

    record_by_id = {r.id: r for r in records}
    stats = ProbeDatasetStats(records=len(records))

    sentence_stubs: list[dict[str, Any]] = []
    for record in records:
        sentence_stubs.extend(_sentence_stubs(record))
    stats.sentences = len(sentence_stubs)

    probe_stubs: list[dict[str, Any]] = []
    for stub in sentence_stubs:
        probe_stubs.extend(_expand_stub_to_probe_stubs(stub))

    print(
        f"[probe-dataset] sentences={stats.sentences} "
        f"probe_stubs={len(probe_stubs)} (×{len(PROBE_IDS)} probes)"
    )

    if balance_mode != "none" and balance_before_retrieval:
        before = len(probe_stubs)
        if balance_mode == "oversample_violated":
            probe_stubs = balance_probe_samples(
                probe_stubs,
                target_violated_per_probe=target_violated_per_probe,
                max_not_violated_ratio=max_not_violated_ratio,
                seed=seed,
            )
            print(f"[probe-dataset] balance before retrieval: {before} -> {len(probe_stubs)}")
        else:
            raise ValueError(f"unknown balance_mode={balance_mode!r}")

    samples = _materialize_probe_stubs(
        probe_stubs,
        record_by_id,
        evidence_mode=evidence_mode,
        top_k=top_k,
        candidate_k=candidate_k,
        retrieval_profile=retrieval_profile,
    )

    if balance_mode != "none" and not balance_before_retrieval:
        before = len(samples)
        samples = balance_probe_samples(
            samples,
            target_violated_per_probe=target_violated_per_probe,
            max_not_violated_ratio=max_not_violated_ratio,
            seed=seed,
        )
        print(f"[probe-dataset] balance after retrieval: {before} -> {len(samples)}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for sample in samples:
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

    stats.probe_samples = len(samples)
    print(f"[probe-dataset] wrote {stats.probe_samples} -> {output_path}")
    print(f"[probe-dataset] dist={probe_distribution(samples)}")
    print(
        f"[probe-dataset] mode={evidence_mode} balance={balance_mode} "
        f"{stats.summary()}"
    )
    return stats
