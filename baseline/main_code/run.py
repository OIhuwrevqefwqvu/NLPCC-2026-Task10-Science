#!/usr/bin/env python3
"""NLPCC 2026 Task 10 Track 1: Hybrid Retrieval + Rerank + LLM."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BASELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASELINE_DIR.parent
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from src.utils.torch_compat import patch_torch_load_for_local_models  # noqa: E402

patch_torch_load_for_local_models()

from src.infer import InferConfig, run_inference  # noqa: E402
from src.llm import DEFAULT_BASE_URL, DEFAULT_MODEL  # noqa: E402


def _load_dotenv() -> None:
    env_path = BASELINE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    print(f"[run] loaded {env_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1 baseline (P1 retrieval + P2 rerank)")
    p.add_argument("--input", required=True)
    p.add_argument(
        "--output",
        default=str(BASELINE_DIR / "outputs" / "predictions.jsonl"),
    )
    p.add_argument("--gold", default=None)
    p.add_argument("--eval", action="store_true")
    p.add_argument(
        "--retrieval",
        choices=("bm25", "hybrid"),
        default="hybrid",
        help="P1: bm25 or hybrid (BM25+BGE+SPECTER)",
    )
    p.add_argument("--candidate-k", type=int, default=30, help="Pool before rerank")
    p.add_argument("--top-k", type=int, default=5, help="Evidence after rerank")
    p.add_argument(
        "--rerank",
        action="store_true",
        help="P2: Cross-Encoder rerank over candidate pool",
    )
    p.add_argument(
        "--routing",
        action="store_true",
        help="P2: skip LLM when rerank score is confident (needs --rerank)",
    )
    p.add_argument("--route-high", type=float, default=2.5)
    p.add_argument("--route-low", type=float, default=-999.0)
    p.add_argument("--route-margin", type=float, default=0.5)
    p.add_argument(
        "--route-negative",
        action="store_true",
        help="Also skip LLM for very low rerank scores (aggressive, may hurt F1)",
    )
    p.add_argument(
        "--cross-encoder",
        default=os.environ.get("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )
    p.add_argument(
        "--retrieval-profile",
        choices=("legacy", "2026"),
        default=os.environ.get("RETRIEVAL_PROFILE", "legacy"),
        help="Encoder stack: legacy=E5 (BGE-small+SPECTER) | 2026=BGE-M3+SPECTER2",
    )
    p.add_argument(
        "--agentic-mode",
        choices=("full", "conservative"),
        default="full",
        help="agentic: full=decompose+verify | conservative=neg-only verify (E7′)",
    )
    p.add_argument(
        "--classifier",
        choices=("flat", "cascade", "hybrid", "agentic", "grace"),
        default="flat",
        help="flat=E5 | cascade=Stage1-first | hybrid=conditional verify | "
        "agentic=Branch A | grace=E10 GRACE",
    )
    p.add_argument(
        "--grace-no-witness",
        action="store_true",
        help="E10 ablation: disable witness gate (E10−W)",
    )
    p.add_argument(
        "--grace-mode",
        choices=("full", "conservative"),
        default="full",
        help="E10: full=router+probes on Supported | conservative=flat Supported -> direct",
    )
    p.add_argument(
        "--grace-skip-router",
        action="store_true",
        help="E10 ablation: skip router, use flat label to pick probe only",
    )
    p.add_argument(
        "--verify-conf-threshold",
        type=float,
        default=0.85,
        help="P3.5: rerank sigmoid below this triggers verify for flat=Supported "
        "(suspected negatives always verify)",
    )
    p.add_argument(
        "--ocr",
        action="store_true",
        help="P4: append cached OCR text to image/table captions in evidence",
    )
    p.add_argument(
        "--ocr-cache",
        default=str(BASELINE_DIR / "outputs" / "ocr_cache.jsonl"),
        help="P4: OCR cache from scripts/build_ocr_cache.py",
    )
    p.add_argument(
        "--ocr-min-caption-len",
        type=int,
        default=0,
        help="P4: only merge OCR when caption shorter than this (0=all)",
    )
    p.add_argument(
        "--reflection",
        action="store_true",
        help="P3: reflection pass after cascade (extra LLM call per sentence)",
    )
    p.add_argument(
        "--mode",
        choices=("record", "sentence"),
        default="sentence",
    )
    p.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    p.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--api-key", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--match", choices=("auto", "id", "line"), default="line")
    return p.parse_args()


def run_eval(gold: str, pred: str, match: str) -> int:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "offline_eval" / "evaluate.py"),
        "--track", "1",
        "--gold", gold,
        "--pred", pred,
        "--match", match,
    ]
    print(f"[run] evaluating: {' '.join(cmd)}")
    return subprocess.call(cmd)


def main() -> None:
    _load_dotenv()
    args = parse_args()

    if args.routing and not args.rerank:
        print("[run] warning: --routing requires --rerank; enabling rerank")
        args.rerank = True

    config = InferConfig(
        mode=args.mode,
        retrieval=args.retrieval,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        use_rerank=args.rerank,
        use_routing=args.routing,
        route_high=args.route_high,
        route_low=args.route_low,
        route_margin=args.route_margin,
        route_negative=args.route_negative,
        classifier=args.classifier,
        use_reflection=args.reflection,
        verify_rerank_conf_threshold=args.verify_conf_threshold,
        use_ocr=args.ocr,
        ocr_cache_path=args.ocr_cache,
        ocr_min_caption_len=args.ocr_min_caption_len,
        retrieval_profile=args.retrieval_profile,
        agentic_mode=args.agentic_mode,
        grace_require_witness=not args.grace_no_witness,
        grace_skip_router=args.grace_skip_router,
        grace_mode=args.grace_mode,
    )

    print(
        f"[run] retrieval={config.retrieval} profile={config.retrieval_profile} "
        f"rerank={config.use_rerank} "
        f"classifier={config.classifier} agentic_mode={config.agentic_mode} "
        f"grace_witness={config.grace_require_witness} grace_mode={config.grace_mode} "
        f"grace_skip_router={config.grace_skip_router} "
        f"reflection={config.use_reflection} "
        f"verify_conf_threshold={config.verify_rerank_conf_threshold} "
        f"ocr={config.use_ocr} output={args.output}"
    )

    run_inference(
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        base_url=args.base_url,
        config=config,
        limit=args.limit,
        dry_run=args.dry_run,
        api_key=args.api_key,
        resume=args.resume,
        cross_encoder_model=args.cross_encoder,
    )

    if args.eval and args.gold:
        gold_path = args.gold
        if args.limit is not None:
            gold_subset = BASELINE_DIR / "outputs" / f"_gold_subset_{args.limit}.jsonl"
            with open(gold_path, encoding="utf-8") as fin, open(
                gold_subset, "w", encoding="utf-8"
            ) as fout:
                for i, line in enumerate(fin):
                    if i >= args.limit:
                        break
                    fout.write(line)
            gold_path = str(gold_subset)
        raise SystemExit(run_eval(gold_path, args.output, args.match))


if __name__ == "__main__":
    main()
