"""Command line: ``python -m pd_pipeline --data data/Oncology.csv``.

Loads the transcriptions, adds random gold labels, runs the (mock) LLM pipeline,
prints failure counts and evaluation metrics, and writes predictions plus a run
manifest to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from functools import partial
from importlib import metadata
from pathlib import Path

from pd_pipeline.data import add_random_labels, load_transcriptions
from pd_pipeline.evaluation import evaluate, format_report
from pd_pipeline.llm_mock import MOCK_MODEL_ID, MockConfig, call_local_llm
from pd_pipeline.pipeline import PDClassificationPipeline, format_failure_summary, run_pipeline
from pd_pipeline.prompts import PROMPT_VERSION


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="pd_pipeline", description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=Path("data/Oncology.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--seed", type=int, default=42, help="seed for gold labels, mock LLM and bootstrap")
    p.add_argument("--pd-prevalence", type=float, default=0.5, help="P(gold label = PD)")
    p.add_argument("--missing-gold", type=float, default=0.1, help="share of notes with no gold label")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for CIs (0 = off)")
    p.add_argument("--no-verify-evidence", action="store_true", help="skip the quote-in-note check")
    p.add_argument("-v", "--verbose", action="store_true", help="log every individual failure")
    return p.parse_args(argv)


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("pandas", "numpy", "scikit-learn", "pydantic"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR,
        format="%(levelname)s %(name)s: %(message)s",
    )

    notes = load_transcriptions(args.data)
    notes = add_random_labels(notes, seed=args.seed, pd_prevalence=args.pd_prevalence,
                              missing_fraction=args.missing_gold)

    mock_config = MockConfig(seed=args.seed)
    pipeline = PDClassificationPipeline(
        llm_fn=partial(call_local_llm, config=mock_config),
        verify_evidence=not args.no_verify_evidence,
    )
    merged, failures = run_pipeline(notes, pipeline)
    report = evaluate(merged, n_bootstrap=args.bootstrap, seed=args.seed)

    print(f"Notes: {len(notes)}  |  model: {MOCK_MODEL_ID}  |  prompt version: {PROMPT_VERSION}\n")
    print(format_failure_summary(failures, len(notes)))
    print(f"  flagged for human review: {int(merged['needs_review'].sum())}\n")
    print(format_report(report))
    print("\nNote: gold labels are random, so metrics near chance (F1 ~ prevalence, ROC-AUC ~ 0.5) are expected.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_cols = ["note_id", "gold_label", "parse_ok", "error_type", "error_detail", "classification",
                 "pred_label", "confidence_score", "p_pd", "n_evidence", "injection_flag",
                 "needs_review", "finish_reason", "raw_output"]
    merged[pred_cols].to_csv(args.out_dir / "predictions.csv", index=False)
    manifest = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "data": str(args.data), "n_notes": len(notes),
        "seed": args.seed, "pd_prevalence": args.pd_prevalence, "missing_gold": args.missing_gold,
        "model": MOCK_MODEL_ID, "mock_config": mock_config.__dict__, "prompt_version": PROMPT_VERSION,
        "verify_evidence": not args.no_verify_evidence,
        "failure_counts": dict(failures),
        "metrics": {name: {"n": m.n, "precision": m.precision, "recall": m.recall, "f1": m.f1,
                           "roc_auc": m.roc_auc, "pr_auc": m.pr_auc, "ci": m.ci}
                    for name, m in report.scopes.items()},
        "versions": _versions(),
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"\nWrote {args.out_dir / 'predictions.csv'} and {args.out_dir / 'run_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
