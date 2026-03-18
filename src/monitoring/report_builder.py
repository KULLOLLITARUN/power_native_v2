from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _safe_load_json(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value, pct: bool = False, decimals: int = 3) -> str:
    """Format a metric value safely."""
    if value is None:
        return "n/a"
    if pct:
        try:
            return f"{float(value):.1%}"
        except (TypeError, ValueError):
            return str(value)
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _delta(base_val, ft_val, pct: bool = False) -> str:
    """Compute and format the delta between base and fine-tuned metric."""
    if base_val is None or ft_val is None:
        return "n/a"
    try:
        d = float(ft_val) - float(base_val)
        sign = "+" if d >= 0 else ""
        if pct:
            return f"{sign}{d:.1%}"
        return f"{sign}{d:.3f}"
    except (TypeError, ValueError):
        return "n/a"


def build_run_report(
    path: str,
    run_id: str,
    config: dict,
    dataset_summary_path: str | None,
    eval_summary_path: str | None,
    best_model_info_path: str | None,
    trainer_state: dict[str, Any] | None = None,
    base_eval_summary_path: str | None = None,
) -> None:
    """
    Build the plain-text run report.

    When base_eval_summary_path is provided, a side-by-side comparison
    section is appended showing base vs fine-tuned metrics and deltas.
    Primary comparison metrics: pass_rate, avg_field_coverage, visual_type_accuracy.
    Judge scores are shown as secondary/informational only.
    """
    dataset_summary  = _safe_load_json(dataset_summary_path)
    eval_summary     = _safe_load_json(eval_summary_path)
    base_summary     = _safe_load_json(base_eval_summary_path)
    best_model_info  = _safe_load_json(best_model_info_path)

    lines = [
        "=" * 68,
        "  POWER BI VISUALS FINE-TUNING — RUN REPORT",
        "=" * 68,
        f"Run ID           : {run_id}",
        f"Model            : {config.get('model_name')}",
        f"Method           : {'QLoRA' if config.get('load_in_4bit', True) else 'LoRA'}",
        f"LoRA rank        : {config.get('lora_r', 32)}",
        f"Max seq length   : {config.get('max_seq_length', 2048)}",
        f"Epochs           : {config.get('epochs')}",
        f"Learning rate    : {config.get('learning_rate')}",
        f"Batch size       : {config.get('batch_size')} × grad_accum {config.get('gradient_accumulation')}",
        "",
        "── Dataset ──────────────────────────────────────────────────────",
        f"Train samples    : {dataset_summary.get('num_train_samples')}",
        f"Val samples      : {dataset_summary.get('num_val_samples')}",
        f"Source files     : {dataset_summary.get('num_source_files')}",
        f"Duplicates removed: {dataset_summary.get('duplicates_removed')}",
    ]

    if trainer_state:
        lines += [
            "",
            "── Training ─────────────────────────────────────────────────────",
            f"Global step      : {trainer_state.get('global_step')}",
            f"Epoch            : {trainer_state.get('epoch')}",
        ]

    if best_model_info:
        lines += [
            f"Best metric      : {best_model_info.get('best_metric')}",
            f"Best checkpoint  : {best_model_info.get('best_model_checkpoint')}",
        ]

    # ── Fine-tuned evaluation section ─────────────────────────────────────────
    if eval_summary:
        lines += [
            "",
            "── Fine-Tuned Model Evaluation ──────────────────────────────────",
            f"Samples evaluated    : {eval_summary.get('num_examples')}",
            f"Pass rate            : {_fmt(eval_summary.get('pass_rate'), pct=True)}  [PRIMARY]",
            f"Field coverage (avg) : {_fmt(eval_summary.get('avg_field_coverage'), pct=True)}  [PRIMARY]",
            f"Visual type accuracy : {_fmt(eval_summary.get('visual_type_accuracy'), pct=True)}  [PRIMARY]",
            f"Judge score (avg)    : {_fmt(eval_summary.get('avg_judge_score'), decimals=2)}  [SECONDARY — self-judge]",
            f"Failed generations   : {eval_summary.get('failed_examples')}",
        ]
    else:
        lines += [
            "",
            "── Fine-Tuned Model Evaluation ──────────────────────────────────",
            "Not run. Set evaluation_enabled: true and provide visuals_test.jsonl.",
        ]

    # ── Base model evaluation section ─────────────────────────────────────────
    if base_summary:
        lines += [
            "",
            "── Base Model Evaluation ────────────────────────────────────────",
            f"Samples evaluated    : {base_summary.get('num_examples')}",
            f"Pass rate            : {_fmt(base_summary.get('pass_rate'), pct=True)}  [PRIMARY]",
            f"Field coverage (avg) : {_fmt(base_summary.get('avg_field_coverage'), pct=True)}  [PRIMARY]",
            f"Visual type accuracy : {_fmt(base_summary.get('visual_type_accuracy'), pct=True)}  [PRIMARY]",
            f"Judge score (avg)    : {_fmt(base_summary.get('avg_judge_score'), decimals=2)}  [SECONDARY — self-judge]",
            f"Failed generations   : {base_summary.get('failed_examples')}",
        ]
    elif base_eval_summary_path:
        lines += [
            "",
            "── Base Model Evaluation ────────────────────────────────────────",
            "Not run. Set base_evaluation_enabled: true to enable.",
        ]

    # ── Comparison section (only when both evaluations ran) ───────────────────
    if eval_summary and base_summary:
        b_pass   = base_summary.get("pass_rate")
        ft_pass  = eval_summary.get("pass_rate")
        b_cov    = base_summary.get("avg_field_coverage")
        ft_cov   = eval_summary.get("avg_field_coverage")
        b_type   = base_summary.get("visual_type_accuracy")
        ft_type  = eval_summary.get("visual_type_accuracy")
        b_judge  = base_summary.get("avg_judge_score")
        ft_judge = eval_summary.get("avg_judge_score")

        lines += [
            "",
            "── Comparison: Base vs Fine-Tuned ───────────────────────────────",
            "  Metric                   Base        Fine-tuned  Delta",
            "  " + "-" * 62,
            f"  Pass rate            :  {_fmt(b_pass, pct=True):<12}{_fmt(ft_pass, pct=True):<12}{_delta(b_pass, ft_pass, pct=True)}  [PRIMARY]",
            f"  Field coverage       :  {_fmt(b_cov, pct=True):<12}{_fmt(ft_cov, pct=True):<12}{_delta(b_cov, ft_cov, pct=True)}  [PRIMARY]",
            f"  Visual type accuracy :  {_fmt(b_type, pct=True):<12}{_fmt(ft_type, pct=True):<12}{_delta(b_type, ft_type, pct=True)}  [PRIMARY]",
            f"  Judge score (avg)    :  {_fmt(b_judge, decimals=2):<12}{_fmt(ft_judge, decimals=2):<12}{_delta(b_judge, ft_judge)}  [SECONDARY]",
            "",
            "  NOTE: Judge scores are self-judge (same model evaluates itself).",
            "  They are NOT reliable for cross-model comparison.",
            "  Use pass_rate, field_coverage, and visual_type_accuracy for",
            "  primary conclusions about improvement.",
        ]

    lines.append("=" * 68)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_comparison_summary(
    path: str,
    run_id: str,
    base_eval_summary_path: str | None,
    finetuned_eval_summary_path: str | None,
) -> dict[str, Any]:
    """
    Write a machine-readable JSON comparison summary.
    Returns the comparison dict so train_pipeline can log it to MLflow.
    """
    base_summary = _safe_load_json(base_eval_summary_path)
    ft_summary   = _safe_load_json(finetuned_eval_summary_path)

    def _safe_delta(b, f):
        try:
            return round(float(f) - float(b), 4)
        except (TypeError, ValueError):
            return None

    comparison = {
        "run_id": run_id,
        "base": {
            "pass_rate":             base_summary.get("pass_rate"),
            "avg_field_coverage":    base_summary.get("avg_field_coverage"),
            "visual_type_accuracy":  base_summary.get("visual_type_accuracy"),
            "avg_judge_score":       base_summary.get("avg_judge_score"),
            "failed_examples":       base_summary.get("failed_examples"),
            "num_examples":          base_summary.get("num_examples"),
        },
        "finetuned": {
            "pass_rate":             ft_summary.get("pass_rate"),
            "avg_field_coverage":    ft_summary.get("avg_field_coverage"),
            "visual_type_accuracy":  ft_summary.get("visual_type_accuracy"),
            "avg_judge_score":       ft_summary.get("avg_judge_score"),
            "failed_examples":       ft_summary.get("failed_examples"),
            "num_examples":          ft_summary.get("num_examples"),
        },
        "delta": {
            "pass_rate":             _safe_delta(base_summary.get("pass_rate"),
                                                  ft_summary.get("pass_rate")),
            "avg_field_coverage":    _safe_delta(base_summary.get("avg_field_coverage"),
                                                  ft_summary.get("avg_field_coverage")),
            "visual_type_accuracy":  _safe_delta(base_summary.get("visual_type_accuracy"),
                                                  ft_summary.get("visual_type_accuracy")),
        },
        "primary_metrics": ["pass_rate", "avg_field_coverage", "visual_type_accuracy"],
        "secondary_metrics_note": (
            "avg_judge_score is self-judge and is NOT reliable for "
            "cross-model comparison. Use primary metrics only."
        ),
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2, ensure_ascii=False)

    return comparison


def write_comparison_report(
    path: str,
    run_id: str,
    base_eval_summary_path: str | None,
    finetuned_eval_summary_path: str | None,
) -> None:
    """
    Write a dedicated human-readable comparison_report.txt.

    This is a standalone file focused entirely on the base vs fine-tuned
    comparison — no training config, no dataset stats, just the numbers
    side-by-side. Complements run_report.txt (which has full context) and
    comparison_summary.json (which is machine-readable).

    Primary metrics: pass_rate, avg_field_coverage, visual_type_accuracy.
    Judge scores shown as secondary / informational only.
    """
    base_summary = _safe_load_json(base_eval_summary_path)
    ft_summary   = _safe_load_json(finetuned_eval_summary_path)

    b_pass  = base_summary.get("pass_rate")
    ft_pass = ft_summary.get("pass_rate")
    b_cov   = base_summary.get("avg_field_coverage")
    ft_cov  = ft_summary.get("avg_field_coverage")
    b_type  = base_summary.get("visual_type_accuracy")
    ft_type = ft_summary.get("visual_type_accuracy")
    b_judge = base_summary.get("avg_judge_score")
    ft_judge = ft_summary.get("avg_judge_score")
    b_n     = base_summary.get("num_examples", "n/a")
    ft_n    = ft_summary.get("num_examples", "n/a")
    b_fail  = base_summary.get("failed_examples", "n/a")
    ft_fail = ft_summary.get("failed_examples", "n/a")

    lines = [
        "=" * 68,
        "  BASE vs FINE-TUNED — COMPARISON REPORT",
        "=" * 68,
        f"Run ID          : {run_id}",
        f"Eval samples    : base={b_n}  fine-tuned={ft_n}",
        f"Failed gens     : base={b_fail}  fine-tuned={ft_fail}",
        "",
        "  PRIMARY METRICS (reliable for comparison)",
        "  " + "-" * 62,
        f"  {'Metric':<24} {'Base':>10}  {'Fine-tuned':>12}  {'Delta':>10}",
        "  " + "-" * 62,
        f"  {'Pass rate':<24} {_fmt(b_pass, pct=True):>10}  {_fmt(ft_pass, pct=True):>12}  {_delta(b_pass, ft_pass, pct=True):>10}",
        f"  {'Field coverage (avg)':<24} {_fmt(b_cov, pct=True):>10}  {_fmt(ft_cov, pct=True):>12}  {_delta(b_cov, ft_cov, pct=True):>10}",
        f"  {'Visual type accuracy':<24} {_fmt(b_type, pct=True):>10}  {_fmt(ft_type, pct=True):>12}  {_delta(b_type, ft_type, pct=True):>10}",
        "",
        "  SECONDARY METRICS (informational — NOT reliable for comparison)",
        "  " + "-" * 62,
        f"  {'Judge score (self-judge)':<24} {_fmt(b_judge, decimals=2):>10}  {_fmt(ft_judge, decimals=2):>12}  {_delta(b_judge, ft_judge):>10}",
        "",
        "  NOTES",
        "  " + "-" * 62,
        "  - Pass rate    : coverage >= 50% AND correct visual type",
        "  - Field coverage: fraction of column/table names in output",
        "  - Visual type  : correct chart type keyword detected",
        "  - Judge score  : self-judge (model scores itself) — biased,",
        "                   do NOT use as primary evidence of improvement",
        "=" * 68,
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
