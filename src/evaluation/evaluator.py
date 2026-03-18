from __future__ import annotations

"""
src/evaluation/evaluator.py
============================
Visual-specific evaluator supporting both base and fine-tuned model evaluation.

EVALUATION FLOW
───────────────
Step 1 — Inference (PROMPT 1)
  Model generates a visual description from the user message.

Step 2 — Automatic scoring (PRIMARY — used for comparison)
  field_coverage  : fraction of column/table names found in output (0-1)
  visual_type_hit : correct chart type named (bool)
  pass_fail       : coverage >= 0.5 AND type_hit

Step 3 — Self-judge (PROMPT 2 + PROMPT 3) — SECONDARY ONLY
  Same model reused as judge. Scores correctness/completeness/clarity 1-5.
  WARNING: Self-judge scores are NOT reliable for base vs fine-tuned comparison.
  The judge is the same model being evaluated. Treat these as informational only.
  Primary comparison must use only Step 2 automatic metrics.

MEMORY CLEANUP
──────────────
evaluate() explicitly deletes the model and tokenizer before returning.
This ensures VRAM is free for the next phase (training or another eval).
Always call gc.collect() + torch.cuda.empty_cache() after evaluate() returns.

MODEL PATH
──────────
model_path accepts:
  - A Hugging Face hub model ID (e.g. "Qwen/Qwen2.5-Coder-7B-Instruct")
  - A local path to a merged full-weight checkpoint
  - NOT a LoRA adapter-only folder (adapter_model.safetensors only)
For fine-tuned eval, train_pipeline.py merges adapters first and passes
the merged path. For base eval, the hub model ID is passed directly.
"""

import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.monitoring.evaluation_logger import EvaluationLogger, EvaluationPaths


# ==============================================================================
# PROMPT 1 — INFERENCE SYSTEM PROMPT
# ==============================================================================

INFERENCE_SYSTEM_PROMPT = (
    "You are an expert Power BI developer. "
    "Given a visual's feature data, describe what the visual shows "
    "and how it is configured."
)


# ==============================================================================
# PROMPT 2 — JUDGE SYSTEM PROMPT  (SECONDARY — self-judge, informational only)
# ==============================================================================

JUDGE_SYSTEM_PROMPT = """\
You are an expert evaluator for Power BI visual descriptions.

You will receive:
  1. Visual metadata  — chart type, columns used, source tables, page name
  2. Reference description  — the ground truth / expected answer
  3. Model-generated description  — the answer you must evaluate

Score the model description on THREE dimensions, each from 1 to 5:

CORRECTNESS (1-5)
  5 = All facts correct. Chart type, column names and table names all match.
  4 = Mostly correct with minor inaccuracies that do not mislead.
  3 = Partially correct — right chart type but misses some data fields.
  2 = Mostly wrong — incorrect chart type OR wrong column/table names.
  1 = Completely wrong, hallucinated fields, or empty.

COMPLETENESS (1-5)
  5 = Mentions chart type, ALL key columns, and source table(s).
  4 = Mentions chart type and most columns — minor omissions only.
  3 = Mentions chart type but misses most column names or the table.
  2 = Missing chart type OR most field names.
  1 = Bare minimum — just the chart type, or nearly empty.

CLARITY (1-5)
  5 = Clear, natural, concise 1-2 sentence description.
  4 = Clear but slightly verbose or awkward.
  3 = Understandable but poorly structured or too long.
  2 = Hard to follow.
  1 = Incoherent, garbled, or just a raw list of field names.

RULES:
  - Do NOT penalise different wording if the meaning is correct.
  - DO penalise hallucinated column names not in the metadata.
  - DO penalise wrong chart type.
  - If model output is empty or errored, score all dimensions 1.

Respond with ONLY valid JSON, no markdown, no text outside the JSON:
{
  "correctness":  <integer 1-5>,
  "completeness": <integer 1-5>,
  "clarity":      <integer 1-5>,
  "overall":      <float — average of the three to 1 decimal>,
  "reason":       "<one sentence explaining your score>"
}
"""


# ==============================================================================
# PROMPT 3 — JUDGE USER PROMPT
# ==============================================================================

JUDGE_USER_PROMPT = """\
## Visual Metadata
Chart type   : {visual_type}
Page name    : {page_name}
Columns used : {columns}
Tables       : {tables}

## Reference Description  (ground truth)
{expected}

## Model-Generated Description  (evaluate this)
{prediction}

Score the model-generated description following the rubric exactly.
"""


# ==============================================================================
# VISUAL TYPE → KEYWORDS
# ==============================================================================

VISUAL_TYPE_KEYWORDS: dict[str, list[str]] = {
    "card":                          ["card", "kpi", "metric", "single value"],
    "cardVisual":                    ["card", "kpi", "metric"],
    "multiRowCard":                  ["card", "multi row"],
    "slicer":                        ["slicer", "filter"],
    "advancedSlicerVisual":          ["slicer", "filter"],
    "tableEx":                       ["table", "grid"],
    "pivotTable":                    ["matrix", "pivot", "table"],
    "donutChart":                    ["donut", "ring", "doughnut"],
    "pieChart":                      ["pie"],
    "barChart":                      ["bar"],
    "clusteredBarChart":             ["bar", "clustered bar"],
    "columnChart":                   ["column", "bar"],
    "clusteredColumnChart":          ["column", "clustered column", "bar"],
    "lineChart":                     ["line", "trend"],
    "areaChart":                     ["area"],
    "stackedAreaChart":              ["area", "stacked area"],
    "lineClusteredColumnComboChart": ["combo", "line and column"],
    "lineStackedColumnComboChart":   ["combo", "line and column"],
    "scatterChart":                  ["scatter", "bubble"],
    "treemap":                       ["treemap", "tree map"],
    "waterfallChart":                ["waterfall"],
    "ribbonChart":                   ["ribbon"],
    "kpi":                           ["kpi", "key performance"],
    "gauge":                         ["gauge"],
    "funnel":                        ["funnel"],
    "map":                           ["map"],
    "filledMap":                     ["map", "filled map"],
    "azureMap":                      ["map"],
    "decompositionTreeVisual":       ["decomposition tree", "breakdown"],
    "keyDriversVisual":              ["key drivers", "key influencers"],
    "image":                         ["image", "logo", "picture"],
    "textbox":                       ["text", "label", "heading", "title"],
    "shape":                         ["shape"],
    "actionButton":                  ["button", "action"],
    "pageNavigator":                 ["navigator", "navigation"],
    "basicShape":                    ["shape"],
    "shapeMap":                      ["map", "shape map"],
    "PBISPC":                        ["spc", "control chart"],
}


# ==============================================================================
# METADATA HELPERS
# ==============================================================================

def _find_in_user(record: dict, pattern: str) -> str:
    for msg in record.get("messages", []):
        if msg.get("role") == "user":
            m = re.search(pattern, msg["content"], re.IGNORECASE)
            if m:
                return m.group(1).strip()
    return ""


def _get_columns(record: dict) -> list[str]:
    raw = _find_in_user(record, r"Columns?\s*(?:used)?\s*:\s*(.+?)(?:\n|$)")
    return [c.strip() for c in raw.split(",") if c.strip()] if raw else []


def _get_tables(record: dict) -> list[str]:
    raw = _find_in_user(record, r"Tables?\s*(?:referenced)?\s*:\s*(.+?)(?:\n|$)")
    return [t.strip() for t in raw.split(",") if t.strip()] if raw else []


def _get_visual_type(record: dict) -> str:
    return _find_in_user(record, r"Visual\s*type\s*:\s*(\S+)")


def _get_page(record: dict) -> str:
    return _find_in_user(record, r"Page\s*(?:name)?\s*:\s*(.+?)(?:\n|$)")


# ==============================================================================
# SCORING HELPERS
# ==============================================================================

def _field_coverage(prediction: str, cols: list[str], tables: list[str]) -> float:
    fields = [c.split(".")[-1].lower() for c in cols] + [t.lower() for t in tables]
    if not fields:
        return 1.0
    pred = prediction.lower()
    return round(sum(1 for f in fields if f in pred) / len(fields), 3)


def _type_hit(prediction: str, vtype: str) -> bool:
    if not vtype:
        return False
    keywords = VISUAL_TYPE_KEYWORDS.get(vtype, [vtype.lower()])
    pred = prediction.lower()
    return any(kw in pred for kw in keywords)


# ==============================================================================
# MODEL LOADING
# ==============================================================================

def _load_model_and_tokenizer(model_path: str):
    """
    Load model for evaluation.

    model_path accepts:
      - A Hugging Face hub model ID string (e.g. "Qwen/Qwen2.5-Coder-7B-Instruct")
        Used for base model evaluation — no merge step required.
      - A local path to a merged full-weight checkpoint directory.
        Used for fine-tuned evaluation — train_pipeline.py merges LoRA first.
      - NOT a LoRA adapter-only folder.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    return model, tokenizer


def _free_model(model, tokenizer) -> None:
    """
    Explicitly free model and tokenizer from GPU memory.
    Called at the end of evaluate() so VRAM is clean for the next phase.
    """
    try:
        del model
    except Exception:
        pass
    try:
        del tokenizer
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# GENERATION
# ==============================================================================

def _generate(
    model, tokenizer,
    messages: list[dict],
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, float | None, str | None]:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    try:
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency = round((time.perf_counter() - t0) * 1000, 2)
        gen = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen, skip_special_tokens=True).strip(), latency, None
    except Exception as exc:
        return "", None, str(exc)


# ==============================================================================
# JUDGE  (SECONDARY — informational only, not used for primary comparison)
# ==============================================================================

def _judge(
    model, tokenizer,
    vtype: str, page: str,
    cols: list[str], tables: list[str],
    expected: str, prediction: str,
) -> dict:
    user_msg = JUDGE_USER_PROMPT.format(
        visual_type = vtype             or "(unknown)",
        page_name   = page              or "(unknown)",
        columns     = ", ".join(cols)   if cols   else "(none)",
        tables      = ", ".join(tables) if tables else "(none)",
        expected    = expected          or "(none provided)",
        prediction  = prediction        or "(empty)",
    )
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    raw, _, err = _generate(model, tokenizer, messages,
                             max_new_tokens=150, temperature=0.0)
    if err:
        return {"error": err}
    try:
        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        if m:
            return json.loads(m.group())
    except (json.JSONDecodeError, ValueError):
        pass
    return {"raw": raw, "error": "could not parse judge JSON"}


# ==============================================================================
# MAIN EVALUATE FUNCTION
# ==============================================================================

def evaluate(
    model_path: str,
    test_path: str,
    output_path: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    run_id: str | None = None,
    evaluation_paths: EvaluationPaths | None = None,
) -> dict[str, Any]:
    """
    Evaluate a model on a fixed test set.

    model_path : HF hub ID or local merged checkpoint path.
                 For base eval  → pass config["model_name"] (hub ID).
                 For ft eval    → pass merged local path.

    The model is explicitly deleted from VRAM before this function returns,
    so the caller does not need to clean up.
    """

    # ── Load rows ─────────────────────────────────────────────────────────────
    rows: list[dict] = []
    with open(test_path, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row.setdefault("sample_id", f"sample_{idx:05d}")
            rows.append(row)
    print(f"  📋 Loaded {len(rows)} eval samples from {test_path}")

    # ── Pre-load GPU flush (safety net) ───────────────────────────────────────
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"  🧠 Loading eval model from {model_path} ...")
    model, tokenizer = _load_model_and_tokenizer(model_path)

    eval_logger = EvaluationLogger(evaluation_paths, run_id or "eval") \
                  if evaluation_paths else None

    predictions:     list[dict]  = []
    coverage_scores: list[float] = []
    type_hits:       list[bool]  = []
    judge_scores:    list[float] = []
    failed = 0

    for i, row in enumerate(rows, start=1):

        # ── Build input messages ──────────────────────────────────────────────
        all_msgs   = [dict(m) for m in row.get("messages", [])]
        input_msgs = []
        for m in all_msgs:
            if m["role"] == "assistant":
                continue
            if m["role"] == "system":
                input_msgs.append({"role": "system",
                                    "content": INFERENCE_SYSTEM_PROMPT})
            else:
                input_msgs.append(m)

        expected = next(
            (m["content"] for m in all_msgs if m["role"] == "assistant"), ""
        )

        # ── Extract metadata ──────────────────────────────────────────────────
        cols  = _get_columns(row)
        tbls  = _get_tables(row)
        vtype = _get_visual_type(row)
        page  = _get_page(row)

        # ── STEP 1: Inference ─────────────────────────────────────────────────
        prediction, latency_ms, error = _generate(
            model, tokenizer, input_msgs, max_new_tokens, temperature
        )
        if error:
            failed += 1

        # ── STEP 2: Automatic metrics (PRIMARY) ───────────────────────────────
        coverage = _field_coverage(prediction, cols, tbls) if not error else 0.0
        hit      = _type_hit(prediction, vtype)            if not error else False
        coverage_scores.append(coverage)
        type_hits.append(hit)

        overall   = round((coverage + (1.0 if hit else 0.0)) / 2, 3)
        pass_fail = "pass" if (coverage >= 0.5 and hit) else "fail"

        # ── STEP 3: Self-judge (SECONDARY — informational only) ───────────────
        judge_result: dict = {}
        if not error and expected:
            judge_result = _judge(
                model, tokenizer,
                vtype, page, cols, tbls, expected, prediction,
            )
            if "overall" in judge_result:
                judge_scores.append(float(judge_result["overall"]))

        # ── Assemble result ───────────────────────────────────────────────────
        result = {
            "sample_id":          row.get("sample_id"),
            "task_type":          "visuals",
            "pillar":             row.get("pillar"),
            "category":           row.get("category"),
            "visual_type":        vtype,
            "page_name":          page,
            "columns":            cols,
            "tables":             tbls,
            "system_prompt":      INFERENCE_SYSTEM_PROMPT,
            "context":            None,
            "user_prompt":        input_msgs[-1]["content"] if input_msgs else None,
            "full_messages":      input_msgs,
            "expected_output":    expected,
            "model_output_raw":   prediction,
            "model_output_clean": prediction,
            "generation_params":  {"temperature": temperature,
                                   "max_new_tokens": max_new_tokens},
            "latency_ms":         latency_ms,
            "status":             "error" if error else "ok",
            "error":              error,
            # PRIMARY metrics
            "field_coverage":     coverage,
            "visual_type_hit":    hit,
            "overall_score":      overall,
            "pass_fail":          pass_fail,
            # SECONDARY — self-judge (informational only)
            "judge_correctness":  judge_result.get("correctness"),
            "judge_completeness": judge_result.get("completeness"),
            "judge_clarity":      judge_result.get("clarity"),
            "judge_overall":      judge_result.get("overall"),
            "judge_reason":       judge_result.get("reason"),
            # Legacy keys
            "exact_match":        False,
            "normalized_match":   False,
        }

        if eval_logger:
            eval_logger.log_prompt_response({
                "sample_id":          result["sample_id"],
                "task_type":          result["task_type"],
                "pillar":             result["pillar"],
                "category":           result["category"],
                "system_prompt":      result["system_prompt"],
                "context":            result["context"],
                "user_prompt":        result["user_prompt"],
                "full_messages":      result["full_messages"],
                "expected_output":    expected,
                "model_output_raw":   prediction,
                "model_output_clean": prediction,
                "generation_params":  result["generation_params"],
                "latency_ms":         latency_ms,
                "status":             result["status"],
                "error":              error,
            })
            eval_logger.log_result(result)

        predictions.append(result)

        if i % 50 == 0 or i == len(rows):
            print(f"  Eval progress: {i}/{len(rows)}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    n            = len(predictions)
    avg_coverage = round(sum(coverage_scores) / n, 3)       if n else 0.0
    type_acc     = round(sum(type_hits) / n, 3)             if n else 0.0
    pass_rate    = round(
        sum(1 for r in predictions if r["pass_fail"] == "pass") / n, 3
    ) if n else 0.0
    avg_judge    = round(sum(judge_scores) / len(judge_scores), 2) \
                   if judge_scores else None

    metrics = {
        "num_examples":            n,
        "num_comparable_examples": n,
        "failed_examples":         failed,
        "max_new_tokens":          max_new_tokens,
        # PRIMARY comparison metrics
        "avg_field_coverage":      avg_coverage,
        "visual_type_accuracy":    type_acc,
        "pass_rate":               pass_rate,
        # SECONDARY — self-judge (informational only, not for cross-model comparison)
        "avg_judge_score":         avg_judge,
        # Legacy keys
        "exact_match":             pass_rate,
        "exact_match_strict":      pass_rate,
        "exact_match_normalized":  pass_rate,
    }

    print(f"\n  ── Evaluation Results {'─' * 45}")
    print(f"  Samples evaluated   : {n:,}")
    print(f"  Field coverage      : {avg_coverage:.1%}  [PRIMARY]")
    print(f"  Visual type accuracy: {type_acc:.1%}  [PRIMARY]")
    print(f"  Pass rate           : {pass_rate:.1%}  [PRIMARY]")
    if avg_judge is not None:
        print(f"  Judge score (self)  : {avg_judge:.1f}/5.0  [SECONDARY — informational only]")
    print(f"  Failed generations  : {failed}")
    print(f"  {'─' * 68}\n")

    result_data = {"metrics": metrics, "predictions": predictions}

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(result_data, fh, indent=2, ensure_ascii=False)
        print(f"  Full output → {output_path}")

    if eval_logger:
        best = sorted(
            [r for r in predictions if r.get("overall_score") is not None],
            key=lambda x: x.get("overall_score", 0),
            reverse=True,
        )[:10]
        eval_logger.finalize(metrics, best)

    # ── EXPLICIT CLEANUP — free VRAM before returning ─────────────────────────
    # Caller (train_pipeline.py) relies on this so training load does not OOM.
    print("  🧹 Freeing eval model from GPU ...")
    _free_model(model, tokenizer)
    print("  ✓ Eval model freed")

    return result_data
