from __future__ import annotations

"""
src/evaluation/epoch_probe.py
==============================
Lightweight per-epoch probe for the Power BI visuals fine-tuning pipeline.

After every epoch the EpochProbeCallback calls run_epoch_probe(), which:
  1. Puts the model into inference mode (Unsloth FastLanguageModel.for_inference)
  2. Runs N fixed probe prompts through the model
  3. Scores each output with two automatic metrics:
       - field_coverage : fraction of column/table names found in output
       - visual_type_hit: correct chart type keyword present (True/False)
  4. Computes a simple pass rate (coverage >= 0.5 AND type hit)
  5. Logs everything to:
       - artifacts/<run>/evaluation/epoch_probes.jsonl  (one line per epoch)
       - artifacts/<run>/evaluation/epoch_probe_outputs/ (per-epoch detail JSON)
       - MLflow  (probe_epoch_N_pass_rate, probe_epoch_N_avg_coverage, ...)
  6. Puts the model back into training mode

PROBE PROMPTS
─────────────
DEFAULT_PROBE_PROMPTS contains 10 diverse Power BI visual examples covering:
  bar, column, line, pie/donut, card, slicer, table, matrix, scatter, KPI.
Each has a known visual_type, columns, tables, and a reference description
so field_coverage and visual_type_hit can be computed automatically.

You can override the prompts via config["epoch_probe_prompts"] — a list of
dicts with keys: system, user, visual_type, columns, tables, reference.
"""

import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import torch


# ==============================================================================
# DEFAULT PROBE PROMPTS — 10 diverse Power BI visual types
# ==============================================================================

INFERENCE_SYSTEM = (
    "You are an expert Power BI developer. "
    "Given a visual's feature data, describe what the visual shows "
    "and how it is configured."
)

DEFAULT_PROBE_PROMPTS: list[dict[str, Any]] = [
    # 1 — Clustered bar chart
    {
        "id": "probe_bar_01",
        "visual_type": "clusteredBarChart",
        "user": (
            "Visual type: clusteredBarChart\n"
            "Page name: Sales Overview\n"
            "Columns used: Sales Amount, Product Category\n"
            "Tables: FactSales, DimProduct"
        ),
        "columns": ["Sales Amount", "Product Category"],
        "tables": ["FactSales", "DimProduct"],
        "reference": (
            "This clustered bar chart on the Sales Overview page displays "
            "Sales Amount broken down by Product Category, sourcing data "
            "from the FactSales and DimProduct tables."
        ),
    },
    # 2 — Clustered column chart
    {
        "id": "probe_column_02",
        "visual_type": "clusteredColumnChart",
        "user": (
            "Visual type: clusteredColumnChart\n"
            "Page name: Monthly Trends\n"
            "Columns used: Revenue, Month\n"
            "Tables: FactRevenue, DimDate"
        ),
        "columns": ["Revenue", "Month"],
        "tables": ["FactRevenue", "DimDate"],
        "reference": (
            "A clustered column chart on Monthly Trends showing Revenue "
            "by Month, drawing from FactRevenue and DimDate."
        ),
    },
    # 3 — Line chart
    {
        "id": "probe_line_03",
        "visual_type": "lineChart",
        "user": (
            "Visual type: lineChart\n"
            "Page name: Performance\n"
            "Columns used: Units Sold, Date\n"
            "Tables: FactSales, DimDate"
        ),
        "columns": ["Units Sold", "Date"],
        "tables": ["FactSales", "DimDate"],
        "reference": (
            "This line chart on the Performance page tracks Units Sold over "
            "Date using data from FactSales and DimDate."
        ),
    },
    # 4 — Pie chart
    {
        "id": "probe_pie_04",
        "visual_type": "pieChart",
        "user": (
            "Visual type: pieChart\n"
            "Page name: Market Share\n"
            "Columns used: Market Share %, Region\n"
            "Tables: FactMarket, DimRegion"
        ),
        "columns": ["Market Share %", "Region"],
        "tables": ["FactMarket", "DimRegion"],
        "reference": (
            "A pie chart on Market Share showing Market Share % split by "
            "Region, sourced from FactMarket and DimRegion."
        ),
    },
    # 5 — Donut chart
    {
        "id": "probe_donut_05",
        "visual_type": "donutChart",
        "user": (
            "Visual type: donutChart\n"
            "Page name: Budget Summary\n"
            "Columns used: Budget Allocated, Department\n"
            "Tables: FactBudget, DimDepartment"
        ),
        "columns": ["Budget Allocated", "Department"],
        "tables": ["FactBudget", "DimDepartment"],
        "reference": (
            "This donut chart on Budget Summary visualises Budget Allocated "
            "by Department using FactBudget and DimDepartment."
        ),
    },
    # 6 — Card visual
    {
        "id": "probe_card_06",
        "visual_type": "card",
        "user": (
            "Visual type: card\n"
            "Page name: Executive Dashboard\n"
            "Columns used: Total Revenue\n"
            "Tables: FactRevenue"
        ),
        "columns": ["Total Revenue"],
        "tables": ["FactRevenue"],
        "reference": (
            "A card visual on the Executive Dashboard displaying the "
            "Total Revenue KPI from FactRevenue."
        ),
    },
    # 7 — Slicer
    {
        "id": "probe_slicer_07",
        "visual_type": "slicer",
        "user": (
            "Visual type: slicer\n"
            "Page name: Filters\n"
            "Columns used: Country\n"
            "Tables: DimGeography"
        ),
        "columns": ["Country"],
        "tables": ["DimGeography"],
        "reference": (
            "A slicer on the Filters page allowing users to filter by "
            "Country from the DimGeography table."
        ),
    },
    # 8 — Table
    {
        "id": "probe_table_08",
        "visual_type": "tableEx",
        "user": (
            "Visual type: tableEx\n"
            "Page name: Detail View\n"
            "Columns used: Customer Name, Order Date, Order Amount\n"
            "Tables: DimCustomer, FactOrders"
        ),
        "columns": ["Customer Name", "Order Date", "Order Amount"],
        "tables": ["DimCustomer", "FactOrders"],
        "reference": (
            "A table on the Detail View page listing Customer Name, "
            "Order Date, and Order Amount from DimCustomer and FactOrders."
        ),
    },
    # 9 — Matrix
    {
        "id": "probe_matrix_09",
        "visual_type": "pivotTable",
        "user": (
            "Visual type: pivotTable\n"
            "Page name: Cross Analysis\n"
            "Columns used: Sales Amount, Region, Product Category\n"
            "Tables: FactSales, DimRegion, DimProduct"
        ),
        "columns": ["Sales Amount", "Region", "Product Category"],
        "tables": ["FactSales", "DimRegion", "DimProduct"],
        "reference": (
            "A matrix on Cross Analysis showing Sales Amount across "
            "Region and Product Category from FactSales, DimRegion, "
            "and DimProduct."
        ),
    },
    # 10 — Scatter chart
    {
        "id": "probe_scatter_10",
        "visual_type": "scatterChart",
        "user": (
            "Visual type: scatterChart\n"
            "Page name: Correlation\n"
            "Columns used: Profit Margin, Revenue, Product\n"
            "Tables: FactFinance, DimProduct"
        ),
        "columns": ["Profit Margin", "Revenue", "Product"],
        "tables": ["FactFinance", "DimProduct"],
        "reference": (
            "A scatter chart on the Correlation page plotting Profit Margin "
            "against Revenue per Product using FactFinance and DimProduct."
        ),
    },
]


# ==============================================================================
# VISUAL TYPE → KEYWORDS  (same mapping as evaluator.py)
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
    "scatterChart":                  ["scatter", "bubble"],
    "treemap":                       ["treemap", "tree map"],
    "waterfallChart":                ["waterfall"],
    "kpi":                           ["kpi", "key performance"],
    "gauge":                         ["gauge"],
    "funnel":                        ["funnel"],
    "map":                           ["map"],
    "filledMap":                     ["map", "filled map"],
}


# ==============================================================================
# SCORING
# ==============================================================================

def _field_coverage(prediction: str, cols: list[str], tables: list[str]) -> float:
    fields = [c.split(".")[-1].lower() for c in cols] + [t.lower() for t in tables]
    if not fields:
        return 1.0
    pred = prediction.lower()
    return round(sum(1 for f in fields if f in pred) / len(fields), 3)


def _type_hit(prediction: str, vtype: str) -> bool:
    keywords = VISUAL_TYPE_KEYWORDS.get(vtype, [vtype.lower()])
    pred = prediction.lower()
    return any(kw in pred for kw in keywords)


# ==============================================================================
# GENERATION
# ==============================================================================

def _generate(model, tokenizer, messages: list[dict], max_new_tokens: int = 128) -> tuple[str, float]:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = round((time.perf_counter() - t0) * 1000, 1)
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, latency


# ==============================================================================
# MAIN PROBE FUNCTION
# ==============================================================================

def run_epoch_probe(
    model,
    tokenizer,
    epoch: int,
    global_step: int,
    probe_dir: str,
    probe_summary_path: str,
    prompts: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """
    Run probe prompts at the end of an epoch.

    Parameters
    ----------
    model            : the live training model (LoRA-wrapped)
    tokenizer        : the tokenizer
    epoch            : current epoch number (1-based)
    global_step      : trainer global_step at this point
    probe_dir        : directory to write per-epoch detail JSON files
    probe_summary_path: JSONL file — one line appended per epoch
    prompts          : list of probe dicts (defaults to DEFAULT_PROBE_PROMPTS)
    max_new_tokens   : generation budget per prompt (keep short — 128 is fine)

    Returns
    -------
    dict with summary metrics for this epoch probe
    """
    prompts = prompts or DEFAULT_PROBE_PROMPTS
    Path(probe_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n  {'─' * 60}")
    print(f"  🔍 EPOCH {epoch} PROBE — {len(prompts)} prompts")
    print(f"  {'─' * 60}")

    # Switch to inference mode (Unsloth fast path)
    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
        _used_unsloth_inference = True
    except Exception:
        model.eval()
        _used_unsloth_inference = False

    results = []
    coverages = []
    hits = []

    for i, probe in enumerate(prompts, start=1):
        messages = [
            {"role": "system", "content": INFERENCE_SYSTEM},
            {"role": "user",   "content": probe["user"]},
        ]
        prediction, latency_ms = _generate(model, tokenizer, messages, max_new_tokens)

        coverage = _field_coverage(prediction, probe["columns"], probe["tables"])
        hit      = _type_hit(prediction, probe["visual_type"])
        passed   = coverage >= 0.5 and hit
        coverages.append(coverage)
        hits.append(hit)

        results.append({
            "probe_id":      probe["id"],
            "visual_type":   probe["visual_type"],
            "user_prompt":   probe["user"],
            "reference":     probe["reference"],
            "prediction":    prediction,
            "field_coverage": coverage,
            "type_hit":      hit,
            "pass_fail":     "pass" if passed else "fail",
            "latency_ms":    latency_ms,
        })

        status = "✅ pass" if passed else "❌ fail"
        print(f"  [{i:2d}/{len(prompts)}] {probe['id']:<22} "
              f"cov={coverage:.2f}  type={'✓' if hit else '✗'}  {status}")
        print(f"         → {prediction[:120]}{'...' if len(prediction) > 120 else ''}")

    # Switch back to training mode
    if _used_unsloth_inference:
        try:
            FastLanguageModel.for_training(model)
        except Exception:
            model.train()
    else:
        model.train()

    # Aggregate
    n          = len(results)
    pass_rate  = round(sum(1 for r in results if r["pass_fail"] == "pass") / n, 3)
    avg_cov    = round(sum(coverages) / n, 3)
    type_acc   = round(sum(hits) / n, 3)

    summary = {
        "epoch":        epoch,
        "global_step":  global_step,
        "timestamp":    datetime.now().isoformat(),
        "num_probes":   n,
        "pass_rate":    pass_rate,
        "avg_coverage": avg_cov,
        "type_accuracy": type_acc,
        "results":      results,
    }

    # Write per-epoch detail file
    detail_path = Path(probe_dir) / f"epoch_{epoch:02d}_probe.json"
    with open(detail_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # Append one line to the running JSONL summary (without full results to keep it small)
    compact = {k: v for k, v in summary.items() if k != "results"}
    with open(probe_summary_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(compact, ensure_ascii=False) + "\n")

    # Log to MLflow
    try:
        mlflow.log_metric(f"probe_epoch_{epoch}_pass_rate",   pass_rate,  step=global_step)
        mlflow.log_metric(f"probe_epoch_{epoch}_avg_coverage", avg_cov,   step=global_step)
        mlflow.log_metric(f"probe_epoch_{epoch}_type_accuracy", type_acc, step=global_step)
        mlflow.log_metric("probe_pass_rate",   pass_rate,  step=global_step)
        mlflow.log_metric("probe_avg_coverage", avg_cov,   step=global_step)
        mlflow.log_metric("probe_type_accuracy", type_acc, step=global_step)
    except Exception:
        pass  # MLflow not active during probe — non-fatal

    print(f"\n  Epoch {epoch} probe summary:")
    print(f"    Pass rate    : {pass_rate:.1%}  ({sum(1 for r in results if r['pass_fail'] == 'pass')}/{n})")
    print(f"    Avg coverage : {avg_cov:.1%}")
    print(f"    Type accuracy: {type_acc:.1%}")
    print(f"    Detail saved : {detail_path}")
    print(f"  {'─' * 60}\n")

    return summary
