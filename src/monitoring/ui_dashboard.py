from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr


def _safe_load_json(path: str | None) -> dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_status(
    summary_path: str | None,
    trainer_log_path: str | None,
    eval_summary_path: str | None = None,
) -> dict[str, Any]:
    summary = _safe_load_json(summary_path)
    trainer_log = _safe_load_json(trainer_log_path)
    eval_summary = _safe_load_json(eval_summary_path)
    return {
        "dataset_summary": summary,
        "last_trainer_log": trainer_log,
        "evaluation_summary": eval_summary,
    }


def launch(
    summary_path: str | None = None,
    trainer_log_path: str | None = None,
    eval_summary_path: str | None = None,
    share: bool = False,
):
    demo = gr.Interface(
        fn=lambda: build_status(summary_path, trainer_log_path, eval_summary_path),
        inputs=None,
        outputs="json",
        title="Training Monitor",
        description="Shows the latest dataset summary, trainer log, and evaluation summary produced by the pipeline.",
    )
    demo.launch(share=share)
