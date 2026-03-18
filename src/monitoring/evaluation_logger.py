from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EvaluationPaths:
    prompts_and_responses: str
    per_sample_results: str
    failed_cases: str
    best_cases: str
    eval_summary_json: str
    eval_summary_txt: str


class EvaluationLogger:
    def __init__(self, paths: EvaluationPaths, run_id: str):
        self.paths = paths
        self.run_id = run_id
        for path in [
            paths.prompts_and_responses,
            paths.per_sample_results,
            paths.failed_cases,
            paths.best_cases,
            paths.eval_summary_json,
            paths.eval_summary_txt,
        ]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _append_jsonl(self, path: str, row: dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log_prompt_response(self, row: dict[str, Any]) -> None:
        self._append_jsonl(self.paths.prompts_and_responses, {"run_id": self.run_id, **row})

    def log_result(self, row: dict[str, Any]) -> None:
        self._append_jsonl(self.paths.per_sample_results, {"run_id": self.run_id, **row})
        if row.get("pass_fail") == "fail" or row.get("error"):
            self._append_jsonl(self.paths.failed_cases, {"run_id": self.run_id, **row})

    def finalize(self, summary: dict[str, Any], best_cases: list[dict[str, Any]]) -> None:
        with open(self.paths.eval_summary_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

        with open(self.paths.eval_summary_txt, "w", encoding="utf-8") as handle:
            handle.write("Evaluation Summary\n")
            handle.write("==================\n")
            for key, value in summary.items():
                handle.write(f"{key}: {value}\n")

        with open(self.paths.best_cases, "w", encoding="utf-8") as handle:
            for row in best_cases:
                handle.write(json.dumps({"run_id": self.run_id, **row}, ensure_ascii=False) + "\n")
