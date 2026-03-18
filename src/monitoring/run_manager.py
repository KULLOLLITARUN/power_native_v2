from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, TextIO


class TeeStream:
    def __init__(self, primary: TextIO, *log_handles: TextIO):
        self.primary = primary
        self.log_handles = log_handles

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.primary.flush()
        for handle in self.log_handles:
            handle.write(data)
            handle.flush()
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        for handle in self.log_handles:
            handle.flush()

    def isatty(self) -> bool:  # pragma: no cover
        return getattr(self.primary, "isatty", lambda: False)()


@dataclass
class RunPaths:
    run_id: str
    root: Path
    config_dir: Path
    logs_dir: Path
    data_dir: Path
    evaluation_dir: Path
    checkpoints_dir: Path
    reports_dir: Path
    terminal_log: Path
    warnings_log: Path
    trainer_events: Path
    epoch_metrics: Path
    step_metrics: Path
    hardware_metrics: Path
    train_manifest: Path
    val_manifest: Path
    dataset_summary: Path
    # ── Fine-tuned evaluation paths (Stage 5 — post-training) ────────────────
    prompts_and_responses: Path
    per_sample_results: Path
    failed_cases: Path
    best_cases: Path
    eval_summary_json: Path
    eval_summary_txt: Path
    # ── Base model evaluation paths (Stage 2.5 — pre-training) ───────────────
    base_prompts_and_responses: Path
    base_per_sample_results: Path
    base_failed_cases: Path
    base_best_cases: Path
    base_eval_summary_json: Path
    base_eval_summary_txt: Path
    # ── Comparison report ─────────────────────────────────────────────────────
    comparison_report: Path
    comparison_summary_json: Path
    # ── Epoch probe ───────────────────────────────────────────────────────────
    epoch_probe_dir: Path
    epoch_probe_summary: Path
    # ── Final run report + model info ─────────────────────────────────────────
    run_report: Path
    best_model_info: Path


class RunManager:
    def __init__(self, artifacts_root: str = "artifacts", run_name_prefix: str = "run") -> None:
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.run_id = f"{run_name_prefix}_{timestamp}"
        self.root = Path(artifacts_root) / self.run_id
        self.paths = RunPaths(
            run_id=self.run_id,
            root=self.root,
            config_dir=self.root / "config",
            logs_dir=self.root / "logs",
            data_dir=self.root / "data",
            evaluation_dir=self.root / "evaluation",
            checkpoints_dir=self.root / "checkpoints",
            reports_dir=self.root / "reports",
            terminal_log=self.root / "logs" / "terminal.log",
            warnings_log=self.root / "logs" / "warnings.log",
            trainer_events=self.root / "logs" / "trainer_events.jsonl",
            epoch_metrics=self.root / "logs" / "epoch_metrics.txt",
            step_metrics=self.root / "logs" / "step_metrics.csv",
            hardware_metrics=self.root / "logs" / "hardware_metrics.csv",
            train_manifest=self.root / "data" / "train_manifest.jsonl",
            val_manifest=self.root / "data" / "val_manifest.jsonl",
            dataset_summary=self.root / "data" / "dataset_summary.json",
            # Fine-tuned eval (finetuned/ subfolder)
            prompts_and_responses=self.root / "evaluation" / "finetuned" / "prompts_and_responses.jsonl",
            per_sample_results=self.root / "evaluation" / "finetuned" / "per_sample_results.jsonl",
            failed_cases=self.root / "evaluation" / "finetuned" / "failed_cases.jsonl",
            best_cases=self.root / "evaluation" / "finetuned" / "best_cases.jsonl",
            eval_summary_json=self.root / "evaluation" / "finetuned" / "eval_summary.json",
            eval_summary_txt=self.root / "evaluation" / "finetuned" / "eval_summary.txt",
            # Base eval (base/ subfolder)
            base_prompts_and_responses=self.root / "evaluation" / "base" / "prompts_and_responses.jsonl",
            base_per_sample_results=self.root / "evaluation" / "base" / "per_sample_results.jsonl",
            base_failed_cases=self.root / "evaluation" / "base" / "failed_cases.jsonl",
            base_best_cases=self.root / "evaluation" / "base" / "best_cases.jsonl",
            base_eval_summary_json=self.root / "evaluation" / "base" / "eval_summary.json",
            base_eval_summary_txt=self.root / "evaluation" / "base" / "eval_summary.txt",
            # Comparison
            comparison_report=self.root / "reports" / "comparison_report.txt",
            comparison_summary_json=self.root / "reports" / "comparison_summary.json",
            # Epoch probe
            epoch_probe_dir=self.root / "evaluation" / "epoch_probes",
            epoch_probe_summary=self.root / "evaluation" / "epoch_probe_summary.jsonl",
            # Run report + model info
            run_report=self.root / "reports" / "run_report.txt",
            best_model_info=self.root / "checkpoints" / "best_model_info.json",
        )
        self._mkdirs()

    def _mkdirs(self) -> None:
        for path in [
            self.paths.root,
            self.paths.config_dir,
            self.paths.logs_dir,
            self.paths.data_dir,
            self.paths.evaluation_dir,
            self.paths.evaluation_dir / "base",
            self.paths.evaluation_dir / "finetuned",
            self.paths.checkpoints_dir,
            self.paths.reports_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def snapshot_config(self, config: dict) -> None:
        out = self.paths.config_dir / "training_config_snapshot.json"
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)

    def snapshot_env(self) -> None:
        env_info = {
            "python_executable": sys.executable,
            "cwd": os.getcwd(),
            "pid": os.getpid(),
            "timestamp": datetime.now().isoformat(),
        }
        with open(self.paths.config_dir / "env_info.json", "w", encoding="utf-8") as handle:
            json.dump(env_info, handle, indent=2, ensure_ascii=False)

    @contextmanager
    def capture_terminal(self) -> Iterator[None]:
        with open(self.paths.terminal_log, "a", encoding="utf-8") as terminal_handle, open(
            self.paths.warnings_log, "a", encoding="utf-8"
        ) as warnings_handle:
            original_stdout = sys.stdout
            original_stderr = sys.stderr
            sys.stdout = TeeStream(original_stdout, terminal_handle)
            sys.stderr = TeeStream(original_stderr, terminal_handle, warnings_handle)
            try:
                yield
            finally:
                sys.stdout = original_stdout
                sys.stderr = original_stderr


__all__ = ["RunManager", "RunPaths"]
