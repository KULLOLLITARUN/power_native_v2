from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from transformers import TrainerCallback


class TrainingArtifactCallback(TrainerCallback):
    def __init__(self, run_id: str, trainer_events_path: str, step_metrics_path: str, epoch_metrics_path: str):
        self.run_id = run_id
        self.trainer_events_path = Path(trainer_events_path)
        self.step_metrics_path = Path(step_metrics_path)
        self.epoch_metrics_path = Path(epoch_metrics_path)
        self._step_header_written = False
        self._last_epoch_written: float | None = None
        self._initialize_files()

    def _initialize_files(self) -> None:
        self.trainer_events_path.parent.mkdir(parents=True, exist_ok=True)
        self.step_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.epoch_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.step_metrics_path.exists():
            with open(self.step_metrics_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "timestamp",
                        "run_id",
                        "step",
                        "epoch",
                        "loss",
                        "eval_loss",
                        "learning_rate",
                        "grad_norm",
                    ],
                )
                writer.writeheader()
            self._step_header_written = True

    def _write_event(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "event_type": event_type,
            **payload,
        }
        with open(self.trainer_events_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _write_step_metrics(self, state, logs: dict[str, Any]) -> None:
        row = {
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "step": state.global_step,
            "epoch": logs.get("epoch", getattr(state, "epoch", None)),
            "loss": logs.get("loss"),
            "eval_loss": logs.get("eval_loss"),
            "learning_rate": logs.get("learning_rate"),
            "grad_norm": logs.get("grad_norm"),
        }
        with open(self.step_metrics_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writerow(row)

    def _append_epoch_summary(self, logs: dict[str, Any]) -> None:
        epoch = logs.get("epoch")
        if epoch is None:
            return
        should_write = "eval_loss" in logs
        if not should_write:
            try:
                should_write = float(epoch).is_integer() and "loss" in logs
            except Exception:
                should_write = False
        if not should_write or epoch == self._last_epoch_written:
            return

        self._last_epoch_written = epoch
        with open(self.epoch_metrics_path, "a", encoding="utf-8") as handle:
            handle.write(f"Epoch {epoch}\n")
            if "loss" in logs:
                handle.write(f"- train_loss: {logs['loss']}\n")
            if "eval_loss" in logs:
                handle.write(f"- eval_loss: {logs['eval_loss']}\n")
            if "learning_rate" in logs:
                handle.write(f"- learning_rate: {logs['learning_rate']}\n")
            handle.write(f"- logged_at: {datetime.now().isoformat()}\n\n")

    def on_train_begin(self, args, state, control, **kwargs):
        self._write_event("training_started", {"global_step": state.global_step, "epoch": state.epoch})

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = dict(logs or {})
        self._write_event("trainer_log", {"global_step": state.global_step, "epoch": state.epoch, "logs": logs})
        self._write_step_metrics(state, logs)
        self._append_epoch_summary(logs)

    def on_save(self, args, state, control, **kwargs):
        self._write_event("checkpoint_saved", {"global_step": state.global_step, "epoch": state.epoch})

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        self._write_event("evaluation_completed", {"global_step": state.global_step, "epoch": state.epoch, "metrics": metrics or {}})

    def on_train_end(self, args, state, control, **kwargs):
        self._write_event("training_completed", {"global_step": state.global_step, "epoch": state.epoch})


class EpochProbeCallback(TrainerCallback):
    """
    Runs a fixed set of probe prompts at the end of every epoch and logs
    pass_rate, avg_coverage, and type_accuracy to the console + MLflow.

    Parameters
    ----------
    model            : the live training model
    tokenizer        : the tokenizer
    probe_dir        : directory for per-epoch detail JSON files
    probe_summary_path: running JSONL summary (one line per epoch)
    prompts          : list of probe dicts — defaults to DEFAULT_PROBE_PROMPTS
                       (10 diverse visual types).  Pass a shorter list to use
                       only 5 probes, or supply your own custom prompts.
    max_new_tokens   : generation length per probe (default 128 — keep short)
    """

    def __init__(
        self,
        model,
        tokenizer,
        probe_dir: str,
        probe_summary_path: str,
        prompts: list | None = None,
        max_new_tokens: int = 128,
    ):
        self.model             = model
        self.tokenizer         = tokenizer
        self.probe_dir         = probe_dir
        self.probe_summary_path = probe_summary_path
        self.prompts           = prompts        # None → uses DEFAULT_PROBE_PROMPTS
        self.max_new_tokens    = max_new_tokens
        self._last_epoch_probed: int | None = None

    def on_epoch_end(self, args, state, control, **kwargs):
        # state.epoch is a float (e.g. 1.0, 2.0, 3.0) — convert to int epoch number
        epoch = int(round(state.epoch))

        # Guard against duplicate triggers (HF Trainer can call on_epoch_end twice)
        if epoch == self._last_epoch_probed:
            return
        self._last_epoch_probed = epoch

        # Import here to avoid circular imports at module load time
        from src.evaluation.epoch_probe import run_epoch_probe

        try:
            run_epoch_probe(
                model=self.model,
                tokenizer=self.tokenizer,
                epoch=epoch,
                global_step=state.global_step,
                probe_dir=self.probe_dir,
                probe_summary_path=self.probe_summary_path,
                prompts=self.prompts,
                max_new_tokens=self.max_new_tokens,
            )
        except Exception as exc:
            # Never let a probe failure crash training
            print(f"\n  ⚠️  Epoch probe failed (epoch {epoch}): {exc}")
            print("       Training will continue normally.\n")


def write_best_model_info(path: str, trainer) -> None:
    info = {
        "best_metric": getattr(trainer.state, "best_metric", None),
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
