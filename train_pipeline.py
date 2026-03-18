from __future__ import annotations

# ── Fix 1: unsloth MUST be imported before transformers/peft ──────────────────
import unsloth  # noqa: F401

import gc
import json
import logging
import os
import random
import time
import warnings
from pathlib import Path

# ── Fix 2: Suppress pynvml deprecation FutureWarning ─────────────────────────
warnings.filterwarnings(
    "ignore",
    message="The pynvml package is deprecated",
    category=FutureWarning,
)

import mlflow
import numpy as np
import torch
import yaml
from huggingface_hub import HfApi

from src.data.dataset_builder import build_chatml_dataset
from src.data.tokenizer_pipeline import load_and_tokenize
from src.evaluation.evaluator import evaluate
from src.monitoring.hardware_monitor import HardwareMonitor, log_system_metrics
from src.monitoring.evaluation_logger import EvaluationPaths
from src.monitoring.report_builder import build_run_report, build_comparison_summary, write_comparison_report
from src.monitoring.run_manager import RunManager
from src.monitoring.training_logger import TrainingArtifactCallback, EpochProbeCallback, write_best_model_info
from src.monitoring.ui_dashboard import launch
from src.training.model_loader import load_model
from src.training.trainer import train


# ==============================================================================
# TIMER
# ==============================================================================

class Timer:
    def __init__(self) -> None:
        self._start = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def fmt(self) -> str:
        s = int(self.elapsed())
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h:
            return f"{h}h {m}m {sec}s"
        if m:
            return f"{m}m {sec}s"
        return f"{sec}s"


def _stage(name: str) -> Timer:
    print(f"\n{'─' * 68}")
    print(f"  ⏱  {name}")
    print(f"{'─' * 68}")
    return Timer()


def _done(timer: Timer, name: str) -> None:
    print(f"  ✅ {name} — {timer.fmt()}")


# ==============================================================================
# CONFIG HELPERS
# ==============================================================================

def normalize_config(config: dict) -> dict:
    config = dict(config)

    if "alpha" in config and "lora_alpha" not in config:
        config["lora_alpha"] = config["alpha"]
    if "dropout" in config and "lora_dropout" not in config:
        config["lora_dropout"] = config["dropout"]

    required = [
        "dataset_path", "model_name", "max_seq_length", "output_dir",
        "batch_size", "gradient_accumulation", "epochs",
        "learning_rate", "mlflow_experiment",
    ]
    missing = [k for k in required if k not in config]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")

    validation_split = float(config.get("validation_split", 0.1))
    if not (0 < validation_split < 1):
        raise ValueError(f"validation_split must be between 0 and 1, got {validation_split}")
    learning_rate = float(config["learning_rate"])
    if not (0 < learning_rate < 1):
        raise ValueError(f"learning_rate seems wrong: {learning_rate}")
    lora_r = int(config.get("lora_r", 32))
    if lora_r <= 0:
        raise ValueError(f"lora_r must be positive, got {lora_r}")
    epochs = int(config["epochs"])
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")

    config.setdefault("artifacts_root",            "artifacts")
    config.setdefault("run_name_prefix",            "run")
    config.setdefault("hardware_poll_interval_sec", 30)
    config.setdefault("evaluation_enabled",         False)
    config.setdefault("base_evaluation_enabled",    False)
    config.setdefault("evaluation_test_path",       "")
    config.setdefault("evaluation_max_new_tokens",  512)
    config.setdefault("evaluation_temperature",     0.0)
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_model_name(model_name: str) -> None:
    try:
        HfApi().model_info(model_name)
    except Exception as exc:
        raise ValueError(f"Unable to resolve HF model '{model_name}': {exc}") from exc


def log_params(config: dict, dataset_summary: dict) -> None:
    safe_params = {
        "model_name":              config["model_name"],
        "max_seq_length":          config["max_seq_length"],
        "load_in_4bit":            config.get("load_in_4bit", True),
        "lora_r":                  config.get("lora_r", 32),
        "lora_alpha":              config.get("lora_alpha", 64),
        "lora_dropout":            config.get("lora_dropout", 0.0),
        "batch_size":              config["batch_size"],
        "gradient_accumulation":   config["gradient_accumulation"],
        "epochs":                  config["epochs"],
        "learning_rate":           config["learning_rate"],
        "validation_split":        config.get("validation_split", 0.1),
        "training_filenames":      ",".join(config.get("training_filenames", [])),
        "skip_empty_user":         config.get("skip_empty_user", True),
        "num_valid_samples":       dataset_summary["num_valid_samples"],
        "num_train_samples":       dataset_summary["num_train_samples"],
        "num_val_samples":         dataset_summary["num_val_samples"],
        "skipped_empty_user":      dataset_summary["skipped_empty_user"],
        "skipped_empty_assistant": dataset_summary["skipped_empty_assistant"],
        "run_id":                  config.get("run_id", ""),
    }
    mlflow.log_params(safe_params)


def _save_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def _log_eval_metrics_to_mlflow(summary_path: str, prefix: str) -> None:
    """
    Log eval metrics from a summary JSON to MLflow under a given prefix.
    prefix should be "base_" or "finetuned_".
    Judge scores are logged with a _secondary suffix to distinguish them.
    """
    if not summary_path or not os.path.exists(summary_path):
        return
    try:
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
        primary_keys = {"avg_field_coverage", "visual_type_accuracy", "pass_rate",
                        "num_examples", "failed_examples"}
        secondary_keys = {"avg_judge_score"}
        for k, v in summary.items():
            if not isinstance(v, (int, float)) or v is None:
                continue
            if k in primary_keys:
                mlflow.log_metric(f"{prefix}{k}", float(v))
            elif k in secondary_keys:
                mlflow.log_metric(f"{prefix}{k}_secondary", float(v))
    except Exception:
        pass


def _gpu_cleanup(label: str = "") -> None:
    """Delete nothing — just flush VRAM. Caller must del model first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if label:
        print(f"  ✓ GPU cache cleared ({label})")


# ==============================================================================
# TRAIN / EVAL OVERLAP CHECK
# ==============================================================================

def _check_train_eval_overlap(
    train_manifest_path: str,
    eval_test_path: str,
) -> dict:
    """
    Lightweight check: compare (user, assistant) hashes between the training
    manifest and the evaluation test file.

    Returns a dict with:
      overlap_count  : number of exact (user+assistant) matches
      overlap_rate   : overlap_count / eval_samples
      eval_samples   : total rows in the eval file
      train_samples  : total rows in the train manifest
      leaked_ids     : list of sample_ids (or indices) that overlap (capped at 20)

    Logs a warning to stdout if overlap > 0.
    Does NOT block the pipeline — callers decide whether to abort.
    """
    import hashlib

    def _row_hash(messages: list) -> str | None:
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), None)
        asst = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), None)
        if user is None or asst is None:
            return None
        key = (user.strip() + "|||" + asst.strip()).encode("utf-8")
        return hashlib.sha256(key).hexdigest()

    train_hashes: set[str] = set()
    train_samples = 0

    if os.path.exists(train_manifest_path):
        with open(train_manifest_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                train_samples += 1
                try:
                    row = json.loads(line)
                    h = _row_hash(row.get("messages", []))
                    if h:
                        train_hashes.add(h)
                except Exception:
                    pass

    overlap_count = 0
    leaked_ids: list[str] = []
    eval_samples = 0

    if os.path.exists(eval_test_path):
        with open(eval_test_path, encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                eval_samples += 1
                try:
                    row = json.loads(line)
                    h = _row_hash(row.get("messages", []))
                    if h and h in train_hashes:
                        overlap_count += 1
                        if len(leaked_ids) < 20:
                            sid = row.get("sample_id", f"row_{idx}")
                            leaked_ids.append(str(sid))
                except Exception:
                    pass

    overlap_rate = round(overlap_count / eval_samples, 4) if eval_samples else 0.0

    result = {
        "train_samples":  train_samples,
        "eval_samples":   eval_samples,
        "overlap_count":  overlap_count,
        "overlap_rate":   overlap_rate,
        "leaked_ids":     leaked_ids,
    }

    if overlap_count > 0:
        print(f"  ⚠️  OVERLAP WARNING: {overlap_count}/{eval_samples} eval samples "
              f"({overlap_rate:.1%}) appear in the training set.")
        print(f"     First leaked IDs: {leaked_ids[:5]}")
        print(f"     Results may reflect memorisation, not generalisation.")
    else:
        print(f"  ✓ Overlap check passed: 0/{eval_samples} eval samples found in training set.")

    return result


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    pipeline_timer = Timer()

    if not torch.cuda.is_available():
        raise RuntimeError("❌ CUDA GPU not available. Training requires GPU.")

    # ── Load config ───────────────────────────────────────────────────────────
    with open("configs/training_config.yaml", "r", encoding="utf-8") as handle:
        config = normalize_config(yaml.safe_load(handle))

    run_manager = RunManager(
        artifacts_root=config.get("artifacts_root", "artifacts"),
        run_name_prefix=config.get("run_name_prefix", "run"),
    )
    config["run_id"]    = run_manager.run_id
    config["output_dir"] = str(run_manager.paths.checkpoints_dir)
    train_path   = str(run_manager.paths.train_manifest)
    val_path     = str(run_manager.paths.val_manifest)
    summary_path = str(run_manager.paths.dataset_summary)

    # ── Resolve relative paths to absolute ────────────────────────────────────
    dataset_root = config["dataset_path"]
    if not os.path.isabs(dataset_root):
        dataset_root = os.path.normpath(os.path.join(os.getcwd(), dataset_root))
        config["dataset_path"] = dataset_root

    eval_test_path = str(config.get("evaluation_test_path", "")).strip()
    if eval_test_path and not os.path.isabs(eval_test_path):
        eval_test_path = os.path.normpath(os.path.join(os.getcwd(), eval_test_path))
        config["evaluation_test_path"] = eval_test_path

    run_manager.snapshot_config(config)
    run_manager.snapshot_env()

    with run_manager.capture_terminal():

        print(f"\n{'═' * 68}")
        print(f"  🚀 PBI VISUALS FINE-TUNING PIPELINE")
        print(f"{'═' * 68}")
        print(f"  Run ID       : {run_manager.run_id}")
        print(f"  Artifacts    : {run_manager.paths.root}")
        print(f"  GPU          : {torch.cuda.get_device_name(0)}")
        print(f"  Dataset      : {dataset_root}")
        print(f"  Eval set     : {eval_test_path or '(disabled)'}")
        print(f"  Base eval    : {'enabled' if config.get('base_evaluation_enabled') else 'disabled'}")
        print(f"  FT eval      : {'enabled' if config.get('evaluation_enabled') else 'disabled'}")
        print(f"{'═' * 68}")

        set_seed(int(config.get("seed", 42)))
        validate_model_name(config["model_name"])

        # ── STAGE 1: Build dataset ────────────────────────────────────────────
        t = _stage("STAGE 1 / 6 — Building ChatML dataset")
        dataset_summary = build_chatml_dataset(
            dataset_root=config["dataset_path"],
            train_output_file=train_path,
            val_output_file=val_path,
            summary_output_file=summary_path,
            validation_split=float(config.get("validation_split", 0.1)),
            seed=int(config.get("seed", 42)),
            skip_empty_user=bool(config.get("skip_empty_user", True)),
            training_filenames=config.get("training_filenames"),
            strict_training_files=bool(config.get("strict_training_files", True)),
        )
        _done(t, "Dataset built")

        mlflow.set_experiment(config["mlflow_experiment"])
        with mlflow.start_run(run_name=run_manager.run_id):
            log_params(config, dataset_summary)
            log_system_metrics(prefix="pretrain")

            # ── STAGE 2: Tokenize ─────────────────────────────────────────────
            t = _stage("STAGE 2 / 6 — Tokenizing datasets")
            train_dataset, val_dataset, tokenizer = load_and_tokenize(
                train_dataset_path=train_path,
                val_dataset_path=val_path,
                model_name=config["model_name"],
                max_seq_length=int(config["max_seq_length"]),
                num_proc=int(config.get("num_proc", 4)),
            )
            _done(t, "Tokenization complete")

            # ── STAGE 2.5: Base model evaluation ─────────────────────────────
            # Run BEFORE Stage 3 so LoRA adapters have NOT been applied yet.
            # The base model is loaded fresh from the HF hub / cache using
            # AutoModelForCausalLM (inside evaluate()). This is a plain
            # full-precision load — NOT the QLoRA training model.
            # evaluate() deletes the model from VRAM before returning,
            # so Stage 3 starts with a clean GPU.
            base_eval_summary_path = None

            # ── Train/eval overlap check ──────────────────────────────────
            # Run before any evaluation so results are trustworthy.
            # Warns if eval samples exist in the training set.
            overlap_result = {}
            if eval_test_path and os.path.exists(eval_test_path):
                overlap_result = _check_train_eval_overlap(
                    train_manifest_path=train_path,
                    eval_test_path=eval_test_path,
                )
                try:
                    mlflow.log_metric("eval_overlap_count", float(overlap_result.get("overlap_count", 0)))
                    mlflow.log_metric("eval_overlap_rate",  float(overlap_result.get("overlap_rate", 0.0)))
                except Exception:
                    pass

            if bool(config.get("base_evaluation_enabled", False)):
                test_path_resolved = eval_test_path

                if not test_path_resolved:
                    print("\n⚠️  evaluation_test_path is empty — skipping base eval.")
                elif not os.path.exists(test_path_resolved):
                    print(f"\n⚠️  Eval test file not found: {test_path_resolved}")
                    print("     Skipping base evaluation.")
                else:
                    t = _stage("STAGE 2.5 / 6 — Base model evaluation")
                    print(f"  Model    : {config['model_name']} (base, no LoRA)")
                    print(f"  Test set : {test_path_resolved}")

                    base_eval_output = str(
                        run_manager.paths.evaluation_dir / "base" / "full_evaluation_output.json"
                    )

                    evaluate(
                        model_path=config["model_name"],   # HF hub ID — no merge needed
                        test_path=test_path_resolved,
                        output_path=base_eval_output,
                        max_new_tokens=int(config.get("evaluation_max_new_tokens", 512)),
                        temperature=float(config.get("evaluation_temperature", 0.0)),
                        run_id=run_manager.run_id,
                        evaluation_paths=EvaluationPaths(
                            prompts_and_responses=str(run_manager.paths.base_prompts_and_responses),
                            per_sample_results=str(run_manager.paths.base_per_sample_results),
                            failed_cases=str(run_manager.paths.base_failed_cases),
                            best_cases=str(run_manager.paths.base_best_cases),
                            eval_summary_json=str(run_manager.paths.base_eval_summary_json),
                            eval_summary_txt=str(run_manager.paths.base_eval_summary_txt),
                        ),
                    )
                    # evaluate() already freed the model from VRAM
                    _gpu_cleanup("post base eval")

                    base_eval_summary_path = str(run_manager.paths.base_eval_summary_json)
                    base_eval_time = t.elapsed()
                    _done(t, f"Base eval complete  ({int(base_eval_time // 60)}m {int(base_eval_time % 60)}s)")
                    mlflow.log_metric("base_eval_time_seconds", round(base_eval_time, 1))

                    # Log base metrics with base_ prefix
                    _log_eval_metrics_to_mlflow(base_eval_summary_path, prefix="base_")
            else:
                print("\n  ℹ️  Base evaluation disabled (base_evaluation_enabled: false)")

            # ── STAGE 3: Load model ───────────────────────────────────────────
            # GPU is clean here — base eval freed its model before returning.
            t = _stage("STAGE 3 / 6 — Loading Qwen model + LoRA adapters (QLoRA)")
            model, tokenizer = load_model(config)
            _done(t, "Model loaded")

            # ── STAGE 4: Training ─────────────────────────────────────────────
            t = _stage("STAGE 4 / 6 — QLoRA Fine-tuning")
            print(f"  Train samples : {dataset_summary['num_train_samples']:,}")
            print(f"  Val samples   : {dataset_summary['num_val_samples']:,}")
            print(f"  Epochs        : {config['epochs']}")
            print(f"  Batch size    : {config['batch_size']} × "
                  f"grad_accum {config['gradient_accumulation']}")

            training_callback = TrainingArtifactCallback(
                run_id=run_manager.run_id,
                trainer_events_path=str(run_manager.paths.trainer_events),
                step_metrics_path=str(run_manager.paths.step_metrics),
                epoch_metrics_path=str(run_manager.paths.epoch_metrics),
            )

            # ── Epoch probe callback ──────────────────────────────────────────
            probe_callback = None
            if bool(config.get("epoch_probe_enabled", True)):
                from src.evaluation.epoch_probe import DEFAULT_PROBE_PROMPTS
                num_probes = int(config.get("epoch_probe_num_prompts", 10))
                probe_prompts = DEFAULT_PROBE_PROMPTS[:num_probes]
                probe_callback = EpochProbeCallback(
                    model=model,
                    tokenizer=tokenizer,
                    probe_dir=str(run_manager.paths.epoch_probe_dir),
                    probe_summary_path=str(run_manager.paths.epoch_probe_summary),
                    prompts=probe_prompts,
                    max_new_tokens=int(config.get("epoch_probe_max_new_tokens", 128)),
                )
                print(f"  📋 Epoch probe: {num_probes} prompts after each epoch")
            else:
                print("  ℹ️  Epoch probe disabled (epoch_probe_enabled: false)")

            active_callbacks = [training_callback]
            if probe_callback is not None:
                active_callbacks.append(probe_callback)

            hardware_monitor = HardwareMonitor(
                csv_path=str(run_manager.paths.hardware_metrics),
                interval_seconds=int(config.get("hardware_poll_interval_sec", 30)),
            )
            hardware_monitor.start()
            trainer = None
            try:
                trainer = train(
                    model, tokenizer,
                    train_dataset, val_dataset,
                    config,
                    callbacks=active_callbacks,
                )
            finally:
                hardware_monitor.stop()

            train_time = t.elapsed()
            _done(t, f"Training complete  ({int(train_time // 60)}m {int(train_time % 60)}s)")
            log_system_metrics(prefix="posttrain")
            mlflow.log_metric("training_time_seconds", round(train_time, 1))
            mlflow.log_metric("training_time_minutes", round(train_time / 60, 2))

            if trainer is not None:
                if trainer.state.log_history:
                    _save_json(
                        run_manager.paths.logs_dir / "last_trainer_log.json",
                        trainer.state.log_history[-1],
                    )
                write_best_model_info(str(run_manager.paths.best_model_info), trainer)

            # ── STAGE 5: Fine-tuned model evaluation ──────────────────────────
            trainer_state = None          # initialise here — safe whether eval runs or not
            finetuned_eval_summary_path = None

            if bool(config.get("evaluation_enabled", False)):
                test_path_resolved = eval_test_path

                if not test_path_resolved:
                    print("\n⚠️  evaluation_test_path is empty — skipping fine-tuned eval.")
                elif not os.path.exists(test_path_resolved):
                    print(f"\n⚠️  Eval test file not found: {test_path_resolved}")
                    print("     Run build_visual_eval_set.py first to generate it.")
                else:
                    t = _stage("STAGE 5 / 6 — Fine-tuned model evaluation")
                    print(f"  Test set : {test_path_resolved}")

                    # Capture trainer state before deleting trainer
                    if trainer is not None:
                        try:
                            trainer_state = {
                                "global_step": trainer.state.global_step,
                                "epoch":       trainer.state.epoch,
                            }
                        except Exception:
                            pass

                    # Free training model from GPU before loading eval model
                    print("  🧹 Freeing training model from GPU ...")
                    del model
                    model = None
                    if trainer is not None:
                        del trainer
                        trainer = None
                    _gpu_cleanup("post training")
                    print("  ✓ Training model freed")

                    # Merge LoRA adapters — eval requires full weights
                    merged_path = str(run_manager.paths.checkpoints_dir) + "_merged"
                    print(f"  🔀 Merging LoRA adapters → {merged_path}")
                    from unsloth import FastLanguageModel
                    merge_model, merge_tokenizer = FastLanguageModel.from_pretrained(
                        model_name=str(run_manager.paths.checkpoints_dir),
                        max_seq_length=int(config["max_seq_length"]),
                        dtype=torch.bfloat16,
                        load_in_4bit=bool(config.get("load_in_4bit", True)),
                        trust_remote_code=True,
                    )
                    merge_model.save_pretrained_merged(
                        merged_path,
                        merge_tokenizer,
                        save_method="merged_16bit",
                    )
                    del merge_model
                    _gpu_cleanup("post merge")
                    print("  ✓ Merge complete")

                    # Run fine-tuned evaluation
                    finetuned_eval_output = str(
                        run_manager.paths.evaluation_dir / "finetuned" / "full_evaluation_output.json"
                    )
                    evaluate(
                        model_path=merged_path,
                        test_path=test_path_resolved,
                        output_path=finetuned_eval_output,
                        max_new_tokens=int(config.get("evaluation_max_new_tokens", 512)),
                        temperature=float(config.get("evaluation_temperature", 0.0)),
                        run_id=run_manager.run_id,
                        evaluation_paths=EvaluationPaths(
                            prompts_and_responses=str(run_manager.paths.prompts_and_responses),
                            per_sample_results=str(run_manager.paths.per_sample_results),
                            failed_cases=str(run_manager.paths.failed_cases),
                            best_cases=str(run_manager.paths.best_cases),
                            eval_summary_json=str(run_manager.paths.eval_summary_json),
                            eval_summary_txt=str(run_manager.paths.eval_summary_txt),
                        ),
                    )
                    # evaluate() already freed the model from VRAM
                    _gpu_cleanup("post finetuned eval")

                    finetuned_eval_summary_path = str(run_manager.paths.eval_summary_json)
                    ft_eval_time = t.elapsed()
                    _done(t, f"Fine-tuned eval complete  ({int(ft_eval_time // 60)}m {int(ft_eval_time % 60)}s)")
                    mlflow.log_metric("finetuned_eval_time_seconds", round(ft_eval_time, 1))

                    # Log fine-tuned metrics with finetuned_ prefix
                    _log_eval_metrics_to_mlflow(finetuned_eval_summary_path, prefix="finetuned_")
            else:
                print("\n  ℹ️  Fine-tuned evaluation disabled (evaluation_enabled: false)")

            # ── STAGE 6: Comparison report + MLflow comparison metrics ────────
            t = _stage("STAGE 6 / 6 — Building reports")

            # trainer_state was captured in Stage 5 before trainer was deleted.
            # If evaluation was disabled, trainer still exists here — capture it now.
            if trainer_state is None and trainer is not None:
                try:
                    trainer_state = {
                        "global_step": trainer.state.global_step,
                        "epoch":       trainer.state.epoch,
                    }
                except Exception:
                    pass

            # Main run report (includes comparison section when both evals ran)
            build_run_report(
                path=str(run_manager.paths.run_report),
                run_id=run_manager.run_id,
                config=config,
                dataset_summary_path=summary_path,
                eval_summary_path=finetuned_eval_summary_path,
                best_model_info_path=str(run_manager.paths.best_model_info),
                trainer_state=trainer_state,
                base_eval_summary_path=base_eval_summary_path,
            )

            # Machine-readable comparison JSON + MLflow comparison_ metrics
            if base_eval_summary_path and finetuned_eval_summary_path:
                comparison = build_comparison_summary(
                    path=str(run_manager.paths.comparison_summary_json),
                    run_id=run_manager.run_id,
                    base_eval_summary_path=base_eval_summary_path,
                    finetuned_eval_summary_path=finetuned_eval_summary_path,
                )
                # Log deltas to MLflow with comparison_ prefix
                _JUDGE_KEYS = {"avg_judge_score"}  # secondary — never log as plain metric
                try:
                    for k, v in comparison.get("delta", {}).items():
                        if v is not None:
                            mlflow.log_metric(f"comparison_delta_{k}", float(v))
                    # Log absolute values — skip judge scores (secondary only)
                    for k, v in comparison.get("base", {}).items():
                        if not isinstance(v, (int, float)) or v is None:
                            continue
                        if k in _JUDGE_KEYS:
                            mlflow.log_metric(f"base_{k}_secondary", float(v))
                        else:
                            mlflow.log_metric(f"base_{k}", float(v))
                    for k, v in comparison.get("finetuned", {}).items():
                        if not isinstance(v, (int, float)) or v is None:
                            continue
                        if k in _JUDGE_KEYS:
                            mlflow.log_metric(f"finetuned_{k}_secondary", float(v))
                        else:
                            mlflow.log_metric(f"finetuned_{k}", float(v))
                except Exception:
                    pass
                # Write dedicated human-readable comparison_report.txt
                write_comparison_report(
                    path=str(run_manager.paths.comparison_report),
                    run_id=run_manager.run_id,
                    base_eval_summary_path=base_eval_summary_path,
                    finetuned_eval_summary_path=finetuned_eval_summary_path,
                )
                print(f"  📊 Comparison summary → {run_manager.paths.comparison_summary_json}")
                print(f"  📋 Comparison report  → {run_manager.paths.comparison_report}")

            _done(t, "Reports built")

        # ── FINAL SUMMARY ─────────────────────────────────────────────────────
        total = pipeline_timer.elapsed()
        h, rem = divmod(int(total), 3600)
        m, s   = divmod(rem, 60)
        total_str = f"{h}h {m}m {s}s" if h else f"{m}m {s}s"

        print(f"\n{'═' * 68}")
        print(f"  🏁 PIPELINE COMPLETE")
        print(f"{'═' * 68}")
        print(f"  Run ID        : {run_manager.run_id}")
        print(f"  Total time    : {total_str}")
        print(f"  Artifacts     : {run_manager.paths.root}")
        print(f"  Checkpoints   : {run_manager.paths.checkpoints_dir}")
        if base_eval_summary_path and os.path.exists(base_eval_summary_path):
            print(f"  Base eval     : {base_eval_summary_path}")
        if finetuned_eval_summary_path and os.path.exists(finetuned_eval_summary_path):
            print(f"  FT eval       : {finetuned_eval_summary_path}")
        if (base_eval_summary_path and finetuned_eval_summary_path and
                os.path.exists(str(run_manager.paths.comparison_summary_json))):
            print(f"  Comparison    : {run_manager.paths.comparison_summary_json}")
        print(f"{'═' * 68}\n")

        if bool(config.get("launch_dashboard", False)):
            launch(
                summary_path=summary_path,
                trainer_log_path=str(
                    run_manager.paths.logs_dir / "last_trainer_log.json"
                ),
                eval_summary_path=str(run_manager.paths.eval_summary_json),
                share=bool(config.get("gradio_share", False)),
            )


if __name__ == "__main__":
    main()
