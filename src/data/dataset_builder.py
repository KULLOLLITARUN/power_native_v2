from __future__ import annotations

import glob
import json
import os
import random
from typing import Any, Iterable

ROLE_ORDER = ("system", "user", "assistant")
DEFAULT_TRAINING_FILES = ("visuals_training.jsonl",)


def _read_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"⚠️ Skipping invalid JSON at {path}:{line_no} ({exc})")


def _task_from_filename(path: str) -> str:
    return "visuals" if "visuals_training" in os.path.basename(path) else "unknown"


def _find_training_files(
    dataset_root: str,
    allowed_filenames: Iterable[str] | None = None,
    strict: bool = True,
) -> list[str]:
    """
    Scans two layouts:

    Layout A — nested per-project (original pipeline_output structure):
        powerBi_Visuals/.../training/visuals_training.jsonl

    Layout B — flat collected folder (produced by visual_scan.py):
        powerBi_Visuals/training_jsonl/<Project>__visuals_training.jsonl

    Harmony files are always excluded.
    """
    allowed = set(allowed_filenames or DEFAULT_TRAINING_FILES)
    files: list[str] = []
    seen:  set[str]  = set()

    # Layout A — nested training/ subfolders
    for path in glob.glob(
        os.path.join(dataset_root, "**", "training", "*.jsonl"), recursive=True
    ):
        base = os.path.basename(path)
        if "harmony" in base.lower():
            continue
        if f"{os.sep}training{os.sep}harmony{os.sep}" in path:
            continue
        if any(base == a or base.endswith("__" + a) for a in allowed):
            if path not in seen:
                files.append(path)
                seen.add(path)

    # Layout B — flat training_jsonl/ folder
    flat_dir = os.path.join(dataset_root, "training_jsonl")
    if os.path.isdir(flat_dir):
        for path in sorted(glob.glob(os.path.join(flat_dir, "*.jsonl"))):
            base = os.path.basename(path)
            if "harmony" in base.lower():
                continue
            if any(base == a or base.endswith("__" + a) for a in allowed):
                if path not in seen:
                    files.append(path)
                    seen.add(path)

    files = sorted(files)

    if strict and not files:
        print(f"⚠️ No training files matching {allowed} found under {dataset_root}")

    print(f"  📂 Found {len(files)} visuals_training.jsonl file(s)")
    return files


def _normalize_messages(messages: Any) -> list[dict[str, str]] | None:
    if not isinstance(messages, list):
        return None
    normalized: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            return None
        role    = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role not in ROLE_ORDER:
            return None
        normalized.append({"role": role, "content": content})
    if [m["role"] for m in normalized] != list(ROLE_ORDER):
        return None
    return normalized


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _summary_row(label: str) -> dict[str, int]:
    return {
        "task_type": label, "num_seen": 0, "num_valid": 0,
        "skipped_invalid": 0, "skipped_empty_user": 0,
        "skipped_empty_assistant": 0, "duplicates_removed": 0,
    }


def build_chatml_dataset(
    dataset_root: str,
    train_output_file: str,
    val_output_file: str,
    summary_output_file: str,
    validation_split: float = 0.1,
    seed: int = 42,
    skip_empty_user: bool = True,
    training_filenames: Iterable[str] | None = None,
    strict_training_files: bool = True,
) -> dict[str, Any]:
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    files = _find_training_files(
        dataset_root=dataset_root,
        allowed_filenames=training_filenames,
        strict=strict_training_files,
    )
    if not files:
        raise FileNotFoundError(
            f"No visuals_training.jsonl found under {dataset_root}. "
            "Check dataset_path in training_config.yaml."
        )

    print(f"🔎 Found {len(files)} visuals_training.jsonl file(s)")

    dedupe:                  set[tuple[str, str, str]] = set()
    cleaned_rows:            list[dict[str, Any]]      = []
    skipped_invalid          = 0
    skipped_empty_user       = 0
    skipped_empty_assistant  = 0
    duplicates               = 0
    by_task:    dict[str, dict] = {}
    by_project: dict[str, dict] = {}

    for file_path in files:
        task_type = _task_from_filename(file_path)

        # Derive project name
        base = os.path.basename(file_path)
        if "__visuals_training.jsonl" in base:
            # Flat layout: "PieChart by iFour__visuals_training.jsonl"
            project_name = base.replace("__visuals_training.jsonl", "")
        else:
            # Nested layout: .../ProjectName/training/visuals_training.jsonl
            project_name = os.path.basename(os.path.dirname(os.path.dirname(file_path)))

        by_task.setdefault(task_type, _summary_row(task_type))
        by_project.setdefault(project_name, _summary_row(project_name))

        for record in _read_jsonl(file_path):
            by_task[task_type]["num_seen"]       += 1
            by_project[project_name]["num_seen"] += 1

            messages = _normalize_messages(record.get("messages"))
            if not messages:
                skipped_invalid += 1
                by_task[task_type]["skipped_invalid"]       += 1
                by_project[project_name]["skipped_invalid"] += 1
                continue

            sys_txt  = messages[0]["content"]
            usr_txt  = messages[1]["content"]
            asst_txt = messages[2]["content"]

            if not asst_txt:
                skipped_empty_assistant += 1
                by_task[task_type]["skipped_empty_assistant"]       += 1
                by_project[project_name]["skipped_empty_assistant"] += 1
                continue

            if skip_empty_user and not usr_txt:
                skipped_empty_user += 1
                by_task[task_type]["skipped_empty_user"]       += 1
                by_project[project_name]["skipped_empty_user"] += 1
                continue

            key = (sys_txt, usr_txt, asst_txt)
            if key in dedupe:
                duplicates += 1
                by_task[task_type]["duplicates_removed"]       += 1
                by_project[project_name]["duplicates_removed"] += 1
                continue
            dedupe.add(key)

            cleaned_rows.append({
                "task_type":    task_type,
                "project_name": project_name,
                "source_file":  os.path.relpath(file_path, dataset_root),
                "messages":     messages,
            })
            by_task[task_type]["num_valid"]       += 1
            by_project[project_name]["num_valid"] += 1

    if not cleaned_rows:
        raise ValueError(
            "No valid training samples after filtering. "
            "All visuals_training.jsonl rows had empty assistant fields."
        )

    if not 0 <= validation_split < 1:
        raise ValueError("validation_split must be in [0, 1)")

    rng      = random.Random(seed)
    rng.shuffle(cleaned_rows)
    val_size = max(1, int(len(cleaned_rows) * validation_split)) if validation_split > 0 and len(cleaned_rows) > 1 else 0
    train_rows = cleaned_rows[: len(cleaned_rows) - val_size]
    val_rows   = cleaned_rows[len(cleaned_rows) - val_size :]

    _write_jsonl(train_output_file, train_rows)
    _write_jsonl(val_output_file,   val_rows)

    summary = {
        "dataset_root":            dataset_root,
        "source_files":            files,
        "num_source_files":        len(files),
        "training_filenames":      list(training_filenames or DEFAULT_TRAINING_FILES),
        "num_valid_samples":       len(cleaned_rows),
        "num_train_samples":       len(train_rows),
        "num_val_samples":         len(val_rows),
        "skipped_invalid":         skipped_invalid,
        "skipped_empty_user":      skipped_empty_user,
        "skipped_empty_assistant": skipped_empty_assistant,
        "duplicates_removed":      duplicates,
        "skip_empty_user":         skip_empty_user,
        "validation_split":        validation_split,
        "seed":                    seed,
        "by_task":                 by_task,
        "by_project":              by_project,
    }

    os.makedirs(os.path.dirname(summary_output_file), exist_ok=True)
    with open(summary_output_file, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"✅ Train : {len(train_rows):,}  |  Val : {len(val_rows):,}  |  Dupes removed : {duplicates:,}")
    print(f"📊 By task : { {k: v['num_valid'] for k, v in by_task.items()} }")
    return summary
