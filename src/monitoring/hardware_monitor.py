from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import psutil

try:
    # ── Fix 5: Prefer nvidia-ml-py over deprecated pynvml ────────────────────
    # nvidia-ml-py is the maintained replacement for pynvml.
    # We try pynvml as fallback so existing environments still work.
    try:
        from pynvml import (
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlShutdown,
        )
    except ImportError:
        from pynvml import (  # type: ignore[no-redef]
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlShutdown,
        )
except Exception:
    nvmlInit = None  # pragma: no cover - runtime environment dependent


def _gpu_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "gpu_utilization_pct": None,
        "gpu_memory_used_mb": None,
        "gpu_memory_total_mb": None,
    }
    if nvmlInit is None:
        return snapshot

    try:
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)
        mem = nvmlDeviceGetMemoryInfo(handle)
        util = nvmlDeviceGetUtilizationRates(handle)
        snapshot["gpu_memory_used_mb"] = round(mem.used / (1024 * 1024), 2)
        snapshot["gpu_memory_total_mb"] = round(mem.total / (1024 * 1024), 2)
        snapshot["gpu_utilization_pct"] = util.gpu
    except Exception as exc:  # pragma: no cover
        print(f"⚠️ GPU monitoring unavailable: {exc}")
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass
    return snapshot


def collect_system_snapshot() -> dict[str, Any]:
    snapshot = {
        "timestamp": datetime.now().isoformat(),
        "cpu_percent": psutil.cpu_percent(),
        "ram_used_mb": round(psutil.virtual_memory().used / (1024 * 1024), 2),
        "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 2),
    }
    snapshot.update(_gpu_snapshot())
    return snapshot


def log_system_metrics(prefix: str = "system") -> None:
    snap = collect_system_snapshot()
    mlflow.log_metric(f"{prefix}_cpu_usage_pct", snap["cpu_percent"])
    if snap.get("ram_total_mb"):
        mlflow.log_metric(f"{prefix}_ram_usage_pct", (snap["ram_used_mb"] / snap["ram_total_mb"]) * 100)
    if snap.get("gpu_memory_used_mb") is not None:
        mlflow.log_metric(f"{prefix}_gpu_memory_used_gb", snap["gpu_memory_used_mb"] / 1024)
    if snap.get("gpu_utilization_pct") is not None:
        mlflow.log_metric(f"{prefix}_gpu_utilization_pct", snap["gpu_utilization_pct"])


class HardwareMonitor:
    def __init__(self, csv_path: str, interval_seconds: int = 30) -> None:
        self.csv_path = Path(csv_path)
        self.interval_seconds = max(5, int(interval_seconds))
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self._fieldnames = [
            "timestamp",
            "cpu_percent",
            "ram_used_mb",
            "ram_total_mb",
            "gpu_utilization_pct",
            "gpu_memory_used_mb",
            "gpu_memory_total_mb",
        ]
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
                writer.writeheader()

    def _run(self) -> None:
        # ── Fix 6: Keep file open for entire monitoring session ───────────────
        # Previously opened/closed the file on every poll — risks corrupt last
        # row if process crashes mid-write. Now: open once, flush after each row.
        with open(self.csv_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            while not self.stop_event.is_set():
                row = collect_system_snapshot()
                writer.writerow(row)
                handle.flush()  # ensure row is on disk before next poll
                self.stop_event.wait(self.interval_seconds)

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(1, self.interval_seconds + 5))
