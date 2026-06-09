"""Run artifact management.

Each command gets an immutable run directory. The helpers here deliberately
write status and metrics incrementally so failed runs still leave useful data.
"""

from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import traceback
import uuid
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml


class Tee:
    """Write text to the original stream and an artifact log file."""

    def __init__(self, stream: Any, log_path: Path) -> None:
        self.stream = stream
        self.log = log_path.open("a", encoding="utf-8")

    def write(self, data: str) -> int:
        self.stream.write(data)
        self.log.write(data)
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.log.flush()

    def close(self) -> None:
        self.log.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def short_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None
    return out or None


def make_run_id(stage: str, model: str, distance: int | None = None, scale: str | None = None) -> str:
    parts = [datetime.now().strftime("%Y-%m-%d_%H%M%S"), stage, model]
    if distance is not None:
        parts.append(f"d{distance}")
    if scale:
        parts.append(str(scale))
    parts.append(uuid.uuid4().hex[:6])
    return "_".join(parts)


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n")


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True, default=_json_default) + "\n")


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def append_csv_row(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


@dataclass
class RunArtifacts:
    run_id: str
    root: Path
    stage: str
    model: str

    @property
    def metrics_path(self) -> Path:
        return self.root / "metrics.jsonl"

    @property
    def status_path(self) -> Path:
        return self.root / "status.json"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    def write_status(self, status: str, **extra: Any) -> None:
        existing: dict[str, Any] = {}
        if self.status_path.exists():
            existing = json.loads(self.status_path.read_text())
        existing.update(extra)
        existing.update(
            {
                "run_id": self.run_id,
                "stage": self.stage,
                "model": self.model,
                "status": status,
                "updated_at": utc_now(),
            }
        )
        if status in {"completed", "failed", "interrupted", "marked_bad"}:
            existing.setdefault("ended_at", utc_now())
        write_json(self.status_path, existing)

    def append_metric(self, **values: Any) -> None:
        append_jsonl(self.metrics_path, {"time": utc_now(), **values})


def create_run(
    stage: str,
    model: str,
    config: dict[str, Any] | None = None,
    distance: int | None = None,
    scale: str | None = None,
    results_dir: Path | str = "results/runs",
) -> RunArtifacts:
    run_id = make_run_id(stage, model, distance=distance, scale=scale)
    root = Path(results_dir) / run_id
    root.mkdir(parents=True, exist_ok=False)
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "plots").mkdir(exist_ok=True)
    (root / "notes.md").write_text("# Run Notes\n\n")
    (root / "stdout.log").touch()
    (root / "stderr.log").touch()

    artifacts = RunArtifacts(run_id=run_id, root=root, stage=stage, model=model)
    manifest = {
        "run_id": run_id,
        "stage": stage,
        "model": model,
        "started_at": utc_now(),
        "cwd": os.getcwd(),
        "hostname": socket.gethostname(),
        "git_commit": short_git_commit(),
    }
    write_json(root / "manifest.json", manifest)
    if config is not None:
        write_yaml(root / "resolved_config.yaml", config)
        write_yaml(root / "config.yaml", config)
    artifacts.write_status("running", **manifest)
    return artifacts


@contextmanager
def managed_run(
    stage: str,
    model: str,
    config: dict[str, Any] | None = None,
    distance: int | None = None,
    scale: str | None = None,
    results_dir: Path | str = "results/runs",
) -> Iterator[RunArtifacts]:
    artifacts = create_run(stage, model, config, distance, scale, results_dir)
    stdout_tee = Tee(sys.stdout, artifacts.root / "stdout.log")
    stderr_tee = Tee(sys.stderr, artifacts.root / "stderr.log")
    try:
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            try:
                yield artifacts
            except KeyboardInterrupt:
                error = traceback.format_exc()
                (artifacts.root / "error.txt").write_text(error)
                artifacts.write_status("interrupted", failure_reason="KeyboardInterrupt")
                raise
            except Exception as exc:
                error = traceback.format_exc()
                (artifacts.root / "error.txt").write_text(error)
                artifacts.write_status("failed", failure_reason=str(exc))
                raise
            else:
                artifacts.write_status("completed")
    finally:
        stdout_tee.close()
        stderr_tee.close()
