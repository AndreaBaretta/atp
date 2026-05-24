from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from atp.core.interfaces import TrajectoryBundle, TrajectoryStore
from atp.storage import ensure_dir, write_jsonl


class ParquetTrajectoryStore(TrajectoryStore):
    def __init__(self, output_dir: str | Path, save_jsonl_blobs: bool = True) -> None:
        self.output_dir = ensure_dir(output_dir)
        self.save_jsonl_blobs = save_jsonl_blobs
        self.events: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []

    def log_event(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)

    def log_update(self, payload: dict[str, Any]) -> None:
        self.updates.append(payload)

    def finalize(self, attempt_payload: dict[str, Any]) -> TrajectoryBundle:
        self.attempts.append(attempt_payload)
        attempts_path = self.output_dir / "attempts.parquet"
        events_path = self.output_dir / "trajectory_events.parquet"
        updates_path = self.output_dir / "online_updates.parquet"
        pd.DataFrame(self.attempts).to_parquet(attempts_path, index=False)
        pd.DataFrame(self.events).to_parquet(events_path, index=False)
        pd.DataFrame(self.updates).to_parquet(updates_path, index=False)
        if self.save_jsonl_blobs:
            write_jsonl(self.output_dir / "trajectory_blobs" / "events.jsonl", self.events)
        return TrajectoryBundle(
            attempts_path=str(attempts_path),
            events_path=str(events_path),
            updates_path=str(updates_path),
        )


def export_supervised_examples(trajectory_dir: str | Path, output_dir: str | Path) -> Path:
    output_root = ensure_dir(output_dir)
    events = pd.read_parquet(Path(trajectory_dir) / "trajectory_events.parquet")
    examples: list[dict[str, Any]] = []
    for row in events.to_dict(orient="records"):
        reward = float(row.get("reward", 0.0))
        action = row.get("action")
        prompt = row.get("prompt")
        if reward > 0 and action:
            examples.append({"task_type": "next_tactic", "prompt": prompt, "target_text": action, "reward": reward, "label": "positive"})
        elif reward < 0 and action:
            examples.append({"task_type": "repair", "prompt": prompt, "target_text": action, "reward": reward, "label": "negative"})
    target = output_root / "supervised_examples.jsonl"
    write_jsonl(target, examples)
    return target
