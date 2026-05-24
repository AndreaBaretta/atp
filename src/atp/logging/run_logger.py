from __future__ import annotations

from pathlib import Path
from typing import Any

from atp.core.specs import LoggingConfig
from atp.storage import ensure_dir, write_json, write_jsonl


class TrainingRunLogger:
    def __init__(self, config: LoggingConfig, run_dir: str | Path) -> None:
        self.config = config
        self.run_dir = ensure_dir(run_dir)
        self.metrics: list[dict[str, Any]] = []
        self._wandb_run = None
        if config.wandb_enabled and config.wandb_mode != "disabled":
            try:
                import wandb

                self._wandb_run = wandb.init(project=config.wandb_project, mode=config.wandb_mode, dir=str(self.run_dir))
            except Exception:
                self._wandb_run = None

    def log_metrics(self, step: int, payload: dict[str, float]) -> None:
        row = {"step": step, **payload}
        self.metrics.append(row)
        if self._wandb_run is not None:
            self._wandb_run.log(row)

    def finalize(self, summary: dict[str, Any]) -> tuple[Path, Path]:
        metrics_path = write_jsonl(self.run_dir / "metrics.jsonl", self.metrics)
        summary_path = write_json(self.run_dir / "summary.json", summary)
        if self._wandb_run is not None:
            self._wandb_run.summary.update(summary)
            self._wandb_run.finish()
        return metrics_path, summary_path
