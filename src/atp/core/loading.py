from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel

from atp.storage import read_json

T = TypeVar("T", bound=BaseModel)


def load_hydra_model(config_name: str, conf_root: str | Path, model_cls: type[T]) -> T:
    conf_path = Path(conf_root).resolve()
    with initialize_config_dir(config_dir=str(conf_path), version_base=None):
        cfg = compose(config_name=config_name)
    payload = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(payload, dict):
        raise TypeError("Expected mapping configuration from Hydra.")
    if "project_name" not in payload and len(payload) == 1:
        only_value = next(iter(payload.values()))
        if isinstance(only_value, dict):
            payload = only_value
    return model_cls.model_validate(payload)


def resolve_dataset_dir(workspace_root: str | Path, dataset_dir: str | None = None, dataset_build_id: str | None = None) -> Path:
    root = Path(workspace_root).resolve()
    if dataset_dir:
        return (root / dataset_dir).resolve() if not Path(dataset_dir).is_absolute() else Path(dataset_dir)
    derived_root = root / "data" / "derived"
    if dataset_build_id:
        return derived_root / dataset_build_id
    if not derived_root.exists():
        raise FileNotFoundError(f"No derived dataset root found at {derived_root}")
    candidates = [path for path in derived_root.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No dataset builds found under {derived_root}")
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def load_formatter_metadata(path: str | Path) -> dict:
    return read_json(path)
