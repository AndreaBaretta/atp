from __future__ import annotations

from atp.train.hf_qlora import HFQLoRATrainerBackend

TRAINER_REGISTRY = {
    "hf_qlora": HFQLoRATrainerBackend,
}


def resolve_trainer(name: str):
    if name not in TRAINER_REGISTRY:
        raise KeyError(f"Unknown trainer backend: {name}")
    return TRAINER_REGISTRY[name]()
