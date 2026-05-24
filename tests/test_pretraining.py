from pathlib import Path

import pytest

from atp.pretraining import eval_offline, prepare_views, train_sft
from atp.train.hf_qlora import HFQIoError, HFQLoRATrainerBackend


def test_prepare_views_from_parquet(tiny_pretrain_experiment) -> None:
    view_dir, manifests = prepare_views(tiny_pretrain_experiment)
    assert view_dir.exists()
    assert len(manifests) == 5


def test_hf_backend_capability_gates_4bit_on_cpu(tiny_pretrain_experiment, monkeypatch) -> None:
    experiment = tiny_pretrain_experiment.model_copy(deep=True)
    experiment.model.quantization = "4bit"
    backend = HFQLoRATrainerBackend()
    monkeypatch.setattr("atp.train.hf_qlora.torch.cuda.is_available", lambda: False)
    with pytest.raises(HFQIoError):
        backend._load_model_and_tokenizer(experiment.model, experiment)


@pytest.mark.integration
def test_toy_hf_lora_smoke_train_and_eval(tiny_pretrain_experiment) -> None:
    view_dir, _ = prepare_views(tiny_pretrain_experiment)
    artifacts = train_sft(tiny_pretrain_experiment, view_dir=view_dir)
    assert Path(artifacts.run_dir).exists()
    assert Path(artifacts.adapter_dir).exists()
    assert Path(artifacts.tokenizer_dir).exists()
    assert Path(artifacts.metrics_path).exists()
    summary = eval_offline(tiny_pretrain_experiment, artifacts, view_dir=view_dir)
    assert "loss" in summary.metrics
