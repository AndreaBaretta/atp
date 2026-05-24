from __future__ import annotations

from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from atp.core.interfaces import EvalSummary, OfflineEvaluator, TrainerArtifacts, TrainingExample
from atp.core.prompting import PromptFormatter
from atp.core.specs import PretrainingExperimentConfig
from atp.train.hf_qlora import HFQLoRATrainerBackend
from atp.train.toy import build_toy_model


class LossOfflineEvaluator(OfflineEvaluator):
    def evaluate(self, experiment: PretrainingExperimentConfig, artifacts: TrainerArtifacts, examples: list[TrainingExample], split: str) -> EvalSummary:
        backend = HFQLoRATrainerBackend()
        formatter = PromptFormatter(experiment.model.prompt_template)
        if experiment.model.family == "toy" or experiment.model.name_or_path == "toy-gpt2":
            model, tokenizer = build_toy_model(max_length=experiment.model.max_length)
            model.load_state_dict(AutoModelForCausalLM.from_pretrained(artifacts.merged_model_dir).state_dict())
        else:
            model = AutoModelForCausalLM.from_pretrained(artifacts.merged_model_dir or artifacts.adapter_dir)
            tokenizer = AutoTokenizer.from_pretrained(artifacts.tokenizer_dir or experiment.model.tokenizer_name_or_path or experiment.model.name_or_path)
        batches = backend._build_dataloader(examples, tokenizer, formatter, experiment.model.max_length, experiment.trainer.batch_size)
        loss = backend._evaluate_loss(model, batches) if batches else float("nan")
        return EvalSummary(split=split, metrics={"loss": loss})
