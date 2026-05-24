from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from atp.core.interfaces import EvalSummary, TrainerArtifacts, TrainerBackend, TrainingExample
from atp.core.prompting import PromptFormatter
from atp.core.specs import ModelSpec, PretrainingExperimentConfig
from atp.logging.run_logger import TrainingRunLogger
from atp.storage import ensure_dir, write_json
from atp.train.toy import build_toy_model

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception:  # pragma: no cover - import is capability-gated at runtime
    LoraConfig = None
    PeftModel = None
    get_peft_model = None


@dataclass
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


class HFQIoError(RuntimeError):
    pass


class HFQLoRATrainerBackend(TrainerBackend):
    name = "hf_qlora"

    def train_sft(self, experiment: PretrainingExperimentConfig, train_examples: list[TrainingExample], valid_examples: list[TrainingExample]) -> TrainerArtifacts:
        random.seed(experiment.trainer.seed)
        torch.manual_seed(experiment.trainer.seed)
        run_id = hashlib.sha256(
            f"{experiment.run_name}:{experiment.model.name_or_path}:{len(train_examples)}:{experiment.trainer.seed}".encode("utf-8")
        ).hexdigest()[:16]
        run_dir = ensure_dir(Path(experiment.trainer.output_root) / run_id)
        formatter = PromptFormatter(experiment.model.prompt_template)
        model, tokenizer = self._load_model_and_tokenizer(experiment.model, experiment)
        logger = TrainingRunLogger(experiment.logging, run_dir)

        train_batches = self._build_dataloader(train_examples, tokenizer, formatter, experiment.model.max_length, experiment.trainer.batch_size)
        valid_batches = self._build_dataloader(valid_examples, tokenizer, formatter, experiment.model.max_length, experiment.trainer.batch_size)

        optimizer = AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=experiment.trainer.learning_rate)
        model.train()
        global_step = 0
        completed_steps = 0
        for epoch in range(experiment.trainer.num_epochs):
            optimizer.zero_grad()
            for batch_index, batch in enumerate(train_batches):
                batch = {key: value.to(model.device) for key, value in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss / experiment.trainer.gradient_accumulation_steps
                loss.backward()
                global_step += 1
                if global_step % experiment.trainer.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    completed_steps += 1
                    logger.log_metrics(completed_steps, {"train_loss": float(loss.item() * experiment.trainer.gradient_accumulation_steps), "epoch": float(epoch)})
                    if experiment.trainer.max_steps and completed_steps >= experiment.trainer.max_steps:
                        break
            if experiment.trainer.max_steps and completed_steps >= experiment.trainer.max_steps:
                break

        valid_loss = self._evaluate_loss(model, valid_batches) if valid_batches else float("nan")
        adapter_dir = ensure_dir(run_dir / "adapter")
        tokenizer_dir = ensure_dir(run_dir / "tokenizer")
        merged_model_dir = ensure_dir(run_dir / "merged_model") if experiment.trainer.save_merged_model else None
        formatter_metadata_path = formatter.save_metadata(run_dir / "formatter_metadata.json")
        tokenizer.save_pretrained(tokenizer_dir)
        self._save_model_artifacts(model, adapter_dir, merged_model_dir)

        summary = {
            "backend": self.name,
            "run_id": run_id,
            "train_examples": len(train_examples),
            "valid_examples": len(valid_examples),
            "valid_loss": valid_loss,
            "adapter_method": experiment.trainer.adapter_method,
        }
        metrics_path, summary_path = logger.finalize(summary)
        manifest_path = write_json(
            run_dir / "manifest.json",
            {
                "model": experiment.model.model_dump(mode="json"),
                "trainer": experiment.trainer.model_dump(mode="json"),
                "summary": summary,
            },
        )
        return TrainerArtifacts(
            run_dir=str(run_dir),
            adapter_dir=str(adapter_dir),
            merged_model_dir=str(merged_model_dir) if merged_model_dir else None,
            tokenizer_dir=str(tokenizer_dir),
            formatter_metadata_path=str(formatter_metadata_path),
            metrics_path=str(metrics_path),
            manifest_path=str(manifest_path),
        )

    def export_adapter(self, artifacts: TrainerArtifacts) -> str | None:
        return artifacts.adapter_dir

    def _load_model_and_tokenizer(self, spec: ModelSpec, experiment: PretrainingExperimentConfig):
        if spec.quantization == "4bit" and not torch.cuda.is_available():
            raise HFQIoError("4-bit quantization requires CUDA in the current implementation.")
        if spec.family == "toy" or spec.name_or_path == "toy-gpt2":
            model, tokenizer = build_toy_model(max_length=spec.max_length)
        else:
            tokenizer = AutoTokenizer.from_pretrained(spec.tokenizer_name_or_path or spec.name_or_path, local_files_only=spec.local_files_only)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model_kwargs = {}
            if spec.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                model_kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(spec.name_or_path, local_files_only=spec.local_files_only, **model_kwargs)
        model = self._apply_lora(model, experiment)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        return model, tokenizer

    def _apply_lora(self, model, experiment: PretrainingExperimentConfig):
        if get_peft_model is None:
            raise HFQIoError("peft is required for the HF/QLoRA backend.")
        lora_config = LoraConfig(
            r=experiment.trainer.lora_r,
            lora_alpha=experiment.trainer.lora_alpha,
            target_modules=experiment.trainer.target_modules,
            lora_dropout=experiment.trainer.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        return get_peft_model(model, lora_config)

    def _build_dataloader(
        self,
        examples: list[TrainingExample],
        tokenizer,
        formatter: PromptFormatter,
        max_length: int,
        batch_size: int,
    ) -> list[dict[str, torch.Tensor]]:
        if not examples:
            return []
        encoded = [self._encode_example(example, tokenizer, formatter, max_length) for example in examples]
        batches: list[dict[str, torch.Tensor]] = []
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_len = max(len(item.input_ids) for item in chunk)
            input_ids = []
            attention_mask = []
            labels = []
            for item in chunk:
                pad_length = max_len - len(item.input_ids)
                input_ids.append(item.input_ids + [tokenizer.pad_token_id] * pad_length)
                attention_mask.append(item.attention_mask + [0] * pad_length)
                labels.append(item.labels + [-100] * pad_length)
            batches.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
        return batches

    def _encode_example(self, example: TrainingExample, tokenizer, formatter: PromptFormatter, max_length: int) -> EncodedExample:
        prompt, target = formatter.format_pair(example)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        input_ids = tokenizer.build_inputs_with_special_tokens(prompt_ids + target_ids)[:max_length]
        prompt_with_special = tokenizer.build_inputs_with_special_tokens(prompt_ids)[:max_length]
        prompt_length = min(len(prompt_with_special), len(input_ids))
        labels = [-100] * prompt_length + input_ids[prompt_length:]
        labels = labels[: len(input_ids)]
        attention_mask = [1] * len(input_ids)
        return EncodedExample(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def _evaluate_loss(self, model, batches: list[dict[str, torch.Tensor]]) -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in batches:
                batch = {key: value.to(model.device) for key, value in batch.items()}
                outputs = model(**batch)
                losses.append(float(outputs.loss.item()))
        model.train()
        return float(sum(losses) / len(losses)) if losses else float("nan")

    def _save_model_artifacts(self, model, adapter_dir: Path, merged_model_dir: Path | None) -> None:
        model.save_pretrained(adapter_dir)
        if merged_model_dir is not None and hasattr(model, "merge_and_unload"):
            merged = model.merge_and_unload()
            ensure_dir(merged_model_dir)
            merged.config.save_pretrained(merged_model_dir)
            torch.save(merged.state_dict(), merged_model_dir / "pytorch_model.bin")
