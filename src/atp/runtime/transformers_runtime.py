from __future__ import annotations

import itertools
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atp.core.interfaces import GenerationCandidate, InferenceRuntime
from atp.core.specs import InferenceExperimentConfig, ModelSpec, RuntimeConfig
from atp.train.toy import build_toy_model

try:
    from peft import PeftModel
except Exception:  # pragma: no cover
    PeftModel = None


class TransformersInferenceRuntime(InferenceRuntime):
    def __init__(self, model_spec: ModelSpec, runtime_config: RuntimeConfig) -> None:
        self.model_spec = model_spec
        self.runtime_config = runtime_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._mock_cursor = itertools.count()
        self.model = None
        self.tokenizer = None
        if not runtime_config.allow_mock:
            self.model, self.tokenizer = self._load_model_and_tokenizer()

    @property
    def supports_online_updates(self) -> bool:
        return bool(self.model_spec.mutable_adapters)

    def _load_model_and_tokenizer(self):
        if self.model_spec.family == "toy" or self.model_spec.name_or_path == "toy-gpt2":
            model, tokenizer = build_toy_model(max_length=self.model_spec.max_length)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_spec.tokenizer_name_or_path or self.model_spec.name_or_path,
                local_files_only=self.model_spec.local_files_only,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                self.model_spec.name_or_path,
                local_files_only=self.model_spec.local_files_only,
            )
        adapter_path = self.runtime_config.adapter_path or self.model_spec.pretrained_adapter_path
        if adapter_path and PeftModel is not None:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        model.to(self.device)
        model.eval()
        return model, tokenizer

    def generate(self, prompts: list[str], top_k: int = 1) -> list[list[GenerationCandidate]]:
        if self.runtime_config.allow_mock:
            mock = self.runtime_config.mock_responses or ["trivial"]
            outputs: list[list[GenerationCandidate]] = []
            for _prompt in prompts:
                outputs.append(
                    [
                        GenerationCandidate(text=mock[(next(self._mock_cursor) + offset) % len(mock)], score=float(-offset))
                        for offset in range(top_k)
                    ]
                )
            return outputs
        outputs = self.model.generate(
            **self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device),
            max_new_tokens=self.runtime_config.max_new_tokens,
            num_beams=max(top_k, 1),
            num_return_sequences=top_k,
            return_dict_in_generate=True,
            output_scores=True,
        )
        decoded = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
        result: list[list[GenerationCandidate]] = []
        for index in range(0, len(decoded), top_k):
            batch: list[GenerationCandidate] = []
            for offset in range(top_k):
                text = decoded[index + offset]
                batch.append(GenerationCandidate(text=text[len(prompts[index // top_k]) :].strip(), score=float(-offset)))
            result.append(batch)
        return result

    def score(self, prompts: list[str], completions: list[str]) -> list[float]:
        if self.runtime_config.allow_mock:
            base = {text: -float(index) for index, text in enumerate(self.runtime_config.mock_responses or ["trivial"])}
            return [base.get(completion, -100.0) for completion in completions]
        scores: list[float] = []
        for prompt, completion in zip(prompts, completions, strict=False):
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = self.tokenizer.encode(completion, add_special_tokens=False)
            input_ids = torch.tensor([self.tokenizer.build_inputs_with_special_tokens(prompt_ids + target_ids)], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=input_ids).logits[0]
            start = len(self.tokenizer.build_inputs_with_special_tokens(prompt_ids))
            total = 0.0
            count = 0
            for index in range(start, len(input_ids[0])):
                token_id = int(input_ids[0][index].item())
                total += float(torch.log_softmax(logits[index - 1], dim=-1)[token_id].item())
                count += 1
            scores.append(total / max(count, 1))
        return scores
