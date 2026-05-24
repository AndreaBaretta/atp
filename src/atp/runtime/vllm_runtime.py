from __future__ import annotations

import itertools

from atp.core.interfaces import GenerationCandidate, InferenceRuntime
from atp.core.specs import ModelSpec, RuntimeConfig


class VllmInferenceRuntime(InferenceRuntime):
    def __init__(self, model_spec: ModelSpec, runtime_config: RuntimeConfig) -> None:
        self.model_spec = model_spec
        self.runtime_config = runtime_config
        self._mock_cursor = itertools.count()
        self._engine = None
        if not runtime_config.allow_mock:
            try:
                from vllm import LLM, SamplingParams
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("vLLM is unavailable; set runtime.allow_mock=true for tests or install the inference extra.") from exc
            self._llm_cls = LLM
            self._sampling_cls = SamplingParams
            self._engine = LLM(model=model_spec.name_or_path)

    @property
    def supports_online_updates(self) -> bool:
        return False

    def generate(self, prompts: list[str], top_k: int = 1) -> list[list[GenerationCandidate]]:
        if self.runtime_config.allow_mock:
            mock = self.runtime_config.mock_responses or ["trivial"]
            return [
                [GenerationCandidate(text=mock[(next(self._mock_cursor) + offset) % len(mock)], score=float(-offset)) for offset in range(top_k)]
                for _ in prompts
            ]
        sampling = self._sampling_cls(n=top_k, max_tokens=self.runtime_config.max_new_tokens)
        outputs = self._engine.generate(prompts, sampling)
        return [
            [GenerationCandidate(text=item.text, score=float(item.cumulative_logprob or 0.0)) for item in output.outputs]
            for output in outputs
        ]

    def score(self, prompts: list[str], completions: list[str]) -> list[float]:
        if self.runtime_config.allow_mock:
            base = {text: -float(index) for index, text in enumerate(self.runtime_config.mock_responses or ["trivial"])}
            return [base.get(completion, -100.0) for completion in completions]
        raise NotImplementedError("Scoring is not yet implemented for the vLLM runtime.")
