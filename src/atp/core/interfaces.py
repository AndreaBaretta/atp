from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from atp.core.specs import ModelSpec, TaskType


class TrainingExample(BaseModel):
    example_id: str
    theorem_id: str
    task_type: TaskType
    split: str
    source_name: str
    difficulty: float | None = None
    prompt_fields: dict[str, Any] = Field(default_factory=dict)
    target_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ViewManifest(BaseModel):
    task_type: TaskType
    path: str
    count: int
    split_counts: dict[str, int] = Field(default_factory=dict)


class TrainerArtifacts(BaseModel):
    run_dir: str
    adapter_dir: str | None = None
    merged_model_dir: str | None = None
    tokenizer_dir: str | None = None
    formatter_metadata_path: str | None = None
    metrics_path: str | None = None
    manifest_path: str | None = None


class EvalSummary(BaseModel):
    split: str
    metrics: dict[str, float]


class GenerationCandidate(BaseModel):
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class TheoremSession(BaseModel):
    theorem_id: str
    state: Any
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    theorem_id: str
    solved: bool
    best_actions: list[str] = Field(default_factory=list)
    expansions: int = 0
    unique_states: int = 0
    max_depth: int = 0
    reward_total: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrajectoryBundle(BaseModel):
    attempts_path: str
    events_path: str
    updates_path: str | None = None
    export_path: str | None = None


class TaskViewBuilder(ABC):
    @abstractmethod
    def build_all(self, dataset_dir: str, output_dir: str) -> list[ViewManifest]:
        raise NotImplementedError


class CurriculumSampler(ABC):
    @abstractmethod
    def materialize_epoch(self, examples: list[TrainingExample], epoch_index: int, num_epochs: int) -> list[TrainingExample]:
        raise NotImplementedError


class TrainerBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def train_sft(self, experiment: Any, train_examples: list[TrainingExample], valid_examples: list[TrainingExample]) -> TrainerArtifacts:
        raise NotImplementedError

    @abstractmethod
    def export_adapter(self, artifacts: TrainerArtifacts) -> str | None:
        raise NotImplementedError


class OfflineEvaluator(ABC):
    @abstractmethod
    def evaluate(self, experiment: Any, artifacts: TrainerArtifacts, examples: list[TrainingExample], split: str) -> EvalSummary:
        raise NotImplementedError


class InferenceRuntime(ABC):
    @property
    @abstractmethod
    def supports_online_updates(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def generate(self, prompts: list[str], top_k: int = 1) -> list[list[GenerationCandidate]]:
        raise NotImplementedError

    @abstractmethod
    def score(self, prompts: list[str], completions: list[str]) -> list[float]:
        raise NotImplementedError


class AdaptationSession(ABC):
    @abstractmethod
    def generate(self, prompts: list[str], top_k: int = 1) -> list[list[GenerationCandidate]]:
        raise NotImplementedError

    @abstractmethod
    def score(self, prompts: list[str], completions: list[str]) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def apply_online_update(self, prompts: list[str], completions: list[str], rewards: list[float]) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError


class ProofEnv(ABC):
    @abstractmethod
    def load_theorem(self, theorem_id: str) -> TheoremSession:
        raise NotImplementedError

    @abstractmethod
    def serialize_state(self, session: TheoremSession) -> str:
        raise NotImplementedError

    @abstractmethod
    def available_metadata(self, session: TheoremSession) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def apply_action(self, session: TheoremSession, action: str) -> tuple[TheoremSession, float, bool, dict[str, Any]]:
        raise NotImplementedError


class SearchAlgorithm(ABC):
    @abstractmethod
    def run(
        self,
        theorem_id: str,
        env: ProofEnv,
        runtime: InferenceRuntime | AdaptationSession,
        event_callback: Any | None = None,
    ) -> SearchResult:
        raise NotImplementedError


class TrajectoryStore(ABC):
    @abstractmethod
    def log_event(self, payload: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def log_update(self, payload: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def finalize(self, attempt_payload: dict[str, Any]) -> TrajectoryBundle:
        raise NotImplementedError
