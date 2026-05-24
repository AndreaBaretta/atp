from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class SourceConfig(BaseModel):
    name: str
    type: str
    enabled: bool = True
    requires_replay: bool = False
    local_fixture_path: str | None = None


class LeanWorkbookSourceConfig(SourceConfig):
    type: Literal["lean_workbook"] = "lean_workbook"
    dataset_name: str = "internlm/Lean-Workbook"
    dataset_config_name: str | None = None
    revision: str = "main"
    source_splits: list[str] = Field(default_factory=lambda: ["train"])
    data_files: list[str] | None = None
    use_local_files_only: bool = False


class LeanDojoV2SourceConfig(SourceConfig):
    type: Literal["lean_dojo_v2"] = "lean_dojo_v2"
    extraction_mode: Literal["prebuilt", "local_trace", "dual"] = "dual"
    repo: str = "leanprover-community/mathlib4"
    repo_commit: str = "unknown"
    lean_version: str = "unknown"
    mathlib_commit: str = "unknown"
    benchmark_split: Literal["random", "novel_premises"] = "random"
    artifact_path: str | None = None
    artifact_urls: list[str] = Field(default_factory=list)
    local_repo_path: str | None = None
    trace_callable: str | None = None
    replay_callable: str | None = None


class StorageConfig(BaseModel):
    raw_root: str = "data/raw"
    normalized_root: str = "data/normalized"
    derived_root: str = "data/derived"


class CleanConfig(BaseModel):
    drop_missing_required: bool = True
    collapse_whitespace: bool = True


class SplitConfig(BaseModel):
    train_fraction: float = 0.8
    valid_fraction: float = 0.1
    test_fraction: float = 0.1
    preserve_source_splits: bool = True

    @model_validator(mode="after")
    def validate_sum(self) -> "SplitConfig":
        total = self.train_fraction + self.valid_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1.0")
        return self


class AnnotateWeights(BaseModel):
    proof_length: float = 0.30
    premise_dependency: float = 0.20
    tactic_rarity: float = 0.15
    goal_context_complexity: float = 0.15
    statement_proof_length: float = 0.10
    nl_formal_gap: float = 0.10


class AnnotateConfig(BaseModel):
    weights: AnnotateWeights = Field(default_factory=AnnotateWeights)
    domain_rules: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "algebra": ["ring", "group", "algebra", "monoid"],
            "analysis": ["topology", "measure", "continuous", "limit"],
            "geometry": ["angle", "triangle", "convex"],
            "logic": ["forall", "exists", "iff", "imp"],
            "number_theory": ["nat", "int", "prime", "gcd"],
            "inequalities": ["linarith", "nlinarith", "positivity", "am_gm"],
        }
    )


class RuntimePaths(BaseModel):
    conf_root: str = "conf"


class BuildConfig(BaseModel):
    project_name: str = "atp"
    runtime: RuntimePaths = Field(default_factory=RuntimePaths)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    clean: CleanConfig = Field(default_factory=CleanConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    annotate: AnnotateConfig = Field(default_factory=AnnotateConfig)
    sources: list[LeanWorkbookSourceConfig | LeanDojoV2SourceConfig]

    def enabled_sources(self) -> list[SourceConfig]:
        return [source for source in self.sources if source.enabled]

    def storage_paths(self, root: str | Path = ".") -> dict[str, Path]:
        root_path = Path(root)
        return {
            "raw_root": root_path / self.storage.raw_root,
            "normalized_root": root_path / self.storage.normalized_root,
            "derived_root": root_path / self.storage.derived_root,
        }


def build_config_from_mapping(data: dict[str, Any]) -> BuildConfig:
    normalized_sources: list[dict[str, Any]] = []
    for source in data.get("sources", []):
        normalized_sources.append(dict(source))
    payload = dict(data)
    payload["sources"] = normalized_sources
    return BuildConfig.model_validate(payload)
