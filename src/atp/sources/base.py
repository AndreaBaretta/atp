from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SourceVersion(BaseModel):
    source_name: str
    version: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DownloadResult(BaseModel):
    source_name: str
    version: str
    raw_dir: str
    manifest_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizeResult(BaseModel):
    source_name: str
    version: str
    normalized_dir: str
    theorem_records: int = 0
    proof_step_records: int = 0
    theorem_path: str | None = None
    proof_steps_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceResult(BaseModel):
    source_name: str
    output_dir: str
    theorem_path: str | None = None
    proof_steps_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReplayReport(BaseModel):
    source_name: str
    replayed: int
    successful: int
    failed_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetSource(ABC):
    name: str

    @abstractmethod
    def resolve_version(self, config: Any) -> SourceVersion:
        raise NotImplementedError

    @abstractmethod
    def download(self, raw_root: str | Path, config: Any) -> DownloadResult:
        raise NotImplementedError

    @abstractmethod
    def normalize(self, download_result: DownloadResult, normalized_root: str | Path, config: Any) -> NormalizeResult:
        raise NotImplementedError


class TraceBackend(ABC):
    name: str

    @abstractmethod
    def extract(self, repo_ref: str, output_dir: str | Path, config: Any) -> TraceResult:
        raise NotImplementedError

    @abstractmethod
    def replay_sample(self, trace_result: TraceResult, sample_ids: list[str], config: Any) -> ReplayReport:
        raise NotImplementedError
