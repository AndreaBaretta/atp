from __future__ import annotations

import importlib
import json
import tarfile
from pathlib import Path
from typing import Any

import requests

from atp.config import LeanDojoV2SourceConfig
from atp.normalize import (
    CanonicalProofStep,
    CanonicalTheorem,
    canonicalize_lean_text,
    canonicalize_proof_text,
    collapse_whitespace,
    count_goals,
    hash_canonical_text,
    safe_list,
)
from atp.sources.base import (
    DatasetSource,
    DownloadResult,
    NormalizeResult,
    ReplayReport,
    SourceVersion,
    TraceBackend,
    TraceResult,
)
from atp.storage import copy_path, ensure_dir, read_jsonl, write_json, write_jsonl


def _load_dotted_callable(target: str):
    module_name, _, attr_name = target.rpartition(".")
    if not module_name:
        raise ValueError(f"Invalid dotted callable: {target}")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


class LeanDojoV2TraceBackend(TraceBackend):
    name = "lean_dojo_v2"

    def extract(self, repo_ref: str, output_dir: str | Path, config: LeanDojoV2SourceConfig) -> TraceResult:
        output_path = ensure_dir(output_dir)
        if config.local_fixture_path:
            copy_path(config.local_fixture_path, output_path)
            return TraceResult(
                source_name=self.name,
                output_dir=str(output_path),
                theorem_path=str(output_path / "theorems.jsonl"),
                proof_steps_path=str(output_path / "proof_steps.jsonl"),
                metadata={"mode": "fixture"},
            )
        if config.trace_callable:
            extractor = _load_dotted_callable(config.trace_callable)
            result = extractor(repo_ref, str(output_path), config.model_dump())
            if isinstance(result, dict):
                return TraceResult.model_validate(result)
            if isinstance(result, TraceResult):
                return result
            raise TypeError("trace callable must return dict or TraceResult")
        try:
            importlib.import_module("lean_dojo_v2")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "lean-dojo-v2 is not installed. Install dependencies or provide "
                "`local_fixture_path`/`trace_callable` for local tracing."
            ) from exc
        raise NotImplementedError(
            "Automatic LeanDojo-v2 local tracing requires a project-specific "
            "trace callable because the upstream extraction API may change. "
            "Set `trace_callable` in the source config."
        )

    def replay_sample(self, trace_result: TraceResult, sample_ids: list[str], config: LeanDojoV2SourceConfig) -> ReplayReport:
        if config.replay_callable:
            callback = _load_dotted_callable(config.replay_callable)
            result = callback(trace_result.model_dump(), sample_ids, config.model_dump())
            if isinstance(result, dict):
                return ReplayReport.model_validate(result)
            if isinstance(result, ReplayReport):
                return result
            raise TypeError("replay callable must return dict or ReplayReport")
        theorem_rows = read_jsonl(Path(trace_result.output_dir) / "theorems.jsonl")
        theorem_ids = {row.get("theorem_id") or f"lean:{row.get('repo_commit')}:{row.get('file_path')}:{row.get('decl_name')}" for row in theorem_rows}
        successful = sum(1 for theorem_id in sample_ids if theorem_id in theorem_ids)
        failed = [theorem_id for theorem_id in sample_ids if theorem_id not in theorem_ids]
        return ReplayReport(
            source_name=self.name,
            replayed=len(sample_ids),
            successful=successful,
            failed_ids=failed,
            metadata={"mode": "manifest-membership"},
        )


class LeanDojoV2Source(DatasetSource):
    name = "lean_dojo_v2"

    def __init__(self) -> None:
        self.trace_backend = LeanDojoV2TraceBackend()

    def resolve_version(self, config: LeanDojoV2SourceConfig) -> SourceVersion:
        version = f"{config.repo_commit}-{config.benchmark_split}-{config.extraction_mode}"
        metadata = {
            "repo": config.repo,
            "repo_commit": config.repo_commit,
            "extraction_mode": config.extraction_mode,
            "benchmark_split": config.benchmark_split,
        }
        return SourceVersion(source_name=self.name, version=version, metadata=metadata)

    def download(self, raw_root: str | Path, config: LeanDojoV2SourceConfig) -> DownloadResult:
        version = self.resolve_version(config)
        raw_dir = ensure_dir(Path(raw_root) / self.name / version.version)
        metadata: dict[str, Any] = {"extraction_mode": config.extraction_mode}

        if config.local_fixture_path and config.extraction_mode in {"prebuilt", "dual"}:
            self._ingest_prebuilt_artifact(Path(config.local_fixture_path), raw_dir, config)
            metadata["artifact_source"] = config.local_fixture_path
        elif config.artifact_path and config.extraction_mode in {"prebuilt", "dual"}:
            self._ingest_prebuilt_artifact(Path(config.artifact_path), raw_dir, config)
            metadata["artifact_source"] = config.artifact_path
        elif config.artifact_urls and config.extraction_mode in {"prebuilt", "dual"}:
            downloaded = self._download_prebuilt_artifact(config.artifact_urls[0], raw_dir)
            self._ingest_prebuilt_artifact(downloaded, raw_dir, config)
            metadata["artifact_source"] = config.artifact_urls[0]
        elif config.extraction_mode in {"local_trace", "dual"}:
            trace_result = self.trace_backend.extract(config.repo, raw_dir, config)
            metadata["trace_result"] = trace_result.model_dump()
        else:
            raise FileNotFoundError("No prebuilt artifact path or tracing configuration available.")

        manifest_path = write_json(
            raw_dir / "manifest.json",
            {
                "source_name": self.name,
                "version": version.version,
                "repo": config.repo,
                "repo_commit": config.repo_commit,
                "lean_version": config.lean_version,
                "mathlib_commit": config.mathlib_commit,
                "extraction_mode": config.extraction_mode,
                "benchmark_split": config.benchmark_split,
                "metadata": metadata,
            },
        )
        return DownloadResult(
            source_name=self.name,
            version=version.version,
            raw_dir=str(raw_dir),
            manifest_path=str(manifest_path),
            metadata=metadata,
        )

    def normalize(self, download_result: DownloadResult, normalized_root: str | Path, config: LeanDojoV2SourceConfig) -> NormalizeResult:
        normalized_dir = ensure_dir(Path(normalized_root) / self.name / download_result.version)
        theorem_rows = read_jsonl(Path(download_result.raw_dir) / "theorems.jsonl")
        step_rows = read_jsonl(Path(download_result.raw_dir) / "proof_steps.jsonl")

        theorem_records: list[dict[str, Any]] = []
        proof_step_records: list[dict[str, Any]] = []
        seen_theorem_ids: set[str] = set()

        for theorem_row in theorem_rows:
            theorem_id = theorem_row.get("theorem_id") or self._theorem_id(config.repo_commit, theorem_row.get("file_path"), theorem_row.get("decl_name"))
            seen_theorem_ids.add(theorem_id)
            imports = [str(item) for item in safe_list(theorem_row.get("imports"))]
            proof_raw = theorem_row.get("proof") or theorem_row.get("proof_raw")
            theorem = CanonicalTheorem(
                theorem_id=theorem_id,
                source_name=self.name,
                source_version=download_result.version,
                split=theorem_row.get("split"),
                repo=theorem_row.get("repo") or config.repo,
                repo_commit=theorem_row.get("repo_commit") or config.repo_commit,
                lean_version=theorem_row.get("lean_version") or config.lean_version,
                mathlib_commit=theorem_row.get("mathlib_commit") or config.mathlib_commit,
                file_path=theorem_row.get("file_path"),
                namespace=theorem_row.get("namespace"),
                decl_name=theorem_row.get("decl_name"),
                formal_statement_raw=theorem_row.get("formal_statement") or theorem_row.get("formal_statement_raw") or "",
                formal_statement_canonical=canonicalize_lean_text(
                    theorem_row.get("formal_statement") or theorem_row.get("formal_statement_raw") or ""
                )
                or "",
                proof_raw=proof_raw,
                proof_canonical=canonicalize_proof_text(proof_raw),
                imports=imports,
                has_proof=bool(proof_raw),
                informal_tags=[str(item) for item in safe_list(theorem_row.get("informal_tags"))],
                source_problem_id=theorem_row.get("source_problem_id"),
                proof_replayable=theorem_row.get("proof_replayable"),
            )
            theorem_records.append(theorem.model_dump())

            embedded_steps = theorem_row.get("proof_steps")
            if embedded_steps:
                proof_step_records.extend(self._normalize_steps(theorem_id, embedded_steps))

        if step_rows:
            proof_step_records.extend(self._normalize_steps_from_rows(step_rows, seen_theorem_ids))

        theorem_path = write_jsonl(normalized_dir / "theorems.jsonl", theorem_records)
        proof_steps_path = write_jsonl(normalized_dir / "proof_steps.jsonl", proof_step_records)
        write_json(
            normalized_dir / "manifest.json",
            {
                "source_name": self.name,
                "version": download_result.version,
                "theorem_records": len(theorem_records),
                "proof_step_records": len(proof_step_records),
                "extraction_mode": config.extraction_mode,
            },
        )
        return NormalizeResult(
            source_name=self.name,
            version=download_result.version,
            normalized_dir=str(normalized_dir),
            theorem_records=len(theorem_records),
            proof_step_records=len(proof_step_records),
            theorem_path=str(theorem_path),
            proof_steps_path=str(proof_steps_path),
        )

    @staticmethod
    def _theorem_id(repo_commit: str, file_path: Any, decl_name: Any) -> str:
        return f"lean:{repo_commit}:{file_path}:{decl_name}"

    def _download_prebuilt_artifact(self, url: str, raw_dir: Path) -> Path:
        archive_path = raw_dir / Path(url.split("?")[0]).name
        if archive_path.exists():
            return archive_path
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        with archive_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        return archive_path

    def _ingest_prebuilt_artifact(self, artifact_path: Path, raw_dir: Path, config: LeanDojoV2SourceConfig) -> None:
        if artifact_path.is_dir():
            if self._looks_like_benchmark_root(artifact_path):
                self._materialize_benchmark_dir(artifact_path, raw_dir, config)
            else:
                copy_path(artifact_path, raw_dir)
            return
        if artifact_path.suffixes[-2:] == [".tar", ".gz"] or artifact_path.suffix == ".tgz":
            self._extract_benchmark_archive(artifact_path, raw_dir, config)
            return
        copy_path(artifact_path, raw_dir / artifact_path.name)

    def _extract_benchmark_archive(self, archive_path: Path, raw_dir: Path, config: LeanDojoV2SourceConfig) -> None:
        extracted_root = raw_dir / "extracted"
        if not extracted_root.exists():
            extracted_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(extracted_root)

        benchmark_root = self._find_benchmark_root(extracted_root)
        self._materialize_benchmark_dir(benchmark_root, raw_dir, config)

    def _materialize_benchmark_dir(self, benchmark_root: Path, raw_dir: Path, config: LeanDojoV2SourceConfig) -> None:
        theorem_records: list[dict[str, Any]] = []
        proof_step_records: list[dict[str, Any]] = []
        split_root = benchmark_root / config.benchmark_split
        if not split_root.exists():
            raise FileNotFoundError(f"Benchmark split directory not found: {split_root}")

        for split_name in ("train", "val", "test"):
            split_file = split_root / f"{split_name}.json"
            if not split_file.exists():
                continue
            theorem_rows = json.loads(split_file.read_text(encoding="utf-8"))
            for theorem_row in theorem_rows:
                theorem_id = self._theorem_id(
                    theorem_row.get("commit", config.repo_commit),
                    theorem_row.get("file_path"),
                    theorem_row.get("full_name"),
                )
                theorem_records.append(
                    {
                        "theorem_id": theorem_id,
                        "split": {"train": "train", "val": "valid_in_distribution", "test": "test_hard"}[split_name],
                        "repo": theorem_row.get("url", config.repo),
                        "repo_commit": theorem_row.get("commit", config.repo_commit),
                        "lean_version": config.lean_version,
                        "mathlib_commit": config.mathlib_commit,
                        "file_path": theorem_row.get("file_path"),
                        "namespace": theorem_row.get("full_name"),
                        "decl_name": theorem_row.get("full_name"),
                        "formal_statement": theorem_row.get("full_name"),
                        "proof": "\n".join(
                            tactic_row.get("tactic", "")
                            for tactic_row in theorem_row.get("traced_tactics", [])
                            if tactic_row.get("tactic")
                        )
                        or None,
                        "imports": [],
                        "proof_replayable": True,
                    }
                )
                for step_index, tactic_row in enumerate(theorem_row.get("traced_tactics", [])):
                    annotated = tactic_row.get("annotated_tactic", [None, []])
                    provenance = annotated[1] if isinstance(annotated, list) and len(annotated) > 1 else []
                    proof_step_records.append(
                        {
                            "step_id": hash_canonical_text(theorem_id, str(step_index), tactic_row.get("tactic")),
                            "theorem_id": theorem_id,
                            "step_idx": step_index,
                            "goal_before": tactic_row.get("state_before"),
                            "local_context_before": [],
                            "tactic": tactic_row.get("tactic"),
                            "goal_after": tactic_row.get("state_after"),
                            "error_type": None,
                            "used_premises": [
                                premise.get("full_name")
                                for premise in provenance
                                if isinstance(premise, dict) and premise.get("full_name")
                            ],
                            "retrieved_premises": [
                                premise.get("full_name")
                                for premise in provenance
                                if isinstance(premise, dict) and premise.get("full_name")
                            ],
                            "is_success": tactic_row.get("state_after") != "error",
                        }
                    )

        write_jsonl(raw_dir / "theorems.jsonl", theorem_records)
        write_jsonl(raw_dir / "proof_steps.jsonl", proof_step_records)

    def _find_benchmark_root(self, extracted_root: Path) -> Path:
        candidates = [extracted_root]
        candidates.extend(path for path in extracted_root.iterdir() if path.is_dir())
        for candidate in candidates:
            if self._looks_like_benchmark_root(candidate):
                return candidate
        raise FileNotFoundError(f"Could not locate LeanDojo benchmark root under {extracted_root}")

    @staticmethod
    def _looks_like_benchmark_root(path: Path) -> bool:
        return (path / "random").exists() or (path / "novel_premises").exists()

    def _normalize_steps(self, theorem_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            step = CanonicalProofStep(
                step_id=row.get("step_id") or hash_canonical_text(theorem_id, str(index), row.get("tactic")),
                theorem_id=theorem_id,
                step_idx=int(row.get("step_idx", index)),
                goal_before=collapse_whitespace(row.get("goal_before")),
                local_context_before=row.get("local_context_before"),
                tactic=collapse_whitespace(row.get("tactic")),
                goal_after=collapse_whitespace(row.get("goal_after")),
                error_type=row.get("error_type"),
                used_premises=[str(item) for item in safe_list(row.get("used_premises"))],
                retrieved_premises=[str(item) for item in safe_list(row.get("retrieved_premises"))],
                is_success=bool(row.get("is_success", True)),
            )
            records.append(step.model_dump())
        return records

    def _normalize_steps_from_rows(self, rows: list[dict[str, Any]], theorem_ids: set[str]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            theorem_id = row.get("theorem_id")
            if theorem_id not in theorem_ids and row.get("repo_commit") and row.get("file_path") and row.get("decl_name"):
                theorem_id = self._theorem_id(row["repo_commit"], row["file_path"], row["decl_name"])
            step = CanonicalProofStep(
                step_id=row.get("step_id") or hash_canonical_text(theorem_id, str(index), row.get("tactic")),
                theorem_id=theorem_id,
                step_idx=int(row.get("step_idx", index)),
                goal_before=collapse_whitespace(row.get("goal_before")),
                local_context_before=row.get("local_context_before"),
                tactic=collapse_whitespace(row.get("tactic")),
                goal_after=collapse_whitespace(row.get("goal_after")),
                error_type=row.get("error_type"),
                used_premises=[str(item) for item in safe_list(row.get("used_premises"))],
                retrieved_premises=[str(item) for item in safe_list(row.get("retrieved_premises"))],
                is_success=bool(row.get("is_success", True)),
            )
            records.append(step.model_dump())
        return records
