from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import load_dataset

from atp.config import LeanWorkbookSourceConfig
from atp.normalize import (
    CanonicalTheorem,
    canonicalize_lean_text,
    canonicalize_proof_text,
    collapse_whitespace,
)
from atp.sources.base import DatasetSource, DownloadResult, NormalizeResult, SourceVersion
from atp.storage import copy_path, ensure_dir, read_jsonl, sha256_file, write_json, write_jsonl

NL_KEYS = ["nl_statement", "natural_language_statement", "informal_statement", "question", "problem"]
NL_PROOF_KEYS = ["nl_proof", "informal_proof", "solution", "explanation"]
FORMAL_KEYS = ["formal_statement", "lean_statement", "statement", "formal_problem"]
PROOF_KEYS = ["formal_proof", "lean_proof", "proof", "completion"]
ID_KEYS = ["source_problem_id", "problem_id", "id"]


def _first_present(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


class LeanWorkbookSource(DatasetSource):
    name = "lean_workbook"

    def resolve_version(self, config: LeanWorkbookSourceConfig) -> SourceVersion:
        if config.local_fixture_path:
            fixture = Path(config.local_fixture_path)
            version = f"local-{fixture.name}"
            if fixture.is_file():
                version = f"{version}-{sha256_file(fixture)[:8]}"
            return SourceVersion(source_name=self.name, version=version, metadata={"fixture": str(fixture)})
        version = f"{config.dataset_name.replace('/', '_')}@{config.revision}"
        return SourceVersion(source_name=self.name, version=version, metadata={"revision": config.revision})

    def download(self, raw_root: str | Path, config: LeanWorkbookSourceConfig) -> DownloadResult:
        version = self.resolve_version(config)
        raw_dir = ensure_dir(Path(raw_root) / self.name / version.version)
        data_files: list[str] = []
        if config.local_fixture_path:
            fixture = Path(config.local_fixture_path)
            if fixture.is_dir():
                for child in fixture.iterdir():
                    target = raw_dir / child.name
                    copy_path(child, target)
                    if child.suffix == ".jsonl":
                        data_files.append(str(target))
            else:
                target = raw_dir / fixture.name
                copy_path(fixture, target)
                data_files.append(str(target))
        else:
            dataset = load_dataset(
                config.dataset_name,
                config.dataset_config_name,
                revision=config.revision,
                data_files=config.data_files,
                split=None,
                streaming=False,
            )
            split_map = dataset if isinstance(dataset, dict) else {"train": dataset}
            for split_name, split_data in split_map.items():
                target = raw_dir / f"{split_name}.jsonl"
                records = [dict(example) | {"source_split": split_name} for example in split_data]
                write_jsonl(target, records)
                data_files.append(str(target))

        manifest_path = write_json(
            raw_dir / "manifest.json",
            {
                "source_name": self.name,
                "version": version.version,
                "dataset_name": config.dataset_name,
                "downloaded_files": sorted(data_files),
            },
        )
        return DownloadResult(
            source_name=self.name,
            version=version.version,
            raw_dir=str(raw_dir),
            manifest_path=str(manifest_path),
            metadata={"downloaded_files": sorted(data_files)},
        )

    def normalize(self, download_result: DownloadResult, normalized_root: str | Path, config: LeanWorkbookSourceConfig) -> NormalizeResult:
        normalized_dir = ensure_dir(Path(normalized_root) / self.name / download_result.version)
        theorem_records: list[dict[str, Any]] = []
        for raw_file in sorted(Path(download_result.raw_dir).glob("*.jsonl")):
            source_split = raw_file.stem
            for row_index, row in enumerate(read_jsonl(raw_file)):
                row_source_split = row.get("source_split") or source_split
                problem_id = str(_first_present(row, ID_KEYS, f"{row_source_split}-{row_index}"))
                nl_statement = collapse_whitespace(_first_present(row, NL_KEYS))
                formal_statement_raw = _first_present(row, FORMAL_KEYS, "")
                proof_raw = _first_present(row, PROOF_KEYS)
                theorem = CanonicalTheorem(
                    theorem_id=f"workbook:{row_source_split}:{problem_id}",
                    source_name=self.name,
                    source_version=download_result.version,
                    split=row_source_split,
                    repo="internlm/Lean-Workbook",
                    repo_commit=config.revision,
                    lean_version=None,
                    mathlib_commit=None,
                    file_path=None,
                    namespace="LeanWorkbook",
                    decl_name=problem_id,
                    formal_statement_raw=formal_statement_raw,
                    formal_statement_canonical=canonicalize_lean_text(formal_statement_raw) or "",
                    proof_raw=proof_raw,
                    proof_canonical=canonicalize_proof_text(proof_raw),
                    imports=[],
                    has_proof=bool(proof_raw),
                    nl_statement=nl_statement,
                    nl_proof=collapse_whitespace(_first_present(row, NL_PROOF_KEYS)),
                    informal_tags=[str(tag) for tag in row.get("tags", [])] if isinstance(row.get("tags"), list) else [],
                    source_problem_id=problem_id,
                )
                theorem_records.append(theorem.model_dump())

        theorem_path = write_jsonl(normalized_dir / "theorems.jsonl", theorem_records)
        proof_steps_path = write_jsonl(normalized_dir / "proof_steps.jsonl", [])
        write_json(
            normalized_dir / "manifest.json",
            {
                "source_name": self.name,
                "version": download_result.version,
                "theorem_records": len(theorem_records),
                "proof_step_records": 0,
            },
        )
        return NormalizeResult(
            source_name=self.name,
            version=download_result.version,
            normalized_dir=str(normalized_dir),
            theorem_records=len(theorem_records),
            proof_step_records=0,
            theorem_path=str(theorem_path),
            proof_steps_path=str(proof_steps_path),
        )
