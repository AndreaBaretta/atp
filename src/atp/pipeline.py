from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from atp.annotate import CurriculumAnnotator, annotation_summary
from atp.clean import DeterministicSplitStrategy, clean_and_deduplicate
from atp.config import BuildConfig, build_config_from_mapping
from atp.normalize import ATTEMPT_COLUMNS
from atp.sources import SOURCE_REGISTRY
from atp.storage import (
    CanonicalWriter,
    build_dataset_id,
    build_duckdb_catalog,
    ensure_dir,
    initialize_manifest,
    read_json,
    read_jsonl,
    update_manifest,
    write_json,
)


def load_build_config(config_name: str = "experiment/data_build_v1", conf_root: str | Path = "conf") -> BuildConfig:
    conf_path = Path(conf_root).resolve()
    with initialize_config_dir(config_dir=str(conf_path), version_base=None):
        cfg = compose(config_name=config_name)
    payload = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(payload, dict):
        raise TypeError("Expected mapping configuration from Hydra.")
    if "sources" not in payload and len(payload) == 1:
        only_value = next(iter(payload.values()))
        if isinstance(only_value, dict) and "sources" in only_value:
            payload = only_value
    return build_config_from_mapping(payload)


def build_context(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Path | str]:
    paths = config.storage_paths(workspace_root)
    config_payload = config.model_dump(mode="json")
    dataset_build_id = build_dataset_id(config_payload)
    derived_dir = ensure_dir(Path(paths["derived_root"]) / dataset_build_id)
    manifest_path = derived_dir / "manifest.json"
    if not manifest_path.exists():
        write_json(manifest_path, initialize_manifest(dataset_build_id, config_payload))
    return {
        **paths,
        "dataset_build_id": dataset_build_id,
        "derived_dir": derived_dir,
        "manifest_path": manifest_path,
        "theorems_path": derived_dir / "theorems.parquet",
        "proof_steps_path": derived_dir / "proof_steps.parquet",
        "attempts_path": derived_dir / "attempts.parquet",
        "duplicates_path": derived_dir / "duplicates.parquet",
        "catalog_path": derived_dir / "catalog.duckdb",
        "annotation_summary_path": derived_dir / "annotation_summary.json",
    }


def _source_instance(source_type: str):
    cls = SOURCE_REGISTRY[source_type]
    return cls()


def stage_download(config: BuildConfig, workspace_root: str | Path = ".") -> list[dict[str, Any]]:
    context = build_context(config, workspace_root)
    results = []
    source_manifests: dict[str, Any] = {}
    for source_config in config.enabled_sources():
        source = _source_instance(source_config.type)
        result = source.download(context["raw_root"], source_config)
        payload = result.model_dump()
        results.append(payload)
        source_manifests[source_config.name] = payload
    update_manifest(context["manifest_path"], {"sources": source_manifests, "stages": {"download": {"completed": True}}})
    return results


def stage_normalize(config: BuildConfig, workspace_root: str | Path = ".") -> list[dict[str, Any]]:
    context = build_context(config, workspace_root)
    manifest = read_json(context["manifest_path"])
    results = []
    normalized_manifests: dict[str, Any] = manifest.get("sources", {})
    for source_config in config.enabled_sources():
        source = _source_instance(source_config.type)
        download_result = normalized_manifests.get(source_config.name)
        if not download_result:
            raise RuntimeError(f"Source {source_config.name} has not been downloaded yet.")
        normalize_result = source.normalize(type("DownloadProxy", (), download_result)(), context["normalized_root"], source_config)
        payload = normalize_result.model_dump()
        normalized_manifests[source_config.name]["normalize"] = payload
        results.append(payload)
    update_manifest(context["manifest_path"], {"sources": normalized_manifests, "stages": {"normalize": {"completed": True}}})
    return results


def stage_merge(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Any]:
    context = build_context(config, workspace_root)
    manifest = read_json(context["manifest_path"])
    theorem_records: list[dict[str, Any]] = []
    proof_step_records: list[dict[str, Any]] = []
    source_counts: dict[str, dict[str, int]] = {}
    for source_config in config.enabled_sources():
        normalized_result = manifest["sources"][source_config.name]["normalize"]
        theorem_rows = read_jsonl(normalized_result["theorem_path"])
        proof_step_rows = read_jsonl(normalized_result["proof_steps_path"])
        theorem_records.extend(theorem_rows)
        proof_step_records.extend(proof_step_rows)
        source_counts[source_config.name] = {"theorems": len(theorem_rows), "proof_steps": len(proof_step_rows)}

    writer = CanonicalWriter()
    writer.write_theorems(theorem_records, context["theorems_path"])
    writer.write_proof_steps(proof_step_records, context["proof_steps_path"])
    writer.write_attempts([], context["attempts_path"])
    writer.write_theorems([], context["duplicates_path"])
    update_manifest(
        context["manifest_path"],
        {"stages": {"merge": {"completed": True, "source_counts": source_counts}}},
    )
    return {"source_counts": source_counts}


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    if frame.columns.has_duplicates:
        frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    return frame


def stage_clean(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Any]:
    context = build_context(config, workspace_root)
    theorems_df = _read_parquet(context["theorems_path"])
    proof_steps_df = _read_parquet(context["proof_steps_path"])
    cleaned_theorems, cleaned_steps, duplicates = clean_and_deduplicate(theorems_df, proof_steps_df, config.clean)
    writer = CanonicalWriter()
    writer.write_theorems(cleaned_theorems.to_dict(orient="records"), context["theorems_path"])
    writer.write_proof_steps(cleaned_steps.to_dict(orient="records"), context["proof_steps_path"])
    writer.write_theorems(duplicates.to_dict(orient="records"), context["duplicates_path"])
    update_manifest(
        context["manifest_path"],
        {
            "stages": {
                "clean": {
                    "completed": True,
                    "theorems_after_clean": int(len(cleaned_theorems)),
                    "duplicates": int(len(duplicates)),
                }
            }
        },
    )
    return {"theorems_after_clean": int(len(cleaned_theorems)), "duplicates": int(len(duplicates))}


def stage_split(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Any]:
    context = build_context(config, workspace_root)
    theorems_df = _read_parquet(context["theorems_path"])
    strategy = DeterministicSplitStrategy()
    assigned = strategy.assign_splits(theorems_df, config.split)
    CanonicalWriter().write_theorems(assigned.to_dict(orient="records"), context["theorems_path"])
    split_counts = assigned["split"].value_counts(dropna=False).to_dict()
    update_manifest(context["manifest_path"], {"stages": {"split": {"completed": True, "split_counts": split_counts}}})
    return {"split_counts": split_counts}


def stage_annotate(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Any]:
    context = build_context(config, workspace_root)
    theorems_df = _read_parquet(context["theorems_path"])
    proof_steps_df = _read_parquet(context["proof_steps_path"])
    annotator = CurriculumAnnotator()
    annotated_steps = annotator.annotate_steps(theorems_df, proof_steps_df, config.annotate)
    annotated_theorems = annotator.annotate_theorems(theorems_df, annotated_steps, config.annotate)
    writer = CanonicalWriter()
    writer.write_theorems(annotated_theorems.to_dict(orient="records"), context["theorems_path"])
    writer.write_proof_steps(annotated_steps.to_dict(orient="records"), context["proof_steps_path"])
    summary = annotation_summary(annotated_theorems, annotated_steps)
    write_json(context["annotation_summary_path"], summary)
    build_duckdb_catalog(
        context["catalog_path"],
        context["theorems_path"],
        context["proof_steps_path"],
        context["attempts_path"],
        context["duplicates_path"],
    )
    update_manifest(
        context["manifest_path"],
        {
            "feature_metadata": {
                "difficulty_version": "v1_static",
                "difficulty_fields": [
                    "statement_token_len",
                    "proof_token_len",
                    "tactic_count",
                    "premise_count",
                    "dependency_count",
                    "max_goals",
                    "tactic_rarity_mean",
                    "tactic_rarity_max",
                    "nl_formal_gap_score",
                ],
            },
            "stages": {"annotate": {"completed": True, "summary": summary}},
        },
    )
    return summary


def stage_build(config: BuildConfig, workspace_root: str | Path = ".") -> dict[str, Any]:
    stage_download(config, workspace_root)
    stage_normalize(config, workspace_root)
    stage_merge(config, workspace_root)
    stage_clean(config, workspace_root)
    stage_split(config, workspace_root)
    return stage_annotate(config, workspace_root)
