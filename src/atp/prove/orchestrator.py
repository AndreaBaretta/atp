from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from atp.core.interfaces import InferenceRuntime, SearchAlgorithm
from atp.core.loading import load_hydra_model, resolve_dataset_dir
from atp.core.specs import InferenceExperimentConfig
from atp.prove.dataset_env import LeanDojoProofEnv
from atp.runtime.transformers_runtime import TransformersInferenceRuntime
from atp.runtime.vllm_runtime import VllmInferenceRuntime
from atp.search.beam import BeamSearch
from atp.search.mcgs import MonteCarloGraphSearch
from atp.storage import ensure_dir, write_json
from atp.trajectory.store import ParquetTrajectoryStore, export_supervised_examples


def load_inference_config(config_name: str, conf_root: str = "conf") -> InferenceExperimentConfig:
    return load_hydra_model(config_name, conf_root, InferenceExperimentConfig)


def resolve_theorem_ids(dataset_dir: str | Path, split: str, theorem_limit: int | None) -> list[str]:
    theorems = pd.read_parquet(Path(dataset_dir) / "theorems.parquet")
    theorem_ids = theorems[theorems["split"] == split]["theorem_id"].tolist()
    return theorem_ids[:theorem_limit] if theorem_limit is not None else theorem_ids


def build_runtime(experiment: InferenceExperimentConfig) -> InferenceRuntime:
    if experiment.runtime.type == "transformers":
        return TransformersInferenceRuntime(experiment.model, experiment.runtime)
    return VllmInferenceRuntime(experiment.model, experiment.runtime)


def build_search(experiment: InferenceExperimentConfig) -> SearchAlgorithm:
    if experiment.search.type == "beam":
        return BeamSearch(experiment.search)
    if experiment.search.type == "mcgs":
        return MonteCarloGraphSearch(experiment.search)
    raise TypeError("TTT-Discover search is orchestrated through the online RL loop, not the frozen proving path.")


def _write_run_summary(output_root: Path, payload: dict) -> Path:
    return write_json(output_root / "summary.json", payload)


def run_proving(experiment: InferenceExperimentConfig) -> dict:
    dataset_dir = resolve_dataset_dir(experiment.workspace_root, experiment.dataset_dir, experiment.dataset_build_id)
    env = LeanDojoProofEnv(str(dataset_dir), experiment.proof_env)
    theorem_ids = resolve_theorem_ids(dataset_dir, experiment.split, experiment.theorem_limit)
    runtime = build_runtime(experiment)
    if experiment.adaptation.enabled and not runtime.supports_online_updates:
        raise RuntimeError("The selected runtime does not support online updates.")
    search = build_search(experiment)
    output_root = ensure_dir(Path(experiment.trajectory.output_root) / experiment.run_name)
    store = ParquetTrajectoryStore(output_root, save_jsonl_blobs=experiment.trajectory.save_jsonl_blobs)
    results: list[dict] = []
    for theorem_id in theorem_ids:
        start = time.perf_counter()
        result = search.run(
            theorem_id,
            env,
            runtime,
            event_callback=lambda payload: store.log_event({"attempt_id": theorem_id, **payload}),
        )
        elapsed = time.perf_counter() - start
        bundle = store.finalize(
            {
                "attempt_id": theorem_id,
                "theorem_id": theorem_id,
                "run_id": experiment.run_name,
                "runtime_backend": experiment.runtime.type,
                "search_algo": experiment.search.type,
                "adaptation_backend": None,
                "solved": result.solved,
                "expansions": result.expansions,
                "unique_states": result.unique_states,
                "max_depth": result.max_depth,
                "wall_time_s": elapsed,
                "reward_total": result.reward_total,
                "online_update_count": 0,
                "adapter_reset": False,
                "trajectory_ref": str(output_root / "trajectory_blobs" / "events.jsonl"),
            }
        )
        results.append(result.model_dump(mode="json") | {"wall_time_s": elapsed, "trajectory_bundle": bundle.model_dump(mode="json")})
    summary = {
        "run_name": experiment.run_name,
        "runtime_backend": experiment.runtime.type,
        "search_algo": experiment.search.type,
        "split": experiment.split,
        "theorem_count": len(results),
        "solve_rate": sum(1 for result in results if result["solved"]) / max(len(results), 1),
        "avg_reward": sum(float(result["reward_total"]) for result in results) / max(len(results), 1),
        "results": results,
        "output_dir": str(output_root),
    }
    _write_run_summary(output_root, summary)
    return summary


def evaluate_proving_run(experiment: InferenceExperimentConfig) -> dict:
    return run_proving(experiment)


def run_experiment(experiment: InferenceExperimentConfig) -> dict:
    if experiment.adaptation.enabled:
        from atp.rl.online import run_online_rl

        summary = run_online_rl(experiment)
    else:
        summary = run_proving(experiment)
    if summary.get("output_dir"):
        export_root = ensure_dir(Path(experiment.trajectory.export_root) / experiment.run_name)
        export_path = export_supervised_examples(summary["output_dir"], export_root)
        summary["export_path"] = str(export_path)
        write_json(Path(summary["output_dir"]) / "summary.json", summary)
    return summary
