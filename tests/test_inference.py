from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from atp.core.interfaces import TheoremSession
from atp.core.specs import ModelSpec, ProofEnvConfig, RuntimeConfig, SearchConfig
from atp.prove.dataset_env import DatasetReplayProofEnv
from atp.prove.orchestrator import load_inference_config, run_experiment, run_proving
from atp.rl.online import PolicyGradientLoRASession, run_online_rl
from atp.search.archive import ArchiveEntry, TTTDiscoverArchive
from atp.runtime.transformers_runtime import TransformersInferenceRuntime
from atp.runtime.vllm_runtime import VllmInferenceRuntime
from atp.search.beam import BeamSearch
from atp.search.mcgs import MonteCarloGraphSearch
from atp.trajectory.store import export_supervised_examples


class MergeEnv:
    def load_theorem(self, theorem_id: str) -> TheoremSession:
        return TheoremSession(theorem_id=theorem_id, state={"name": "root", "history": []})

    def serialize_state(self, session: TheoremSession) -> str:
        return session.state["name"]

    def available_metadata(self, session: TheoremSession) -> dict:
        return {"formal_statement": "theorem merge : True := by trivial", "history": session.state["history"]}

    def apply_action(self, session: TheoremSession, action: str):
        history = list(session.state["history"]) + [action]
        if action in {"left", "right"}:
            return TheoremSession(theorem_id=session.theorem_id, state={"name": "mid", "history": history}), 0.1, False, {"status": "ok"}
        if action == "finish" and session.state["name"] == "mid":
            return TheoremSession(theorem_id=session.theorem_id, state={"name": "done", "history": history}), 1.0, True, {"status": "ok"}
        return session, -0.2, False, {"status": "invalid"}


def test_transformers_runtime_capability_gates_on_model_mutability() -> None:
    spec = ModelSpec(family="toy", name_or_path="toy-gpt2", mutable_adapters=False, local_files_only=True)
    runtime = TransformersInferenceRuntime(spec, RuntimeConfig(type="transformers", allow_mock=True))
    assert runtime.supports_online_updates is False


def test_hydra_inference_config_loads_reference_experiment() -> None:
    experiment = load_inference_config("experiment/gemma_hf_qlora_beam_eval", conf_root="conf")
    assert experiment.runtime.type == "transformers"
    assert experiment.search.type == "beam"
    online_experiment = load_inference_config("experiment/gemma_hf_qlora_online_rl", conf_root="conf")
    assert online_experiment.search.type == "ttt_discover"
    assert online_experiment.adaptation.loss_type == "entropic"


def test_policy_gradient_session_reset_rewinds_mock_cursor_and_updates(tiny_online_rl_experiment) -> None:
    session = PolicyGradientLoRASession(tiny_online_rl_experiment)
    first = session.generate(["prompt"], top_k=1)[0][0].text
    session.apply_online_update(["prompt"], ["intro h"], [1.0])
    assert session.update_count == 1
    session.reset()
    assert session.update_count == 0
    reset_first = session.generate(["prompt"], top_k=1)[0][0].text
    assert first == reset_first


def test_beam_search_solves_fixture_theorem(tiny_dataset_dir: Path, tiny_inference_experiment) -> None:
    env = DatasetReplayProofEnv(tiny_dataset_dir, ProofEnvConfig(mode="dataset_replay"))
    runtime = TransformersInferenceRuntime(tiny_inference_experiment.model, tiny_inference_experiment.runtime)
    search = BeamSearch(SearchConfig(type="beam", beam_width=2, max_depth=4, max_expansions=8, top_k_actions=1))
    result = search.run("lean:logic_id", env, runtime)
    assert result.solved is True
    assert result.best_actions == ["intro h", "exact h"]


def test_mcgs_merges_duplicate_states() -> None:
    runtime = TransformersInferenceRuntime(
        ModelSpec(family="toy", name_or_path="toy-gpt2", local_files_only=True),
        RuntimeConfig(type="transformers", allow_mock=True, mock_responses=["left", "right", "finish"]),
    )
    search = MonteCarloGraphSearch(SearchConfig(type="mcgs", max_depth=4, max_expansions=6, top_k_actions=2))
    result = search.run("merge", MergeEnv(), runtime)
    assert result.unique_states <= 3
    assert result.expansions <= 6


def test_entropic_update_favors_best_rollout(tiny_online_rl_experiment) -> None:
    session = PolicyGradientLoRASession(tiny_online_rl_experiment)
    payload = session.compute_entropic_update([0.1, 0.4, 1.0])
    advantages = payload["advantages"]
    assert payload["beta"] >= 0.0
    assert len(advantages) == 3
    assert advantages[2] == max(advantages)


def test_ttt_discover_archive_prefers_promising_states(tiny_online_rl_experiment) -> None:
    archive = TTTDiscoverArchive(tiny_online_rl_experiment.adaptation)
    root = archive.seed("root", object(), reward=0.0)
    child = ArchiveEntry(state_hash="child", session=object(), reward=0.8, parent_hash="root", depth=1)
    archive.observe_expansion(root.state_hash, [child])
    selected = archive.select_start_state()
    assert selected.state_hash == "child"


def test_vllm_runtime_is_frozen_only() -> None:
    runtime = VllmInferenceRuntime(
        ModelSpec(family="toy", name_or_path="toy-gpt2", local_files_only=True),
        RuntimeConfig(type="vllm", allow_mock=True),
    )
    assert runtime.supports_online_updates is False


def test_online_rl_rejects_frozen_runtime(tiny_vllm_experiment) -> None:
    tiny_vllm_experiment.adaptation.enabled = True
    with pytest.raises(RuntimeError):
        run_online_rl(tiny_vllm_experiment)


def test_trajectory_export_creates_positive_and_negative_examples(tmp_path: Path) -> None:
    trajectory_dir = tmp_path / "trajectory"
    trajectory_dir.mkdir()
    pd.DataFrame(
        [
            {"prompt": "p1", "action": "good", "reward": 1.0},
            {"prompt": "p2", "action": "bad", "reward": -0.5},
        ]
    ).to_parquet(trajectory_dir / "trajectory_events.parquet", index=False)
    export_path = export_supervised_examples(trajectory_dir, tmp_path / "exports")
    rows = [json.loads(line) for line in export_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {row["label"] for row in rows} == {"positive", "negative"}


@pytest.mark.integration
def test_run_proving_beam_smoke(tiny_inference_experiment) -> None:
    summary = run_proving(tiny_inference_experiment)
    assert summary["solve_rate"] == 1.0
    assert Path(summary["output_dir"], "attempts.parquet").exists()
    attempts = pd.read_parquet(Path(summary["output_dir"]) / "attempts.parquet")
    assert int(attempts.iloc[0]["online_update_count"]) == 0


@pytest.mark.integration
def test_run_proving_vllm_mock_smoke(tiny_vllm_experiment) -> None:
    summary = run_proving(tiny_vllm_experiment)
    assert summary["solve_rate"] == 1.0


@pytest.mark.integration
def test_online_rl_smoke_and_experiment_export(tiny_online_rl_experiment) -> None:
    summary = run_online_rl(tiny_online_rl_experiment)
    assert Path(summary["output_dir"], "online_updates.parquet").exists()
    updates = pd.read_parquet(Path(summary["output_dir"]) / "online_updates.parquet")
    assert not updates.empty
    assert summary["search_algo"] == "mcgs"
    assert summary["loss_type"] == "entropic"
    experiment_summary = run_experiment(tiny_online_rl_experiment)
    assert Path(experiment_summary["export_path"]).exists()


@pytest.mark.integration
def test_ttt_discover_search_is_swappable_with_entropic_loss(tiny_ttt_discover_experiment) -> None:
    summary = run_online_rl(tiny_ttt_discover_experiment)
    assert summary["search_algo"] == "ttt_discover"
    assert summary["loss_type"] == "entropic"
    assert summary["solve_rate"] == 1.0
    updates = pd.read_parquet(Path(summary["output_dir"]) / "online_updates.parquet")
    assert any("ttt_discover_entropic" in str(trigger) for trigger in updates["trigger"].tolist())
