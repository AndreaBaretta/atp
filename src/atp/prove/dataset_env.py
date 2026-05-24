from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from atp.core.interfaces import ProofEnv, TheoremSession
from atp.core.specs import ProofEnvConfig
from atp.core.loading import resolve_dataset_dir


class DatasetReplayProofEnv(ProofEnv):
    def __init__(self, dataset_dir: str | Path, config: ProofEnvConfig) -> None:
        root = Path(dataset_dir)
        self.config = config
        self.theorems = pd.read_parquet(root / "theorems.parquet").set_index("theorem_id", drop=False)
        self.proof_steps = pd.read_parquet(root / "proof_steps.parquet")

    def load_theorem(self, theorem_id: str) -> TheoremSession:
        theorem = self.theorems.loc[theorem_id]
        steps = self.proof_steps[self.proof_steps["theorem_id"] == theorem_id].sort_values("step_idx")
        return TheoremSession(
            theorem_id=theorem_id,
            state={
                "cursor": 0,
                "history": [],
                "theorem": theorem.to_dict(),
                "steps": steps.to_dict(orient="records"),
            },
        )

    def serialize_state(self, session: TheoremSession) -> str:
        state = session.state
        cursor = state["cursor"]
        if cursor >= len(state["steps"]):
            goal = "<solved>"
        else:
            goal = state["steps"][cursor].get("goal_before")
        return json.dumps({"theorem_id": session.theorem_id, "cursor": cursor, "goal": goal}, sort_keys=True)

    def available_metadata(self, session: TheoremSession) -> dict[str, Any]:
        state = session.state
        theorem = state["theorem"]
        cursor = state["cursor"]
        current = state["steps"][cursor] if cursor < len(state["steps"]) else {}
        return {
            "formal_statement": theorem.get("formal_statement_canonical"),
            "nl_statement": theorem.get("nl_statement"),
            "goal": current.get("goal_before"),
            "local_context": current.get("local_context_before"),
            "retrieved_premises": current.get("retrieved_premises"),
            "history": list(state["history"]),
        }

    def apply_action(self, session: TheoremSession, action: str) -> tuple[TheoremSession, float, bool, dict[str, Any]]:
        state = {
            "cursor": session.state["cursor"],
            "history": list(session.state["history"]),
            "theorem": dict(session.state["theorem"]),
            "steps": list(session.state["steps"]),
        }
        cursor = state["cursor"]
        if cursor >= len(state["steps"]):
            return TheoremSession(theorem_id=session.theorem_id, state=state), 0.0, True, {"status": "already_solved"}
        expected = (state["steps"][cursor].get("tactic") or "").strip()
        normalized_action = action.strip()
        if normalized_action == expected:
            state["history"].append(normalized_action)
            state["cursor"] += 1
            done = state["cursor"] >= len(state["steps"])
            reward = self.config.terminal_reward if done else self.config.step_reward
            return TheoremSession(theorem_id=session.theorem_id, state=state), reward, done, {"status": "ok"}
        return (
            TheoremSession(theorem_id=session.theorem_id, state=state),
            -self.config.invalid_action_penalty,
            False,
            {"status": "invalid", "expected": expected},
        )


class LeanDojoProofEnv(DatasetReplayProofEnv):
    """Dataset-backed LeanDojo-compatible proof environment wrapper.

    `dataset_replay` is the default mode used in the current implementation and
    in tests. It replays canonical proof-step traces as a verifier-like state
    machine. A future `native` mode can swap in direct LeanDojo-v2 interaction
    without changing the search/runtime APIs.
    """

    def __init__(self, dataset_dir: str | Path, config: ProofEnvConfig) -> None:
        if config.mode != "dataset_replay":
            raise NotImplementedError("Native LeanDojo interactive mode is not implemented yet.")
        super().__init__(dataset_dir, config)
