from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from atp.core.interfaces import InferenceRuntime, ProofEnv, SearchAlgorithm, SearchResult
from atp.core.specs import SearchConfig


@dataclass
class BeamItem:
    session: any
    actions: list[str]
    reward_total: float
    score_total: float


class BeamSearch(SearchAlgorithm):
    def __init__(self, config: SearchConfig) -> None:
        self.config = config

    def run(self, theorem_id: str, env: ProofEnv, runtime: InferenceRuntime, event_callback: Callable[[dict], None] | None = None) -> SearchResult:
        initial = env.load_theorem(theorem_id)
        beam = [BeamItem(session=initial, actions=[], reward_total=0.0, score_total=0.0)]
        best = beam[0]
        expansions = 0
        unique_states = {env.serialize_state(initial)}
        solved = False
        for depth in range(self.config.max_depth):
            next_beam: list[BeamItem] = []
            next_seen: set[str] = set()
            for item in beam:
                prompt = _build_search_prompt(env.available_metadata(item.session))
                candidates = runtime.generate([prompt], top_k=self.config.top_k_actions)[0]
                for candidate in candidates:
                    new_session, reward, done, metadata = env.apply_action(item.session, candidate.text)
                    expansions += 1
                    state_hash = env.serialize_state(new_session)
                    if self.config.duplicate_state_pruning and state_hash in next_seen:
                        continue
                    next_seen.add(state_hash)
                    unique_states.add(state_hash)
                    new_item = BeamItem(
                        session=new_session,
                        actions=item.actions + [candidate.text],
                        reward_total=item.reward_total + reward,
                        score_total=item.score_total + candidate.score,
                    )
                    if event_callback is not None:
                        event_callback(
                            {
                                "event_type": "beam_expansion",
                                "theorem_id": theorem_id,
                                "depth": depth,
                                "action": candidate.text,
                                "reward": reward,
                                "done": done,
                                "state_hash": state_hash,
                                "candidate_score": candidate.score,
                                "metadata": metadata,
                                "prompt": prompt,
                            }
                        )
                    if done and new_item.reward_total >= best.reward_total:
                        best = new_item
                        solved = True
                    elif not done:
                        next_beam.append(new_item)
                    if not done and new_item.reward_total + new_item.score_total >= best.reward_total + best.score_total:
                        best = new_item
                if expansions >= self.config.max_expansions:
                    break
            if not next_beam:
                break
            next_beam.sort(key=lambda item: item.reward_total + item.score_total, reverse=True)
            beam = next_beam[: self.config.beam_width]
            best = max([best, *beam], key=lambda item: item.reward_total + item.score_total)
            if solved:
                break
            if expansions >= self.config.max_expansions:
                break
        return SearchResult(
            theorem_id=theorem_id,
            solved=solved,
            best_actions=best.actions,
            expansions=expansions,
            unique_states=len(unique_states),
            max_depth=len(best.actions),
            reward_total=best.reward_total,
        )


def _build_search_prompt(metadata: dict) -> str:
    parts = ["Task: next_tactic"]
    if metadata.get("formal_statement"):
        parts.append(f"Formal Statement:\n{metadata['formal_statement']}")
    if metadata.get("nl_statement"):
        parts.append(f"NL Statement:\n{metadata['nl_statement']}")
    if metadata.get("goal"):
        parts.append(f"Goal:\n{metadata['goal']}")
    if metadata.get("local_context"):
        parts.append(f"Local Context:\n{metadata['local_context']}")
    if metadata.get("retrieved_premises"):
        parts.append(f"Retrieved Premises:\n{metadata['retrieved_premises']}")
    if metadata.get("history"):
        parts.append(f"History:\n{metadata['history']}")
    parts.append("Answer:")
    return "\n\n".join(parts)
