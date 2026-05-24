from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from atp.core.interfaces import InferenceRuntime, ProofEnv, SearchAlgorithm, SearchResult
from atp.core.specs import SearchConfig
from atp.search.beam import _build_search_prompt


@dataclass
class GraphNode:
    state_hash: str
    session: any
    visits: int = 0
    total_reward: float = 0.0
    solved: bool = False
    depth: int = 0
    actions: list[str] = field(default_factory=list)
    children: dict[str, tuple[str, float, float]] = field(default_factory=dict)


class MonteCarloGraphSearch(SearchAlgorithm):
    def __init__(self, config: SearchConfig) -> None:
        self.config = config

    def run(self, theorem_id: str, env: ProofEnv, runtime: InferenceRuntime, event_callback: Callable[[dict], None] | None = None) -> SearchResult:
        root_session = env.load_theorem(theorem_id)
        root_hash = env.serialize_state(root_session)
        nodes: dict[str, GraphNode] = {root_hash: GraphNode(state_hash=root_hash, session=root_session)}
        best = nodes[root_hash]
        expansions = 0

        while expansions < self.config.max_expansions:
            path = [root_hash]
            current = nodes[root_hash]
            while current.children:
                action, child_hash = self._select_child(current, nodes)
                current = nodes[child_hash]
                path.append(child_hash)
                if current.solved or current.depth >= self.config.max_depth:
                    break
            if current.solved or current.depth >= self.config.max_depth:
                self._backup(nodes, path, current.total_reward)
                expansions += 1
                continue

            prompt = _build_search_prompt(env.available_metadata(current.session))
            candidates = runtime.generate([prompt], top_k=self.config.top_k_actions)[0]
            expanded_any = False
            for candidate in candidates:
                child_session, reward, done, metadata = env.apply_action(current.session, candidate.text)
                child_hash = env.serialize_state(child_session)
                if self.config.duplicate_state_pruning and any(existing[0] == child_hash for existing in current.children.values()):
                    continue
                child_node = nodes.get(child_hash)
                if child_node is None:
                    child_node = GraphNode(
                        state_hash=child_hash,
                        session=child_session,
                        solved=done,
                        depth=current.depth + 1,
                        actions=current.actions + [candidate.text],
                    )
                    nodes[child_hash] = child_node
                prior = max(1e-6, math.exp(candidate.score))
                current.children[candidate.text] = (child_hash, prior, reward)
                child_node.total_reward = max(child_node.total_reward, current.total_reward + reward)
                best = max(best, child_node, key=lambda node: node.total_reward)
                expanded_any = True
                if event_callback is not None:
                    event_callback(
                        {
                            "event_type": "mcgs_expansion",
                            "theorem_id": theorem_id,
                            "depth": current.depth,
                            "action": candidate.text,
                            "reward": reward,
                            "done": done,
                            "state_hash": child_hash,
                            "candidate_score": candidate.score,
                            "metadata": metadata,
                            "prompt": prompt,
                        }
                    )
            if not expanded_any:
                current.total_reward -= self.config.invalid_action_penalty
            self._backup(nodes, path, best.total_reward)
            expansions += 1
            if best.solved:
                break

        return SearchResult(
            theorem_id=theorem_id,
            solved=best.solved,
            best_actions=best.actions,
            expansions=expansions,
            unique_states=len(nodes),
            max_depth=best.depth,
            reward_total=best.total_reward,
        )

    def _select_child(self, node: GraphNode, nodes: dict[str, GraphNode]) -> tuple[str, str]:
        best_action = ""
        best_hash = node.state_hash
        best_score = float("-inf")
        for action, (child_hash, prior, reward) in node.children.items():
            child = nodes[child_hash]
            q = child.total_reward / max(child.visits, 1)
            u = self.config.puct_c * prior * math.sqrt(max(node.visits, 1)) / (1 + child.visits)
            score = q + u - (self.config.loop_penalty if child_hash == node.state_hash else 0.0) + reward
            if score > best_score:
                best_score = score
                best_action = action
                best_hash = child_hash
        return best_action, best_hash

    def _backup(self, nodes: dict[str, GraphNode], path: list[str], value: float) -> None:
        for state_hash in path:
            node = nodes[state_hash]
            node.visits += 1
            node.total_reward += value
