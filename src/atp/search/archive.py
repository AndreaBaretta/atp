from __future__ import annotations

import math
from dataclasses import dataclass

from atp.core.specs import AdaptationConfig


@dataclass
class ArchiveEntry:
    state_hash: str
    session: object
    reward: float
    parent_hash: str | None = None
    depth: int = 0
    visit_count: int = 0
    best_child_reward: float | None = None

    @property
    def q_value(self) -> float:
        if self.visit_count > 0 and self.best_child_reward is not None:
            return self.best_child_reward
        return self.reward


class TTTDiscoverArchive:
    def __init__(self, config: AdaptationConfig) -> None:
        self.config = config
        self.entries: dict[str, ArchiveEntry] = {}
        self.seed_hashes: set[str] = set()
        self.total_expansions = 0

    def seed(self, state_hash: str, session: object, reward: float = 0.0) -> ArchiveEntry:
        entry = ArchiveEntry(state_hash=state_hash, session=session, reward=reward, depth=0)
        self.entries[state_hash] = entry
        self.seed_hashes.add(state_hash)
        return entry

    def best_entry(self) -> ArchiveEntry:
        return max(self.entries.values(), key=lambda item: item.reward)

    def _ranked_entries(self) -> list[ArchiveEntry]:
        return sorted(self.entries.values(), key=lambda item: (item.reward, -item.depth), reverse=True)

    def select_start_state(self) -> ArchiveEntry:
        ranked = self._ranked_entries()
        if len(ranked) == 1:
            return ranked[0]
        rewards = [entry.reward for entry in ranked]
        scale = max(max(rewards) - min(rewards), 1e-6)
        denominator = sum(len(ranked) - index for index in range(len(ranked)))
        best_entry = ranked[0]
        best_score = float("-inf")
        for rank, entry in enumerate(ranked):
            prior = (len(ranked) - rank) / denominator
            exploration = (
                self.config.reuse_exploration_c
                * scale
                * prior
                * math.sqrt(1 + self.total_expansions)
                / (1 + entry.visit_count)
            )
            score = entry.q_value + exploration
            if score > best_score:
                best_score = score
                best_entry = entry
        return best_entry

    def observe_expansion(self, parent_hash: str, children: list[ArchiveEntry]) -> None:
        if not children:
            return
        retained = sorted(children, key=lambda item: item.reward, reverse=True)[: self.config.archive_children_per_expansion]
        parent = self.entries[parent_hash]
        best_child_reward = max(child.reward for child in retained)
        parent.best_child_reward = max(parent.best_child_reward or float("-inf"), best_child_reward)
        self.total_expansions += 1
        self._increment_lineage(parent_hash)
        for child in retained:
            existing = self.entries.get(child.state_hash)
            if existing is None or child.reward > existing.reward:
                self.entries[child.state_hash] = child
        self._prune()

    def _increment_lineage(self, state_hash: str) -> None:
        cursor = state_hash
        seen: set[str] = set()
        while cursor is not None and cursor not in seen and cursor in self.entries:
            seen.add(cursor)
            entry = self.entries[cursor]
            entry.visit_count += 1
            cursor = entry.parent_hash

    def _prune(self) -> None:
        if len(self.entries) <= self.config.archive_capacity:
            return
        ranked = self._ranked_entries()
        protected = {state_hash for state_hash in self.seed_hashes if state_hash in self.entries}
        kept_hashes = set(protected)
        for entry in ranked:
            if len(kept_hashes) >= self.config.archive_capacity:
                break
            kept_hashes.add(entry.state_hash)
        self.entries = {state_hash: entry for state_hash, entry in self.entries.items() if state_hash in kept_hashes}
