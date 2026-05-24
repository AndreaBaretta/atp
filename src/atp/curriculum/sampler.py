from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from atp.core.interfaces import CurriculumSampler, TrainingExample
from atp.core.specs import CurriculumConfig
from atp.storage import read_json, read_jsonl


def load_training_examples(view_dir: str | Path) -> list[TrainingExample]:
    manifest = read_json(Path(view_dir) / "manifest.json")
    examples: list[TrainingExample] = []
    for payload in manifest["views"]:
        examples.extend(TrainingExample.model_validate(record) for record in read_jsonl(payload["path"]))
    return examples


class DifficultyAwareCurriculumSampler(CurriculumSampler):
    def __init__(self, config: CurriculumConfig) -> None:
        self.config = config

    def materialize_epoch(self, examples: list[TrainingExample], epoch_index: int, num_epochs: int) -> list[TrainingExample]:
        if not examples:
            return []
        task_groups = self._group_by_task(examples)
        epoch_examples: list[TrainingExample] = []
        task_mix = self._normalized_task_mix(task_groups)
        total_examples = len(examples)
        for task_type, group_examples in task_groups.items():
            bucketed = self._bucket_examples(group_examples)
            task_target = max(1, int(total_examples * task_mix[task_type]))
            epoch_examples.extend(self._sample_bucketed(bucketed, task_target, epoch_index, num_epochs))
        seeded = random.Random(self.config.seed + epoch_index)
        seeded.shuffle(epoch_examples)
        return epoch_examples

    def _group_by_task(self, examples: list[TrainingExample]) -> dict:
        grouped: dict = {}
        for example in examples:
            grouped.setdefault(example.task_type, []).append(example)
        return grouped

    def _normalized_task_mix(self, task_groups: dict) -> dict:
        raw = {}
        for task_type in task_groups:
            raw[task_type] = float(self.config.task_mix.get(task_type, 0.0))
        total = sum(raw.values()) or float(len(raw))
        if total == 0:
            return {task_type: 1.0 / len(raw) for task_type in raw}
        return {task_type: weight / total for task_type, weight in raw.items()}

    def _bucket_examples(self, examples: list[TrainingExample]) -> dict[str, list[TrainingExample]]:
        ordered = sorted(examples, key=lambda example: example.difficulty or 0.0)
        if not ordered:
            return {"easy": [], "medium": [], "hard": []}
        bucket_size = max(1, len(ordered) // self.config.num_buckets)
        easy = ordered[:bucket_size]
        medium = ordered[bucket_size : bucket_size * 2]
        hard = ordered[bucket_size * 2 :]
        return {"easy": easy, "medium": medium, "hard": hard}

    def _sample_bucketed(
        self,
        bucketed: dict[str, list[TrainingExample]],
        target_count: int,
        epoch_index: int,
        num_epochs: int,
    ) -> list[TrainingExample]:
        seeded = random.Random(self.config.seed + epoch_index + target_count)
        if self.config.schedule == "static_easy_to_hard":
            progress = 1.0 if num_epochs <= 1 else epoch_index / max(num_epochs - 1, 1)
            easy_fraction = self.config.easy_fraction_start + (self.config.easy_fraction_end - self.config.easy_fraction_start) * progress
            unlocked = max(1, int(target_count * easy_fraction))
            pool = bucketed["easy"] + bucketed["medium"][: unlocked // 2] + bucketed["hard"][: unlocked // 4]
            if not pool:
                pool = sum(bucketed.values(), [])
            return [pool[index % len(pool)] for index in range(target_count)]
        weights = dict(self.config.bucket_weights)
        if self.config.schedule == "adaptive_from_eval" and self.config.adaptive_from_eval_placeholder:
            weights = dict(self.config.bucket_weights)
        weighted_pool: list[TrainingExample] = []
        for bucket_name, group in bucketed.items():
            repeats = max(1, int(weights.get(bucket_name, 0.0) * 10))
            weighted_pool.extend(group * repeats)
        if not weighted_pool:
            weighted_pool = sum(bucketed.values(), [])
        seeded.shuffle(weighted_pool)
        return [weighted_pool[index % len(weighted_pool)] for index in range(target_count)]
