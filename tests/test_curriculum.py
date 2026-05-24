from atp.core.interfaces import TrainingExample
from atp.core.specs import CurriculumConfig, TaskType
from atp.curriculum.sampler import DifficultyAwareCurriculumSampler


def test_curriculum_sampler_is_deterministic() -> None:
    examples = [
        TrainingExample(
            example_id=f"ex-{index}",
            theorem_id=f"thm-{index}",
            task_type=TaskType.NEXT_TACTIC,
            split="train",
            source_name="lean_dojo_v2",
            difficulty=index / 10.0,
            prompt_fields={"formal_statement": "theorem foo : True := by trivial"},
            target_text="trivial",
        )
        for index in range(9)
    ]
    config = CurriculumConfig(schedule="bucket_mixture", seed=9)
    sampler = DifficultyAwareCurriculumSampler(config)
    epoch_a = sampler.materialize_epoch(examples, epoch_index=0, num_epochs=3)
    epoch_b = sampler.materialize_epoch(examples, epoch_index=0, num_epochs=3)
    assert [example.example_id for example in epoch_a] == [example.example_id for example in epoch_b]


def test_static_easy_to_hard_prefers_easy_examples_early() -> None:
    examples = [
        TrainingExample(
            example_id=f"ex-{index}",
            theorem_id=f"thm-{index}",
            task_type=TaskType.NEXT_TACTIC,
            split="train",
            source_name="lean_dojo_v2",
            difficulty=index / 10.0,
            prompt_fields={"formal_statement": "theorem foo : True := by trivial"},
            target_text="trivial",
        )
        for index in range(9)
    ]
    config = CurriculumConfig(schedule="static_easy_to_hard", seed=3)
    sampler = DifficultyAwareCurriculumSampler(config)
    epoch0 = sampler.materialize_epoch(examples, epoch_index=0, num_epochs=3)
    assert min(example.difficulty for example in epoch0[:3]) <= 0.3
