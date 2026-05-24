from __future__ import annotations

from pathlib import Path

from atp.core.interfaces import EvalSummary, TrainerArtifacts, TrainingExample
from atp.core.loading import load_hydra_model, resolve_dataset_dir
from atp.core.registry import resolve_trainer
from atp.core.specs import PretrainingExperimentConfig
from atp.curriculum.sampler import DifficultyAwareCurriculumSampler, load_training_examples
from atp.eval.offline import LossOfflineEvaluator
from atp.storage import ensure_dir, read_json, write_json
from atp.views.builder import CanonicalTaskViewBuilder


def load_pretraining_config(config_name: str, conf_root: str = "conf") -> PretrainingExperimentConfig:
    return load_hydra_model(config_name, conf_root, PretrainingExperimentConfig)


def prepare_views(experiment: PretrainingExperimentConfig) -> tuple[Path, list[dict]]:
    dataset_dir = resolve_dataset_dir(experiment.workspace_root, experiment.dataset_dir, experiment.dataset_build_id)
    run_root = ensure_dir(Path(experiment.views.output_root) / experiment.run_name / "views")
    builder = CanonicalTaskViewBuilder(experiment.views)
    manifests = builder.build_all(str(dataset_dir), str(run_root))
    return run_root, [manifest.model_dump(mode="json") for manifest in manifests]


def train_sft(experiment: PretrainingExperimentConfig, view_dir: str | Path | None = None) -> TrainerArtifacts:
    if view_dir is None:
        view_dir, _ = prepare_views(experiment)
    examples = load_training_examples(view_dir)
    train_examples = [example for example in examples if example.split == experiment.trainer.train_split]
    valid_examples = [example for example in examples if example.split == experiment.trainer.valid_split]
    sampler = DifficultyAwareCurriculumSampler(experiment.curriculum)
    epoch_train = sampler.materialize_epoch(train_examples, epoch_index=0, num_epochs=experiment.trainer.num_epochs)
    trainer = resolve_trainer(experiment.trainer.type)
    return trainer.train_sft(experiment, epoch_train, valid_examples)


def eval_offline(experiment: PretrainingExperimentConfig, artifacts: TrainerArtifacts, view_dir: str | Path | None = None) -> EvalSummary:
    if view_dir is None:
        view_dir, _ = prepare_views(experiment)
    examples = load_training_examples(view_dir)
    valid_examples = [example for example in examples if example.split == experiment.trainer.valid_split]
    evaluator = LossOfflineEvaluator()
    return evaluator.evaluate(experiment, artifacts, valid_examples, experiment.trainer.valid_split)
