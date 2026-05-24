from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from atp.pipeline import (
    load_build_config,
    stage_annotate,
    stage_build,
    stage_clean,
    stage_download,
    stage_merge,
    stage_normalize,
    stage_split,
)
from atp.pretraining import eval_offline, load_pretraining_config, prepare_views, train_sft
from atp.prove.orchestrator import (
    evaluate_proving_run,
    load_inference_config,
    run_experiment,
    run_proving,
)
from atp.rl.online import run_online_rl
from atp.trajectory.store import export_supervised_examples

app = typer.Typer(help="ATP dataset preparation CLI.")
dataset_app = typer.Typer(help="Dataset preparation stages.")
train_app = typer.Typer(help="Training and curriculum commands.")
prove_app = typer.Typer(help="Inference-time proving commands.")
rl_app = typer.Typer(help="Online RL proving commands.")
traj_app = typer.Typer(help="Trajectory export commands.")
experiment_app = typer.Typer(help="End-to-end experiment commands.")
app.add_typer(dataset_app, name="dataset")
app.add_typer(train_app, name="train")
app.add_typer(prove_app, name="prove")
app.add_typer(rl_app, name="rl")
app.add_typer(traj_app, name="traj")
app.add_typer(experiment_app, name="experiment")


def _load(config_name: str, conf_root: str) -> tuple[object, str]:
    config = load_build_config(config_name=config_name, conf_root=conf_root)
    return config, str(Path(conf_root).resolve())


@dataset_app.command("download")
def dataset_download(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_download(config, workspace_root)
    print(result)


@dataset_app.command("normalize")
def dataset_normalize(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_normalize(config, workspace_root)
    print(result)


@dataset_app.command("merge")
def dataset_merge(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_merge(config, workspace_root)
    print(result)


@dataset_app.command("clean")
def dataset_clean(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_clean(config, workspace_root)
    print(result)


@dataset_app.command("split")
def dataset_split(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_split(config, workspace_root)
    print(result)


@dataset_app.command("annotate")
def dataset_annotate(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_annotate(config, workspace_root)
    print(result)


@dataset_app.command("build")
def dataset_build(config_name: str = "experiment/data_build_v1", conf_root: str = "conf", workspace_root: str = ".") -> None:
    config, _ = _load(config_name, conf_root)
    result = stage_build(config, workspace_root)
    print(result)


@train_app.command("prepare_views")
def train_prepare_views(config_name: str = "experiment/gemma_hf_qlora_pretrain", conf_root: str = "conf") -> None:
    experiment = load_pretraining_config(config_name=config_name, conf_root=conf_root)
    view_dir, manifests = prepare_views(experiment)
    print({"view_dir": str(view_dir), "views": manifests})


@train_app.command("sft")
def train_sft_command(config_name: str = "experiment/gemma_hf_qlora_pretrain", conf_root: str = "conf") -> None:
    experiment = load_pretraining_config(config_name=config_name, conf_root=conf_root)
    artifacts = train_sft(experiment)
    print(artifacts.model_dump(mode="json"))


@train_app.command("eval_offline")
def train_eval_offline_command(config_name: str = "experiment/gemma_hf_qlora_pretrain", conf_root: str = "conf") -> None:
    experiment = load_pretraining_config(config_name=config_name, conf_root=conf_root)
    artifacts = train_sft(experiment)
    summary = eval_offline(experiment, artifacts)
    print(summary.model_dump(mode="json"))


@prove_app.command("run")
def prove_run_command(config_name: str = "experiment/gemma_hf_qlora_beam_eval", conf_root: str = "conf") -> None:
    experiment = load_inference_config(config_name=config_name, conf_root=conf_root)
    print(run_proving(experiment))


@prove_app.command("eval")
def prove_eval_command(config_name: str = "experiment/gemma_hf_qlora_beam_eval", conf_root: str = "conf") -> None:
    experiment = load_inference_config(config_name=config_name, conf_root=conf_root)
    print(evaluate_proving_run(experiment))


@rl_app.command("online_prove")
def rl_online_prove_command(config_name: str = "experiment/gemma_hf_qlora_online_rl", conf_root: str = "conf") -> None:
    experiment = load_inference_config(config_name=config_name, conf_root=conf_root)
    print(run_online_rl(experiment))


@traj_app.command("export_examples")
def traj_export_examples_command(trajectory_dir: str, output_dir: str) -> None:
    print({"export_path": str(export_supervised_examples(trajectory_dir, output_dir))})


@experiment_app.command("run")
def experiment_run_command(config_name: str = "experiment/gemma_hf_qlora_online_rl", conf_root: str = "conf") -> None:
    experiment = load_inference_config(config_name=config_name, conf_root=conf_root)
    print(run_experiment(experiment))


if __name__ == "__main__":
    app()
