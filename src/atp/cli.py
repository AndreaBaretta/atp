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

app = typer.Typer(help="ATP dataset preparation CLI.")
dataset_app = typer.Typer(help="Dataset preparation stages.")
app.add_typer(dataset_app, name="dataset")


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


if __name__ == "__main__":
    app()
