from pathlib import Path
from typing import Annotated

import typer

from miniops.adapters.local.executor import LocalExecutor
from miniops.adapters.stores import open_stores
from miniops.cli.arguments import model_name
from miniops.cli.paths import current_directory
from miniops.config.project import MODELS_DIR, find_project
from miniops.core.training import train_model


def train(
    model: Annotated[str, typer.Argument(callback=model_name, help="Name of the model.")],
    data: Annotated[
        Path | None, typer.Option(help="Parquet file to train on, instead of data in model.toml.")
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(min=0, max=2**32 - 1, help="Random seed, instead of seed in model.toml."),
    ] = None,
) -> None:
    """Train the draft of a model in its environment and record the run."""
    project = find_project(current_directory())
    executor = LocalExecutor.for_model(project.root / MODELS_DIR / model)
    with open_stores(project) as stores:
        training = train_model(
            stores.metadata,
            stores.artifacts,
            executor,
            project.root,
            model,
            data=data,
            seed=seed,
            show=typer.echo,
        )
    typer.echo(f"Trained {model} {training.version.number} in run {training.run.id}.")
