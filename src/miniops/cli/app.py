import platform
from typing import Annotated

import typer

from miniops import __version__
from miniops.cli.config import config_app
from miniops.cli.doctor import doctor
from miniops.cli.env import env_app
from miniops.cli.init import init
from miniops.cli.new import new
from miniops.cli.registry import registry_app
from miniops.cli.train import train

app = typer.Typer(
    name="miniops",
    help="Lightweight, polars-native MLOps CLI.",
    no_args_is_help=True,
)
app.command("init")(init)
app.command("new")(new)
app.command("train")(train)
app.command("doctor")(doctor)
app.add_typer(config_app, name="config")
app.add_typer(env_app, name="env")
app.add_typer(registry_app, name="registry")


def _print_version(value: bool) -> None:
    """Print the short version string and stop, when ``--version`` is given."""
    if value:
        typer.echo(f"miniops {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the miniOPs version and exit.",
        ),
    ] = False,
) -> None:
    """Lightweight, polars-native MLOps CLI."""


@app.command("version")
def version_command() -> None:
    """Show detailed version information, useful for bug reports."""
    typer.echo(f"miniOPs       {__version__}")
    typer.echo(f"Python        {platform.python_version()} ({platform.python_implementation()})")
    typer.echo(f"OS            {platform.platform()}")
    typer.echo(f"Architecture  {platform.machine()}")
