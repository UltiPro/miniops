import sys
import zipfile
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from miniops.adapters.local.executor import LocalExecutor
from miniops.adapters.stores import open_stores
from miniops.cli import app, new
from miniops.config.project import find_project, init_project
from miniops.core import training
from miniops.core.entities import RunStatus
from miniops.core.errors import ConfigError, TrainingError
from miniops.core.registry import find_model

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    init_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    for module in (new, training):
        monkeypatch.setattr(module, "sync_environment", lambda directory: None)
    monkeypatch.setattr(training, "find_tool", lambda name: None)
    # The Python of the tests has miniOPs with the flavor, as the environment of a model does.
    monkeypatch.setattr(
        LocalExecutor, "for_model", classmethod(lambda cls, directory: cls(Path(sys.executable)))
    )
    created = runner.invoke(
        app, ["new", "churn", "--flavor", "sklearn", "--task", "binary_classification"]
    )
    assert created.exit_code == 0, created.output
    (tmp_path / "data").mkdir()
    pl.DataFrame({"age": [21, 35, 47, 52, 23, 61], "target": [0, 1, 0, 1, 0, 1]}).write_parquet(
        tmp_path / "data" / "train.parquet"
    )
    return tmp_path


def test_train_trains_the_model_in_its_environment_and_records_the_run(project: Path) -> None:
    result = runner.invoke(app, ["train", "churn"])

    assert result.exit_code == 0, result.output
    with open_stores(find_project(project)) as stores:
        [draft] = find_model(stores.metadata, "churn").versions
        [run] = stores.metadata.list_runs(draft.id)
        assert run.artifact is not None
        stores.artifacts.get(run.artifact, project / "model.zip")
    assert run.status is RunStatus.SUCCEEDED
    assert "Training churn 1.0.0 on data/train.parquet, seed 42, run" in result.stdout
    assert "INFO miniops.runner.jobs: Training model.py:Churn" in result.stdout
    assert result.stdout.splitlines()[-1] == f"Trained churn 1.0.0 in run {run.id}."
    with zipfile.ZipFile(project / "model.zip") as zipped:
        assert zipped.namelist() == ["model.skops"]


def test_a_failed_training_ends_with_its_reason(project: Path) -> None:
    model_toml = project / "models" / "churn" / "model.toml"
    model_toml.write_text(
        model_toml.read_text(encoding="utf-8").replace('target = "target"', 'target = "spend"'),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["train", "churn"])

    assert result.exit_code == 1
    assert isinstance(result.exception, TrainingError)
    assert str(result.exception).endswith(": The data has no target column 'spend'.")
    assert "Traceback" not in result.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["train", "Churn"],
        ["train", "churn", "--seed", "-1"],
        ["train", "churn", "--seed", "4294967296"],
    ],
)
def test_train_refuses_arguments_that_are_not_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    assert runner.invoke(app, arguments).exit_code == 2


def test_train_needs_a_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["train", "churn"])

    assert result.exit_code == 1
    assert isinstance(result.exception, ConfigError)
