import sys
from pathlib import Path

import polars as pl
import pytest

from miniops.adapters.local.executor import LocalExecutor
from miniops.core.entities import Task
from miniops.runner.protocol import TrainJob, read_result, write_job
from miniops.templates import write_model_files

DATA = pl.DataFrame({"age": [21, 35, 47, 52, 23, 61], "churned": [0, 1, 0, 1, 0, 1]})
PYTHON = LocalExecutor(Path(sys.executable))


def a_job(directory: Path, target: str = "churned") -> Path:
    (directory / "model").mkdir()
    write_model_files(directory / "model", "churn", "sklearn", Task.BINARY_CLASSIFICATION)
    DATA.write_parquet(directory / "train.parquet")
    job = TrainJob(
        model="model",
        entrypoint="model.py:Churn",
        task=Task.BINARY_CLASSIFICATION,
        params={"n_estimators": 5, "random_state": 0},
        data="train.parquet",
        target=target,
        output="output",
        seed=0,
    )
    write_job(job, directory / "job.json")
    return directory / "job.json"


def test_the_runner_runs_and_what_it_reports_is_shown_and_logged(tmp_path: Path) -> None:
    shown: list[str] = []

    code = PYTHON.run(a_job(tmp_path), tmp_path / "train.log", shown.append)

    assert code == 0
    assert any("Training model.py:Churn" in line for line in shown)
    assert (tmp_path / "train.log").read_text(encoding="utf-8").splitlines() == shown
    assert read_result(tmp_path / "output" / "result.json").failure is None


def test_a_job_that_fails_ends_with_1_and_leaves_its_result(tmp_path: Path) -> None:
    code = PYTHON.run(a_job(tmp_path, target="spend"), tmp_path / "train.log", lambda line: None)

    assert code == 1
    failure = read_result(tmp_path / "output" / "result.json").failure
    assert failure is not None
    assert failure.type == "DataError"


def test_what_the_model_code_prints_arrives_as_it_is(tmp_path: Path) -> None:
    job = a_job(tmp_path)
    model = tmp_path / "model" / "model.py"
    model.write_text(
        model.read_text(encoding="utf-8").replace(
            "return Pipeline(", 'print("Mało danych 数据")\n        return Pipeline('
        ),
        encoding="utf-8",
    )
    shown: list[str] = []

    assert PYTHON.run(job, tmp_path / "train.log", shown.append) == 0

    assert "Mało danych 数据" in shown


def test_a_python_that_does_not_run_is_reported(tmp_path: Path) -> None:
    missing = LocalExecutor(tmp_path / "missing" / "python")

    with pytest.raises(OSError, match="does not run: "):
        missing.run(a_job(tmp_path), tmp_path / "train.log", lambda line: None)


def test_an_interrupt_stops_the_runner(tmp_path: Path) -> None:
    def interrupt(line: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        PYTHON.run(a_job(tmp_path), tmp_path / "train.log", interrupt)

    assert len((tmp_path / "train.log").read_text(encoding="utf-8").splitlines()) == 1


def test_a_model_is_trained_with_the_python_of_its_environment(tmp_path: Path) -> None:
    python = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"

    assert LocalExecutor.for_model(tmp_path).python == tmp_path / ".venv" / python
