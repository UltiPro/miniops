import hashlib
import logging
import re
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import polars as pl
import pytest

from miniops import __version__
from miniops.adapters.stores import Stores, open_stores
from miniops.config.project import Project, init_project
from miniops.core import training
from miniops.core.entities import (
    ArtifactRef,
    Column,
    DatasetRef,
    ModelVersion,
    Run,
    RunEnvironment,
    RunStatus,
    Signature,
    Task,
)
from miniops.core.errors import (
    ConfigError,
    InvalidStateError,
    NotFoundError,
    ToolError,
    TrainingError,
)
from miniops.core.registry import create_model, find_model
from miniops.core.training import Training, train_model
from miniops.core.versions import FIRST_VERSION, SemVer
from miniops.runner.protocol import Environment, Failure, Result, TrainJob, read_job, write_result
from miniops.templates import write_model_files

DATA = pl.DataFrame({"age": [21, 35, 47, 52], "target": [0, 1, 0, 1]})
ENVIRONMENT = Environment(
    miniops="0.1.0a1", python="3.12.16", platform="Linux-6.8-x86_64", machine="x86_64"
)
RESULT = Result(
    environment=ENVIRONMENT,
    signature=Signature(inputs=(Column("age", "Int64"),), outputs=(Column("prediction", "Int64"),)),
    files=("model.skops",),
    untrusted_types=("sklearn.tree._tree.Tree",),
)


class FakeRunner:
    def __init__(self, result: Result | None = RESULT, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.jobs: list[TrainJob] = []
        self.code: list[str] = []

    def run(self, job: Path, log: Path, show: Callable[[str], None]) -> int:
        found = read_job(job)
        self.jobs.append(found)
        model = job.parent / found.model
        self.code = sorted(
            path.relative_to(model).as_posix() for path in model.rglob("*") if path.is_file()
        )
        log.write_text("Training\n", encoding="utf-8")
        show("Training")
        if self.error is not None:
            raise self.error
        if self.result is None:
            return 3
        output = job.parent / found.output
        (output / "model").mkdir(parents=True)
        (output / "model" / "model.skops").write_bytes(b"a model")
        write_result(self.result, output / "result.json")
        return 0 if self.result.failure is None else 1


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    (tmp_path / "project" / "data").mkdir(parents=True)
    DATA.write_parquet(tmp_path / "project" / "data" / "train.parquet")
    monkeypatch.setattr(training, "sync_environment", lambda directory: None)
    monkeypatch.setattr(training, "find_tool", lambda name: None)
    return init_project(tmp_path / "project")


@pytest.fixture
def stores(project: Project) -> Iterator[Stores]:
    with open_stores(project) as opened:
        directory = project.root / "models" / "churn"
        create_model(opened.metadata, directory, "churn", "sklearn", Task.BINARY_CLASSIFICATION)
        yield opened


def train(
    project: Project,
    stores: Stores,
    runner: FakeRunner,
    *,
    data: Path | None = None,
    seed: int | None = None,
    show: Callable[[str], None] = lambda line: None,
) -> Training:
    return train_model(
        stores.metadata,
        stores.artifacts,
        runner,
        project.root,
        "churn",
        data=data,
        seed=seed,
        show=show,
    )


def runs_of(stores: Stores) -> list[Run]:
    [draft] = find_model(stores.metadata, "churn").versions
    return list(stores.metadata.list_runs(draft.id))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stored(stores: Stores, ref: ArtifactRef | None, path: Path) -> Path:
    assert ref is not None
    stores.artifacts.get(ref, path)
    return path


def edit(path: Path, old: str, new: str) -> None:
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_a_training_records_its_run_with_what_it_takes_to_repeat_it(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    identity = {"user.name": "Ada Lovelace", "user.email": "ada@example.com"}
    monkeypatch.setattr(training, "find_tool", lambda name: Path("/tools/git"))
    monkeypatch.setattr(training, "git_config", lambda git, key: identity[key])
    monkeypatch.setattr(training, "git_commit", lambda git, directory: "5d73e7c")
    directory = project.root / "models" / "churn"
    (directory / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    data = project.root / "data" / "train.parquet"
    runner = FakeRunner()
    shown: list[str] = []

    done = train(project, stores, runner, show=shown.append)

    run = done.run
    assert done.version.number == FIRST_VERSION
    assert stores.metadata.get_run(run.id) == run
    assert (run.status, run.version_id, run.error) == (RunStatus.SUCCEEDED, done.version.id, None)
    assert (run.miniops_version, run.seed, run.params) == (__version__, 42, {"n_estimators": 100})
    assert (run.author, run.code_commit) == ("Ada Lovelace <ada@example.com>", "5d73e7c")
    assert run.dataset == DatasetRef(uri="data/train.parquet", fingerprint=digest(data))
    assert run.lock_digest == digest(directory / "uv.lock")
    assert run.environment == RunEnvironment(**ENVIRONMENT.model_dump())
    assert run.signature == RESULT.signature
    assert run.trusted_types == ("sklearn.tree._tree.Tree",)
    assert run.snapshot is not None
    assert run.snapshot.key == f"snapshots/{run.snapshot.digest}.zip"
    with zipfile.ZipFile(stored(stores, run.artifact, tmp_path / "model.zip")) as zipped:
        assert zipped.read("model.skops") == b"a model"
    log = stored(stores, run.log, tmp_path / "train.log")
    assert log.read_text(encoding="utf-8") == "Training\n"
    assert runner.jobs == [
        TrainJob(
            model="model",
            entrypoint="model.py:Churn",
            task=Task.BINARY_CLASSIFICATION,
            params={"n_estimators": 100},
            data=data.as_posix(),
            target="target",
            output="output",
            seed=42,
        )
    ]
    assert shown == [
        f"Training churn 1.0.0 on data/train.parquet, seed 42, run {run.id}",
        "Training",
    ]


def test_the_runner_trains_a_copy_of_the_code_without_the_environment(
    project: Project, stores: Stores
) -> None:
    directory = project.root / "models" / "churn"
    (directory / ".venv").mkdir()
    (directory / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    before = sorted(directory.rglob("*"))
    runner = FakeRunner()

    train(project, stores, runner)

    assert runner.code == [".python-version", "model.py", "model.toml", "pyproject.toml"]
    assert sorted(directory.rglob("*")) == before


def test_data_and_a_seed_given_for_one_training_replace_those_of_model_toml(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    DATA.write_parquet(tmp_path / "elsewhere" / "december.parquet")
    monkeypatch.chdir(tmp_path / "elsewhere")
    runner = FakeRunner()

    run = train(project, stores, runner, data=Path("december.parquet"), seed=7).run

    december = (tmp_path / "elsewhere" / "december.parquet").as_posix()
    assert run.seed == runner.jobs[0].seed == 7
    assert run.dataset == DatasetRef(uri=december, fingerprint=digest(Path(december)))
    assert runner.jobs[0].data == december


def test_a_model_directory_that_the_store_does_not_know_is_registered_first(
    project: Project,
) -> None:
    directory = project.root / "models" / "churn"
    directory.mkdir(parents=True)
    write_model_files(directory, "churn", "sklearn", Task.REGRESSION)
    shown: list[str] = []

    with open_stores(project) as stores:
        done = train(project, stores, FakeRunner(), show=shown.append)
        entry = find_model(stores.metadata, "churn")

    assert entry.model.task is Task.REGRESSION
    assert entry.versions == [done.version]
    assert shown[0] == f"Registered the model 'churn' from {directory} with the draft 1.0.0"


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        (
            "binary_classification",
            "regression",
            "has the flavor sklearn and the task regression, but the model 'churn' has the "
            "flavor sklearn and the task binary_classification",
        ),
        ('name = "churn"', 'name = "fraud"', "names the model 'fraud', but its directory is"),
        ("[train]", "[ignored]", "ignored: Extra inputs are not permitted"),
        ('data = "data/train.parquet"\n', "", "There is no data to train on"),
    ],
)
def test_a_model_toml_that_does_not_fit_is_refused_before_anything_is_recorded(
    project: Project, stores: Stores, old: str, new: str, problem: str
) -> None:
    edit(project.root / "models" / "churn" / "model.toml", old, new)

    with pytest.raises(ConfigError, match=problem):
        train(project, stores, FakeRunner())

    assert runs_of(stores) == []


def test_a_model_toml_without_a_train_table_does_not_name_the_target(
    project: Project, stores: Stores
) -> None:
    model_toml = project.root / "models" / "churn" / "model.toml"
    model_toml.write_text(
        model_toml.read_text(encoding="utf-8").split("[train]")[0], encoding="utf-8"
    )

    with pytest.raises(ConfigError, match=r"has no \[train\] table"):
        train(project, stores, FakeRunner())


def test_data_that_is_not_there_is_not_found(project: Project, stores: Stores) -> None:
    (project.root / "data" / "train.parquet").unlink()

    with pytest.raises(NotFoundError, match="There is no data file"):
        train(project, stores, FakeRunner())
    with pytest.raises(NotFoundError, match="There is no data file"):
        train(project, stores, FakeRunner(), data=project.root / "missing.parquet")

    assert runs_of(stores) == []


def test_a_model_directory_that_is_not_there_is_not_found(project: Project, stores: Stores) -> None:
    with pytest.raises(NotFoundError, match="There is no model directory"):
        train_model(
            stores.metadata,
            stores.artifacts,
            FakeRunner(),
            project.root,
            "fraud",
            show=lambda line: None,
        )


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (
            Failure(type="DataError", message="The data has no rows.", reported=True),
            "The data has no rows.",
        ),
        (
            Failure(type="ValueError", message="Input contains NaN.", reported=False),
            "ValueError: Input contains NaN.",
        ),
    ],
)
def test_a_failed_training_is_recorded_with_its_reason(
    project: Project, stores: Stores, failure: Failure, error: str
) -> None:
    runner = FakeRunner(Result(environment=ENVIRONMENT, failure=failure))

    with pytest.raises(TrainingError, match=rf"failed in run .+: {re.escape(error)}$"):
        train(project, stores, runner)

    [run] = runs_of(stores)
    assert (run.status, run.error) == (RunStatus.FAILED, error)
    assert run.environment == RunEnvironment(**ENVIRONMENT.model_dump())
    assert (run.artifact, run.signature) == (None, None)
    assert run.log is not None


class DamagingRunner(FakeRunner):
    def run(self, job: Path, log: Path, show: Callable[[str], None]) -> int:
        code = super().run(job, log, show)
        (job.parent / "output" / "result.json").write_text("{", encoding="utf-8")
        return code


@pytest.mark.parametrize(
    ("runner", "problem"),
    [
        (FakeRunner(result=None), "The runner ended with exit code 3 and left no result."),
        (DamagingRunner(), "is not a result file of miniOPs"),
    ],
)
def test_a_runner_that_leaves_no_result_that_can_be_read_has_failed(
    project: Project, stores: Stores, runner: FakeRunner, problem: str
) -> None:
    with pytest.raises(TrainingError, match=problem):
        train(project, stores, runner)

    [run] = runs_of(stores)
    assert run.status is RunStatus.FAILED
    assert run.error is not None
    assert problem in run.error
    assert run.log is not None


def test_an_interrupted_training_is_recorded_as_interrupted(
    project: Project, stores: Stores
) -> None:
    with pytest.raises(KeyboardInterrupt):
        train(project, stores, FakeRunner(error=KeyboardInterrupt()))

    [run] = runs_of(stores)
    assert (run.status, run.error) == (RunStatus.INTERRUPTED, "The training was interrupted.")
    assert run.finished_at is not None
    assert run.log is not None


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OSError("python does not run: not found"), "python does not run: not found"),
        (RuntimeError("the pipe broke"), "RuntimeError: the pipe broke"),
    ],
)
def test_a_runner_that_breaks_fails_its_run(
    project: Project, stores: Stores, error: Exception, message: str
) -> None:
    with pytest.raises(type(error)):
        train(project, stores, FakeRunner(error=error))

    [run] = runs_of(stores)
    assert (run.status, run.error) == (RunStatus.FAILED, message)


def test_a_model_that_cannot_be_stored_fails_its_run(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    put = stores.artifacts.put

    def full(source: Path, key: str) -> ArtifactRef:
        if key.endswith("model.zip"):
            raise OSError(28, "No space left on device", str(source))
        return put(source, key)

    monkeypatch.setattr(stores.artifacts, "put", full)

    with pytest.raises(OSError, match="No space left on device"):
        train(project, stores, FakeRunner())

    [run] = runs_of(stores)
    assert run.status is RunStatus.FAILED
    assert run.error is not None
    assert run.error.startswith("No space left on device: ")
    assert run.log is not None


def test_the_same_code_is_stored_once(project: Project, stores: Stores) -> None:
    first = train(project, stores, FakeRunner()).run
    second = train(project, stores, FakeRunner()).run

    assert first.id != second.id
    assert first.snapshot == second.snapshot
    assert len(list((project.root / ".miniops" / "artifacts" / "snapshots").iterdir())) == 1


@pytest.mark.parametrize(
    ("name", "email", "author"),
    [
        ("Ada", None, "Ada"),
        (None, "ada@example.com", "<ada@example.com>"),
        (None, None, None),
    ],
)
def test_the_author_is_what_git_knows_of_one(
    project: Project,
    stores: Stores,
    monkeypatch: pytest.MonkeyPatch,
    name: str | None,
    email: str | None,
    author: str | None,
) -> None:
    identity = {"user.name": name, "user.email": email}
    monkeypatch.setattr(training, "find_tool", lambda tool: Path("/tools/git"))
    monkeypatch.setattr(training, "git_config", lambda git, key: identity[key])
    monkeypatch.setattr(training, "git_commit", lambda git, directory: None)

    assert train(project, stores, FakeRunner()).run.author == author


def test_git_that_fails_leaves_the_run_without_an_author_and_a_commit(
    project: Project,
    stores: Stores,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(git: Path, key: str) -> str:
        raise OSError("/tools/git did not answer within 10 seconds.")

    monkeypatch.setattr(training, "find_tool", lambda name: Path("/tools/git"))
    monkeypatch.setattr(training, "git_config", broken)

    with caplog.at_level(logging.WARNING, logger="miniops"):
        run = train(project, stores, FakeRunner()).run

    assert (run.author, run.code_commit) == (None, None)
    assert "git did not tell the author and the commit of the run" in caplog.text


def test_a_model_without_exactly_one_draft_is_not_trained(project: Project, stores: Stores) -> None:
    entry = find_model(stores.metadata, "churn")
    second = ModelVersion(
        id=uuid4(),
        model_id=entry.model.id,
        number=SemVer(2, 0, 0),
        created_at=entry.model.created_at,
    )
    stores.metadata.add_version(second)

    with pytest.raises(InvalidStateError, match=r"several drafts: 2\.0\.0, 1\.0\.0"):
        train(project, stores, FakeRunner())

    stores.metadata.delete_version(second.id)
    stores.metadata.delete_version(entry.versions[0].id)
    with pytest.raises(InvalidStateError, match="has no draft to train"):
        train(project, stores, FakeRunner())


def test_the_environment_is_synced_before_the_training(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class Recording(FakeRunner):
        def run(self, job: Path, log: Path, show: Callable[[str], None]) -> int:
            events.append("train")
            return super().run(job, log, show)

    def sync(directory: Path) -> None:
        events.append(f"sync {directory.name}")

    monkeypatch.setattr(training, "sync_environment", sync)

    train(project, stores, Recording())

    assert events == ["sync churn", "train"]


def test_what_trains_is_the_code_and_the_lock_as_they_are_after_the_sync(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = project.root / "models" / "churn"

    def sync(synced: Path) -> None:
        edit(synced / "model.toml", "n_estimators = 100", "n_estimators = 7")
        (synced / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    monkeypatch.setattr(training, "sync_environment", sync)
    runner = FakeRunner()

    run = train(project, stores, runner).run

    assert run.params == runner.jobs[0].params == {"n_estimators": 7}
    assert run.lock_digest == digest(directory / "uv.lock")


def test_a_model_whose_environment_cannot_be_synced_is_not_trained(
    project: Project, stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(directory: Path) -> None:
        raise ToolError("uv was not found.")

    monkeypatch.setattr(training, "sync_environment", fail)

    with pytest.raises(ToolError, match="uv was not found"):
        train(project, stores, FakeRunner())

    assert runs_of(stores) == []
