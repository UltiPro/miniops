import hashlib
import logging
import tempfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from miniops import __version__
from miniops.config.model import MODEL_FILE, ModelConfig, TrainSection, load_model_config
from miniops.config.project import MODELS_DIR
from miniops.core.entities import (
    ArtifactRef,
    DatasetRef,
    ModelVersion,
    Run,
    RunEnvironment,
    RunStatus,
    VersionStatus,
)
from miniops.core.environments import sync_environment
from miniops.core.errors import (
    ConfigError,
    InvalidStateError,
    NotFoundError,
    ProtocolError,
    TrainingError,
    describe,
)
from miniops.core.registry import CatalogEntry, find_model, register_model
from miniops.core.snapshots import pack, unpack
from miniops.ports.artifacts import ArtifactStore
from miniops.ports.executor import Executor
from miniops.ports.metadata import MetadataStore
from miniops.runner.protocol import MODEL_DIR, RESULT_FILE, TrainJob, read_result, write_job
from miniops.tools import find_tool, git_commit, git_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Training:
    """A training that succeeded: the draft it trained and its run."""

    version: ModelVersion
    run: Run


def train_model(
    metadata: MetadataStore,
    artifacts: ArtifactStore,
    executor: Executor,
    root: Path,
    name: str,
    *,
    data: Path | None = None,
    seed: int | None = None,
    show: Callable[[str], None],
) -> Training:
    """Train the draft of a model in its environment and record the run.

    ``root`` is the directory of the project. ``data`` and ``seed`` replace those of the
    ``[train]`` table of ``model.toml``. A model directory that the store does not know yet,
    as in a fresh clone, is registered first. The runner trains a copy of the snapshot of
    the model directory, and ``show`` gets what the training reports, line by line.

    Raises:
        ConfigError: If ``model.toml`` is missing, not valid or does not fit the model.
        NotFoundError: If the model directory, its ``pyproject.toml`` or the data is missing.
        InvalidStateError: If the model has no draft to train, or several.
        ToolError: If uv cannot sync the environment of the model.
        TrainingError: If the training failed. Its run says why.
        OSError: If the runner does not start, or a file cannot be read or stored.
    """
    directory = root / MODELS_DIR / name
    if not directory.is_dir():
        raise NotFoundError(f"There is no model directory {directory}.")
    config = load_model_config(directory)
    _data_file(root, data, _settings(directory, name, config).data)
    entry, draft = _draft(metadata, directory, name, config, show)
    sync_environment(directory)
    with tempfile.TemporaryDirectory(prefix="miniops-", ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        code = work / "model"
        snapshot = work / "snapshot.zip"
        pack(directory, snapshot)
        stored = artifacts.put(snapshot, f"snapshots/{_digest(snapshot)}.zip")
        unpack(snapshot, code)
        # The copy is what trains, even if model.toml changed while uv synced.
        config = load_model_config(code)
        settings = _settings(directory, name, config)
        source = _data_file(root, data, settings.data)
        chosen = settings.seed if seed is None else seed
        job = work / "job.json"
        write_job(
            TrainJob(
                model=code.name,
                entrypoint=config.model.entrypoint,
                task=entry.model.task,
                params=config.params,
                data=source.as_posix(),
                target=settings.target,
                output="output",
                seed=chosen,
            ),
            job,
        )
        dataset = DatasetRef(uri=_uri(root, source), fingerprint=_digest(source))
        author, commit = _git(root)
        lock = code / "uv.lock"
        run = Run(
            id=uuid4(),
            version_id=draft.id,
            started_at=datetime.now(UTC),
            miniops_version=__version__,
            params=config.params,
            dataset=dataset,
            snapshot=stored,
            lock_digest=_digest(lock) if lock.is_file() else None,
            code_commit=commit,
            author=author,
            seed=chosen,
        )
        metadata.add_run(run)
        try:
            show(f"Training {name} {draft.number} on {dataset.uri}, seed {chosen}, run {run.id}")
            finished = _finish(run, artifacts, work, executor.run(job, work / "train.log", show))
            metadata.update_run(finished)
        except BaseException as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            log = None
            with suppress(OSError):
                log = _stored_log(artifacts, work, run)
            metadata.update_run(
                run.finish(
                    RunStatus.INTERRUPTED if interrupted else RunStatus.FAILED,
                    datetime.now(UTC),
                    log=log,
                    error="The training was interrupted." if interrupted else _message(error),
                )
            )
            raise
    if finished.status is not RunStatus.SUCCEEDED:
        raise TrainingError(
            f"The training of {name} {draft.number} failed in run {run.id}: {finished.error}"
        )
    return Training(version=draft, run=finished)


def _settings(directory: Path, name: str, config: ModelConfig) -> TrainSection:
    path = directory / MODEL_FILE
    if config.model.name != name:
        raise ConfigError(
            f"{path} names the model {config.model.name!r}, but its directory is {name!r}."
        )
    if config.train is None:
        raise ConfigError(f"{path} has no [train] table, so the target column is not known.")
    return config.train


def _data_file(root: Path, given: Path | None, configured: str | None) -> Path:
    if given is not None:
        path = given.resolve()
    elif configured is not None:
        path = (root / configured).resolve()
    else:
        raise ConfigError(
            "There is no data to train on. Name a Parquet file with --data, or as data in the "
            "[train] table of model.toml."
        )
    if not path.is_file():
        raise NotFoundError(f"There is no data file {path}.")
    return path


def _draft(
    metadata: MetadataStore,
    directory: Path,
    name: str,
    config: ModelConfig,
    show: Callable[[str], None],
) -> tuple[CatalogEntry, ModelVersion]:
    flavor, task = config.model.flavor, config.model.task
    if metadata.get_model(name) is None:
        draft = register_model(metadata, name, flavor, task)
        show(f"Registered the model {name!r} from {directory} with the draft {draft.number}")
    entry = find_model(metadata, name)
    if (entry.model.flavor, entry.model.task) != (flavor, task):
        raise ConfigError(
            f"{directory / MODEL_FILE} has the flavor {flavor} and the task {task}, but the "
            f"model {name!r} has the flavor {entry.model.flavor} and the task {entry.model.task}."
        )
    drafts = [version for version in entry.versions if version.status is VersionStatus.DRAFT]
    if not drafts:
        raise InvalidStateError(f"The model {name!r} has no draft to train.")
    if len(drafts) > 1:
        numbers = ", ".join(str(version.number) for version in drafts)
        raise InvalidStateError(f"The model {name!r} has several drafts: {numbers}.")
    return entry, drafts[0]


def _finish(run: Run, artifacts: ArtifactStore, work: Path, code: int) -> Run:
    log = _stored_log(artifacts, work, run)
    output = work / "output"
    try:
        result = read_result(output / RESULT_FILE)
    except FileNotFoundError:
        error = f"The runner ended with exit code {code} and left no result."
        return run.finish(RunStatus.FAILED, datetime.now(UTC), log=log, error=error)
    except ProtocolError as problem:
        return run.finish(RunStatus.FAILED, datetime.now(UTC), log=log, error=str(problem))
    environment = RunEnvironment(**result.environment.model_dump())
    if result.failure is not None:
        failure = result.failure
        error = failure.message if failure.reported else f"{failure.type}: {failure.message}"
        return run.finish(
            RunStatus.FAILED, datetime.now(UTC), environment=environment, log=log, error=error
        )
    model = work / "model.zip"
    pack(output / MODEL_DIR, model)
    return run.finish(
        RunStatus.SUCCEEDED,
        datetime.now(UTC),
        artifact=artifacts.put(model, f"runs/{run.id}/model.zip"),
        signature=result.signature,
        environment=environment,
        trusted_types=result.untrusted_types,
        log=log,
    )


def _stored_log(artifacts: ArtifactStore, work: Path, run: Run) -> ArtifactRef | None:
    log = work / "train.log"
    return artifacts.put(log, f"runs/{run.id}/train.log") if log.is_file() else None


def _git(root: Path) -> tuple[str | None, str | None]:
    """Return the author of a run and the commit of the project."""
    git = find_tool("git")
    if git is None:
        return None, None
    try:
        name, email = git_config(git, "user.name"), git_config(git, "user.email")
        commit = git_commit(git, root)
    except OSError as error:
        logger.warning("git did not tell the author and the commit of the run: %s", describe(error))
        return None, None
    author = " ".join(part for part in (name, f"<{email}>" if email else None) if part)
    return author or None, commit


def _uri(root: Path, path: Path) -> str:
    # Relative to the project, the path is the same on every machine.
    root = root.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _message(error: BaseException) -> str:
    if isinstance(error, OSError):
        return describe(error)
    return f"{type(error).__name__}: {error}"
