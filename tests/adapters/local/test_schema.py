import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from miniops.adapters.local import schema
from miniops.adapters.local.metadata import SqliteMetadataStore
from miniops.core.entities import Model, ModelVersion, Run, Task
from miniops.core.errors import IncompatibleStoreError
from miniops.core.versions import FIRST_VERSION

NOW = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
MODEL = Model(
    id=uuid4(), name="churn", flavor="sklearn", task=Task.BINARY_CLASSIFICATION, created_at=NOW
)


def version_of(path: Path) -> int:
    with closing(sqlite3.connect(path)) as connection:
        return schema.schema_version(connection)


def tables_of(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {name for (name,) in rows}


def test_a_new_store_gets_the_newest_schema(tmp_path: Path) -> None:
    path = tmp_path / "metadata.db"

    SqliteMetadataStore(path).close()

    assert version_of(path) == len(schema.MIGRATIONS)
    assert tables_of(path) == {"models", "versions", "runs", "aliases"}
    assert list(tmp_path.iterdir()) == [path]


def test_reading_the_version_of_a_missing_store_does_not_create_it(tmp_path: Path) -> None:
    path = tmp_path / "metadata.db"

    assert schema.read_version(path) is None
    assert not path.exists()

    SqliteMetadataStore(path).close()
    assert schema.read_version(path) == schema.newest_version()


def test_an_older_store_is_upgraded_after_a_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "metadata.db"
    with SqliteMetadataStore(path) as store:
        store.add_model(MODEL)
    older = len(schema.MIGRATIONS)
    monkeypatch.setattr(
        schema, "MIGRATIONS", (*schema.MIGRATIONS, "CREATE TABLE deployments (id TEXT);")
    )

    with caplog.at_level(logging.INFO, logger="miniops"), SqliteMetadataStore(path) as store:
        assert store.list_models() == [MODEL]

    backup = tmp_path / f"metadata.db.v{older}.bak"
    assert caplog.messages == [
        f"Copied the store {path} to {backup} before upgrading its schema",
        f"The store {path} now has schema version {older + 1}",
    ]
    assert version_of(path) == older + 1
    assert "deployments" in tables_of(path)
    assert version_of(backup) == older
    assert "deployments" not in tables_of(backup)
    with SqliteMetadataStore(backup) as store:
        assert store.list_models() == [MODEL]


def test_a_run_from_the_first_schema_reads_back_after_the_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metadata.db"
    monkeypatch.setattr(schema, "MIGRATIONS", schema.MIGRATIONS[:1])
    version = ModelVersion(id=uuid4(), model_id=MODEL.id, number=FIRST_VERSION, created_at=NOW)
    with SqliteMetadataStore(path) as store:
        store.add_model(MODEL)
        store.add_version(version)
    run_id = uuid4()
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute(
            "INSERT INTO runs (id, version_id, status, started_at, miniops_version, params, "
            "metrics) VALUES (?, ?, 'running', ?, '0.1.0a1', '{}', '{}')",
            (str(run_id), str(version.id), NOW.isoformat(timespec="microseconds")),
        )
    monkeypatch.undo()

    with SqliteMetadataStore(path) as store:
        run = store.get_run(run_id)

    assert run == Run(id=run_id, version_id=version.id, started_at=NOW, miniops_version="0.1.0a1")


def test_a_failed_upgrade_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "metadata.db"
    with SqliteMetadataStore(path) as store:
        store.add_model(MODEL)
    older = len(schema.MIGRATIONS)
    broken = "CREATE TABLE deployments (id TEXT); CREATE TABLE models (id TEXT);"
    monkeypatch.setattr(schema, "MIGRATIONS", (*schema.MIGRATIONS, broken))

    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        SqliteMetadataStore(path)

    assert version_of(path) == older
    assert "deployments" not in tables_of(path)


def test_a_store_that_cannot_grow_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "metadata.db"
    too_big = "CREATE TABLE big (content); INSERT INTO big VALUES (zeroblob(5000000));"
    monkeypatch.setattr(schema, "MIGRATIONS", (too_big,))
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("PRAGMA max_page_count = 20")

        with pytest.raises(sqlite3.OperationalError, match="full"):
            schema.migrate(connection, path)

        assert schema.schema_version(connection) == 0


def test_a_store_from_a_newer_miniops_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "metadata.db"
    SqliteMetadataStore(path).close()
    newer = len(schema.MIGRATIONS) + 1
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"PRAGMA user_version = {newer}")

    with pytest.raises(IncompatibleStoreError, match="Upgrade miniOPs"):
        SqliteMetadataStore(path)

    # Windows refuses to delete a file that is still open, so this also proves it was closed.
    path.unlink()
