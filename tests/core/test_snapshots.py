import os
import zipfile
from pathlib import Path

from miniops.core.snapshots import pack, unpack

CODE = {
    ".python-version": "3.12\n",
    "model.py": "class Churn: ...\n",
    "steps/scale.py": "SCALE = 2\n",
}
NOT_CODE = [
    ".venv/Lib/site.py",
    "__pycache__/model.cpython-312.pyc",
    "steps/__pycache__/scale.cpython-312.pyc",
    "steps/old.pyc",
    ".git/HEAD",
    ".pytest_cache/README.md",
    ".ipynb_checkpoints/notes.ipynb",
]


def a_model(directory: Path) -> Path:
    for name, text in CODE.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text, encoding="utf-8")
    for name in NOT_CODE:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text("not code", encoding="utf-8")
    return directory


def test_a_snapshot_holds_the_code_without_the_environment_and_the_caches(tmp_path: Path) -> None:
    pack(a_model(tmp_path / "churn"), tmp_path / "snapshot.zip")

    with zipfile.ZipFile(tmp_path / "snapshot.zip") as zipped:
        assert zipped.namelist() == sorted(CODE)


def test_the_same_files_give_the_same_archive(tmp_path: Path) -> None:
    model = a_model(tmp_path / "churn")
    pack(model, tmp_path / "first.zip")
    os.utime(model / "model.py", (0, 0))

    pack(model, tmp_path / "second.zip")

    assert (tmp_path / "first.zip").read_bytes() == (tmp_path / "second.zip").read_bytes()
    with zipfile.ZipFile(tmp_path / "second.zip") as zipped:
        info = zipped.getinfo("model.py")
        assert (info.date_time, info.create_system) == ((1980, 1, 1, 0, 0, 0), 3)


def test_a_snapshot_unpacks_into_the_same_files(tmp_path: Path) -> None:
    pack(a_model(tmp_path / "churn"), tmp_path / "snapshot.zip")

    unpack(tmp_path / "snapshot.zip", tmp_path / "copy")

    files = {
        path.relative_to(tmp_path / "copy").as_posix(): path.read_text(encoding="utf-8")
        for path in (tmp_path / "copy").rglob("*")
        if path.is_file()
    }
    assert files == CODE
