import shutil
import zipfile
from pathlib import Path

_SKIPPED = frozenset(
    {
        ".git",
        ".ipynb_checkpoints",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
)
# A fixed date and Unix attributes make the archive the same on every system.
_DATE = (1980, 1, 1, 0, 0, 0)
_UNIX = 3


def pack(directory: Path, archive: Path) -> None:
    """Write the files of ``directory`` into the zip file ``archive``.

    The same files always give the same archive, byte for byte, so its digest names its
    content. The environment of a model, caches and version control are left out.
    """
    files: list[tuple[str, Path]] = []
    for root, directories, names in directory.walk():
        directories[:] = [name for name in directories if name not in _SKIPPED]
        files += [
            ((root / name).relative_to(directory).as_posix(), root / name)
            for name in names
            if name not in _SKIPPED and not name.endswith(".pyc")
        ]
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, path in sorted(files):
            info = zipfile.ZipInfo(name, _DATE)
            info.create_system = _UNIX
            info.external_attr = 0o644 << 16
            info.file_size = path.stat().st_size
            with path.open("rb") as source, zipped.open(info, "w") as target:
                shutil.copyfileobj(source, target)


def unpack(archive: Path, directory: Path) -> None:
    """Write the files of the zip file ``archive`` into ``directory``."""
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(directory)
