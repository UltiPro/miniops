import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Self, override

from miniops.ports.executor import Executor
from miniops.tools import does_not_run


class LocalExecutor(Executor):
    """The executor of the ``local`` target: the runner in the environment of a model."""

    def __init__(self, python: Path) -> None:
        """Run jobs with ``python``, the interpreter of the environment of a model."""
        self.python = python

    @classmethod
    def for_model(cls, directory: Path) -> Self:
        """Run jobs in the environment of the model in ``directory``, its ``.venv``."""
        python = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        return cls(directory / ".venv" / python)

    @override
    def run(self, job: Path, log: Path, show: Callable[[str], None]) -> int:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        with log.open("w", encoding="utf-8", newline="\n") as file:
            try:
                process = subprocess.Popen(
                    [self.python, "-m", "miniops.runner", str(job)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=job.parent,
                    env=env,
                )
            except OSError as error:
                raise does_not_run(self.python, error) from error
            assert process.stdout is not None
            try:
                for raw in process.stdout:
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    file.write(f"{line}\n")
                    show(line)
                return process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
