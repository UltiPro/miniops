from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class Executor(Protocol):
    """Runs a job of the runner on a target: in a subprocess, a container or a cloud job."""

    def run(self, job: Path, log: Path, show: Callable[[str], None]) -> int:
        """Run the job in the ``job`` file and return the exit code of the runner.

        The output of the runner goes to the file ``log`` and, line by line, to ``show``. The
        result file is in the output directory of the job when the runner left one. An
        executor never touches the metadata store: the host reads the result file and records
        what it says.

        Raises:
            OSError: If the runner cannot be started.
        """
