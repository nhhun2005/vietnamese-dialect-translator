"""Start the backend from the repository with uv on Windows, macOS, or Linux."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("Install uv and make sure it is on your PATH.")

    command = [uv, "run", "--no-project", "--python", "3.13"]
    if sys.platform != "darwin":
        command.extend(
            [
                "--index",
                "https://download.pytorch.org/whl/cpu",
                "--index-strategy",
                "unsafe-first-match",
            ]
        )
    command.extend(
        [
            "--with-requirements",
            "requirements.txt",
            "python",
            "-B",
            "-m",
            "uvicorn",
            "app.main:app",
            *sys.argv[1:],
        ]
    )
    backend = Path(__file__).resolve().parent
    if os.name == "posix":
        os.chdir(backend)
        os.execv(uv, command)

    try:
        return subprocess.run(command, cwd=backend, check=False).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
