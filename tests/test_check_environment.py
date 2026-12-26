"""Test the environment check by running it the same way a person would."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_environment.py"


def test_environment_check_succeeds() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "CUDA available:" in result.stdout
    assert "Everything works." in result.stdout
