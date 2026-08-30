import subprocess
import sys


def test_main_help_is_available_without_loading_models():
    completed = subprocess.run(
        [sys.executable, "main.py", "--help"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert completed.returncode == 0, completed.stderr
    assert "--config" in completed.stdout
    assert "--dataset-root" in completed.stdout
    assert "--output-dir" in completed.stdout
    assert "--limit" in completed.stdout
    assert "--resume" in completed.stdout
    assert "--cache-only" in completed.stdout
    assert "--evaluate-only" in completed.stdout
    assert "--cache-provenance-commit" in completed.stdout
