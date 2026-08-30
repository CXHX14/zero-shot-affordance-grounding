from pathlib import Path


def test_setup_uses_checked_in_environment_without_defaults():
    script = Path("scripts/setup_environment.sh").read_text(encoding="utf-8")

    assert "environment.yml" in script
    assert "resolve_conda.sh" in script
    assert '"${conda_executable}" env create' in script


def test_environment_file_keeps_validated_core_versions():
    environment = Path("environment.yml").read_text(encoding="utf-8")

    assert "pytorch=2.5.1" in environment
    assert "pytorch-cuda=12.1" in environment
    assert "transformers==4.57.0" in environment
    assert "  - defaults" not in environment


def test_environment_audit_tolerates_missing_system_python():
    script = Path("scripts/check_environment.sh").read_text(encoding="utf-8")

    assert "command -v python" in script
    assert "shell python: not found" in script


def test_runtime_scripts_resolve_conda_without_shell_initialization():
    for path in (
        "scripts/smoke_test.sh",
        "scripts/run_full.sh",
        "scripts/run_ablation.sh",
        "scripts/run_hico_iif.sh",
    ):
        script = Path(path).read_text(encoding="utf-8")
        assert "resolve_conda.sh" in script
        assert '"${conda_executable}" run' in script
        assert "\nconda run" not in script


def test_conda_resolver_supports_explicit_and_miniconda_paths():
    script = Path("scripts/resolve_conda.sh").read_text(encoding="utf-8")

    assert "TOKAG_CONDA_EXE" in script
    assert 'command -v conda' in script
    assert '${HOME}/miniconda3/bin/conda' in script
