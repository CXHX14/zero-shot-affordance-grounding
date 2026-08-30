import math
from pathlib import Path
import subprocess
import sys

import pytest

from tokag.paired_statistics import analyze_paired_rows, validate_paired_rows


def _rows():
    top1 = {
        "KLD": [2.0, 1.0, 3.0],
        "SIM": [0.1, 0.2, 0.3],
        "NSS": [1.0, 2.0, 3.0],
    }
    ltpa = {
        "KLD": [1.0, 1.0, 4.0],
        "SIM": [0.2, 0.2, 0.1],
        "NSS": [2.0, 2.0, 5.0],
    }
    return [
        {
            "sample_id": f"sample-{index}",
            "status": "valid",
            **{
                f"spatial_top1_{metric}": values[index]
                for metric, values in top1.items()
            },
            **{
                f"adjacent2_{metric}": values[index]
                for metric, values in ltpa.items()
            },
        }
        for index in range(3)
    ]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rows: rows.append(dict(rows[0])), "duplicate sample_id"),
        (lambda rows: rows[0].update(status="failed"), "not valid"),
        (lambda rows: rows[0].update(adjacent2_NSS=float("nan")), "finite"),
        (lambda rows: rows[0].pop("spatial_top1_SIM"), "missing metric"),
    ],
)
def test_paired_rows_reject_untrustworthy_pairings(mutate, message):
    rows = _rows()
    mutate(rows)

    with pytest.raises(ValueError, match=message):
        validate_paired_rows(rows)


def test_analysis_preserves_metric_direction_and_reports_effect_size():
    result = analyze_paired_rows(_rows(), iterations=2000, seed=42)

    kld = result["metrics"]["KLD"]
    nss = result["metrics"]["NSS"]
    assert kld["observed_delta"] == pytest.approx(0.0)
    assert (kld["wins"], kld["losses"], kld["ties"]) == (1, 1, 1)
    assert nss["top1_mean"] == pytest.approx(2.0)
    assert nss["ltpa_mean"] == pytest.approx(3.0)
    assert nss["observed_delta"] == pytest.approx(1.0)
    assert (nss["wins"], nss["losses"], nss["ties"]) == (2, 0, 1)
    assert nss["sign_test_p"] == pytest.approx(0.5)
    assert nss["cohen_dz"] == pytest.approx(1.0)
    assert math.isfinite(nss["wilcoxon_stat"])
    assert math.isfinite(nss["wilcoxon_p"])


def test_paired_bootstrap_is_deterministic_and_uses_all_samples():
    first = analyze_paired_rows(_rows(), iterations=1000, seed=42)
    second = analyze_paired_rows(_rows(), iterations=1000, seed=42)

    assert first == second
    assert first["num_samples"] == 3
    assert first["bootstrap_iterations"] == 1000
    assert first["seed"] == 42
    for metric in ("KLD", "SIM", "NSS"):
        summary = first["metrics"][metric]
        assert summary["ci_low"] <= summary["bootstrap_mean"] <= summary["ci_high"]


def test_significance_cli_runs_from_repository_root(tmp_path):
    metrics_path = tmp_path / "metrics.csv"
    keys = list(_rows()[0])
    metrics_path.write_text(
        ",".join(keys)
        + "\n"
        + "\n".join(
            ",".join(str(row[key]) for key in keys) for row in _rows()
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "statistics"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/analyze_paired_significance.py",
            "--metrics-csv",
            str(metrics_path),
            "--output-dir",
            str(output_dir),
            "--prefix",
            "test",
            "--iterations",
            "100",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert (output_dir / "test_significance.csv").is_file()
    assert (output_dir / "test_bootstrap.json").is_file()
    assert (output_dir / "test_per_sample_delta.csv").is_file()
