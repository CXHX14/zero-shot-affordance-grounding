import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'audit_dataset_overlap', Path(__file__).resolve().parents[1] / 'scripts/audit_dataset_overlap.py'
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_cluster_bootstrap_keeps_actions_from_same_image_together():
    rows = []
    for i, delta in enumerate((0, 0, 3)):
        row = {'sample_id': str(i)}
        for metric in ('KLD', 'SIM', 'NSS'):
            row['spatial_top1_' + metric] = 1
            row['adjacent2_' + metric] = 1 + delta
        rows.append(row)
    result = audit.cluster_ci(rows, {str(i): 'same-image' for i in range(3)})
    assert result['num_image_clusters'] == 1
    for metric in ('KLD', 'SIM', 'NSS'):
        assert result['metrics'][metric]['ci_low'] == pytest.approx(1)
        assert result['metrics'][metric]['ci_high'] == pytest.approx(1)
