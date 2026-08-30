import csv
import json

from tokag.analysis import analyze_metrics


def _write_metrics(path):
    rows = [
        {
            "sample_id": "carry/skis/a.jpg", "action": "carry", "object": "skis",
            "status": "valid", "selected_token_index": "2", "selected_token_text": " base",
            "average_tokens_KLD": "2", "average_tokens_SIM": ".2", "average_tokens_NSS": ".5",
            "first_token_KLD": "1.5", "first_token_SIM": ".3", "first_token_NSS": ".7",
            "top5_tokens_KLD": "1.4", "top5_tokens_SIM": ".4", "top5_tokens_NSS": ".8",
            "spatial_top1_KLD": "1", "spatial_top1_SIM": ".5", "spatial_top1_NSS": "1",
        },
        {
            "sample_id": "carry/box/b.jpg", "action": "carry", "object": "box",
            "status": "valid", "selected_token_index": "0", "selected_token_text": " ",
            "average_tokens_KLD": "1", "average_tokens_SIM": ".4", "average_tokens_NSS": "1",
            "first_token_KLD": "1", "first_token_SIM": ".4", "first_token_NSS": "1",
            "top5_tokens_KLD": "1", "top5_tokens_SIM": ".4", "top5_tokens_NSS": "1",
            "spatial_top1_KLD": "2", "spatial_top1_SIM": ".2", "spatial_top1_NSS": ".5",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_analysis_writes_group_token_and_win_rate_artifacts(tmp_path):
    metrics = tmp_path / "metrics.csv"
    _write_metrics(metrics)

    summary = analyze_metrics(metrics, tmp_path / "analysis")

    assert summary["counts"]["valid"] == 2
    assert summary["win_rates"]["spatial_top1"]["KLD"] == 0.5
    with (tmp_path / "analysis" / "action_metrics.csv").open(encoding="utf-8") as stream:
        action = next(csv.DictReader(stream))
    assert action["group"] == "carry"
    assert float(action["spatial_top1_KLD"]) == 1.5
    with (tmp_path / "analysis" / "token_frequencies.csv").open(encoding="utf-8") as stream:
        tokens = list(csv.DictReader(stream))
    assert {row["token"] for row in tokens} == {"base", "<whitespace>"}
    assert (tmp_path / "analysis" / "benchmark_comparison.csv").is_file()
    assert (tmp_path / "analysis" / "figures" / "method_comparison.png").is_file()
    assert (tmp_path / "analysis" / "figures" / "nss_distribution.png").is_file()
    assert (tmp_path / "analysis" / "figures" / "token_frequency.png").is_file()
    assert json.loads((tmp_path / "analysis" / "analysis_summary.json").read_text())["counts"]["valid"] == 2
