import numpy as np

from tokag.cache import AttentionRecord
from tokag.configuration import ExperimentConfig


def test_experimental_record_uses_shared_refinement_postprocess_and_metrics(tmp_path):
    from tokag.experimental_evaluation import evaluate_experimental_record

    maps = np.arange(8 * 2 * 2, dtype=np.float32).reshape(8, 2, 2) + 1.0
    mask = np.ones((2, 2), dtype=np.float32)
    record = AttentionRecord(
        sample_id="hold/knife/knife_001.jpg",
        fingerprint="a" * 64,
        token_maps=maps,
        object_probability=np.array([[0.9, 0.7], [0.2, 0.1]], dtype=np.float32),
        object_mask=mask,
        token_ids=np.arange(8, dtype=np.int64),
        token_texts=("The", " sharp", " blade", " of", " the", " knife", " is", "."),
        token_scores=maps.sum(axis=(1, 2)),
        generated_sentence="The sharp blade of the knife is.",
        metadata={},
    )
    gt = np.array([[0.0, 1.0, 1.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32)
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "AGD20K"), output_dir=str(tmp_path / "results")
    )

    results = evaluate_experimental_record(record, gt, config)

    assert len(results) == 21
    assert all(result.heatmap.shape == gt.shape for result in results.values())
    assert all(set(result.metrics) == {"KLD", "SIM", "NSS"} for result in results.values())
    assert all(result.runtime_seconds >= 0 for result in results.values())
