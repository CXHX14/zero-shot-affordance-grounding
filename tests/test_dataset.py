from pathlib import Path

import pytest

from tokag.dataset import (
    DatasetValidationError,
    scan_agd20k_unseen,
    scan_dataset,
    scan_hico_iif,
)


def _touch_sample(root: Path, action: str, object_name: str, filename: str) -> None:
    image = root / "Unseen" / "testset" / "egocentric" / action / object_name / filename
    gt = root / "Unseen" / "testset" / "GT" / action / object_name / Path(filename).with_suffix(".png")
    image.parent.mkdir(parents=True, exist_ok=True)
    gt.parent.mkdir(parents=True, exist_ok=True)
    image.touch()
    gt.touch()


def _touch_hico_sample(root: Path, action: str, object_name: str, filename: str) -> None:
    image = root / "dataset" / "testset" / "egocentric" / action / object_name / filename
    gt = root / "dataset" / "testset" / "GT" / action / object_name / Path(filename).with_suffix(".png")
    image.parent.mkdir(parents=True, exist_ok=True)
    gt.parent.mkdir(parents=True, exist_ok=True)
    image.touch()
    gt.touch()


def test_scanner_returns_stable_sorted_samples_with_matching_ground_truth(tmp_path):
    _touch_sample(tmp_path, "sit_on", "chair", "chair_002.jpg")
    _touch_sample(tmp_path, "cut_with", "knife", "knife_010.jpeg")
    _touch_sample(tmp_path, "cut_with", "knife", "knife_001.jpg")
    ignored = tmp_path / "Unseen" / "testset" / "egocentric" / "cut_with" / "knife" / "notes.txt"
    ignored.write_text("not an image", encoding="utf-8")

    samples = scan_agd20k_unseen(tmp_path)

    assert [sample.sample_id for sample in samples] == [
        "cut_with/knife/knife_001.jpg",
        "cut_with/knife/knife_010.jpeg",
        "sit_on/chair/chair_002.jpg",
    ]
    assert samples[0].action == "cut_with"
    assert samples[0].object_name == "knife"
    assert samples[0].image_path.name == "knife_001.jpg"
    assert samples[0].gt_path.name == "knife_001.png"


def test_scanner_rejects_missing_dataset_root(tmp_path):
    with pytest.raises(DatasetValidationError, match="egocentric directory does not exist"):
        scan_agd20k_unseen(tmp_path / "missing")


def test_scanner_reports_every_missing_ground_truth_before_inference(tmp_path):
    image_dir = tmp_path / "Unseen" / "testset" / "egocentric" / "cut_with" / "knife"
    image_dir.mkdir(parents=True)
    (image_dir / "knife_001.jpg").touch()
    (image_dir / "knife_002.jpg").touch()

    with pytest.raises(DatasetValidationError) as exc_info:
        scan_agd20k_unseen(tmp_path)

    message = str(exc_info.value)
    assert "2 image(s) are missing ground truth" in message
    assert "knife_001.png" in message
    assert "knife_002.png" in message


def test_scanner_rejects_an_empty_unseen_split(tmp_path):
    (tmp_path / "Unseen" / "testset" / "egocentric").mkdir(parents=True)
    (tmp_path / "Unseen" / "testset" / "GT").mkdir(parents=True)

    with pytest.raises(DatasetValidationError, match="no image samples"):
        scan_agd20k_unseen(tmp_path)


def test_hico_scanner_uses_official_layout_and_stable_sample_ids(tmp_path):
    _touch_hico_sample(tmp_path, "hold", "cup", "cup_010.jpg")
    _touch_hico_sample(tmp_path, "cut_with", "knife", "knife_002.png")

    samples = scan_hico_iif(tmp_path)

    assert [sample.sample_id for sample in samples] == [
        "cut_with/knife/knife_002.png",
        "hold/cup/cup_010.jpg",
    ]
    assert samples[0].gt_path == (
        tmp_path / "dataset" / "testset" / "GT" / "cut_with" / "knife" / "knife_002.png"
    )


def test_hico_scanner_rejects_missing_ground_truth(tmp_path):
    image = tmp_path / "dataset" / "testset" / "egocentric" / "hold" / "cup" / "cup_001.jpg"
    image.parent.mkdir(parents=True)
    image.touch()

    with pytest.raises(DatasetValidationError, match="1 image.*missing ground truth"):
        scan_hico_iif(tmp_path)


def test_hico_scanner_accepts_only_explicit_missing_gt_exclusions(tmp_path):
    _touch_hico_sample(tmp_path, "hold", "cup", "cup_001.jpg")
    missing = tmp_path / "dataset" / "testset" / "egocentric" / "hold" / "knife" / "knife_002.jpg"
    missing.parent.mkdir(parents=True)
    missing.touch()

    samples = scan_hico_iif(
        tmp_path, excluded_sample_ids=("hold/knife/knife_002.jpg",)
    )

    assert [sample.sample_id for sample in samples] == ["hold/cup/cup_001.jpg"]
    with pytest.raises(DatasetValidationError, match="missing ground truth"):
        scan_hico_iif(
            tmp_path, excluded_sample_ids=("hold/knife/knife_999.jpg",)
        )
    gt = tmp_path / "dataset" / "testset" / "GT" / "hold" / "knife" / "knife_002.png"
    gt.parent.mkdir(parents=True)
    gt.touch()
    with pytest.raises(DatasetValidationError, match="configured exclusion"):
        scan_hico_iif(
            tmp_path, excluded_sample_ids=("hold/knife/knife_999.jpg",)
        )


def test_dataset_dispatch_rejects_unknown_split_and_routes_hico(tmp_path):
    _touch_hico_sample(tmp_path, "hold", "cup", "cup_001.jpg")

    assert scan_dataset(tmp_path, "hico-iif")[0].sample_id == "hold/cup/cup_001.jpg"
    with pytest.raises(DatasetValidationError, match="unsupported dataset split"):
        scan_dataset(tmp_path, "seen")
