"""Strict AGD20K Unseen and HICO-IIF test-set discovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class DatasetValidationError(ValueError):
    """Raised when a dataset layout or image/GT pairing is incomplete."""


@dataclass(frozen=True)
class Sample:
    sample_id: str
    action: str
    object_name: str
    filename: str
    image_path: Path
    gt_path: Path


def _scan_paired_tree(
    image_root: Path,
    gt_root: Path,
    excluded_sample_ids: Sequence[str] = (),
) -> list[Sample]:
    if not image_root.is_dir():
        raise DatasetValidationError(
            f"egocentric directory does not exist: {image_root}"
        )

    samples: list[Sample] = []
    missing_ground_truth: list[Path] = []
    excluded = set(excluded_sample_ids)
    encountered_exclusions: set[str] = set()
    for action_path in sorted(path for path in image_root.iterdir() if path.is_dir()):
        for object_path in sorted(path for path in action_path.iterdir() if path.is_dir()):
            for image_path in sorted(path for path in object_path.iterdir() if path.is_file()):
                if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                sample_id = (
                    Path(action_path.name) / object_path.name / image_path.name
                ).as_posix()
                gt_path = (
                    gt_root
                    / action_path.name
                    / object_path.name
                    / image_path.with_suffix(".png").name
                )
                if not gt_path.is_file():
                    if sample_id in excluded:
                        encountered_exclusions.add(sample_id)
                        continue
                    missing_ground_truth.append(gt_path)
                    continue
                samples.append(
                    Sample(
                        sample_id=sample_id,
                        action=action_path.name,
                        object_name=object_path.name,
                        filename=image_path.name,
                        image_path=image_path,
                        gt_path=gt_path,
                    )
                )

    if missing_ground_truth:
        missing_list = "\n".join(str(path) for path in missing_ground_truth)
        raise DatasetValidationError(
            f"{len(missing_ground_truth)} image(s) are missing ground truth:\n{missing_list}"
        )
    unused_exclusions = sorted(excluded - encountered_exclusions)
    if unused_exclusions:
        raise DatasetValidationError(
            "configured exclusion(s) were not missing ground truth: "
            + ", ".join(unused_exclusions)
        )
    if not samples:
        raise DatasetValidationError(f"no image samples found under {image_root}")
    return samples


def scan_agd20k_unseen(dataset_root: str | Path) -> list[Sample]:
    """Return every valid AGD20K Unseen sample in deterministic path order."""

    root = Path(dataset_root)
    return _scan_paired_tree(
        root / "Unseen" / "testset" / "egocentric",
        root / "Unseen" / "testset" / "GT",
    )


def scan_hico_iif(
    dataset_root: str | Path, excluded_sample_ids: Sequence[str] = ()
) -> list[Sample]:
    """Return every valid HICO-IIF sample from the official TokAG layout."""

    root = Path(dataset_root)
    return _scan_paired_tree(
        root / "dataset" / "testset" / "egocentric",
        root / "dataset" / "testset" / "GT",
        excluded_sample_ids,
    )


def scan_dataset(
    dataset_root: str | Path,
    dataset_split: str,
    excluded_sample_ids: Sequence[str] = (),
) -> list[Sample]:
    """Dispatch strict discovery for a supported formal benchmark."""

    if dataset_split == "unseen":
        return scan_agd20k_unseen(dataset_root)
    if dataset_split == "hico-iif":
        return scan_hico_iif(dataset_root, excluded_sample_ids)
    raise DatasetValidationError(f"unsupported dataset split: {dataset_split}")
