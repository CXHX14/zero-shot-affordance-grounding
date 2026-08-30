"""Validated, atomic per-sample caches for aggregated TokAG attention maps."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import uuid
from typing import Any

import numpy as np

from .heatmaps import score_tokens


CACHE_SCHEMA_VERSION = 1


class CacheValidationError(ValueError):
    """Raised when a cache cannot be trusted or reused."""


@dataclass
class AttentionRecord:
    sample_id: str
    fingerprint: str
    token_maps: np.ndarray
    object_probability: np.ndarray
    object_mask: np.ndarray
    token_ids: np.ndarray
    token_texts: tuple[str, ...]
    token_scores: np.ndarray
    generated_sentence: str
    metadata: dict[str, Any]

    def validate(self) -> None:
        maps = np.asarray(self.token_maps)
        probability = np.asarray(self.object_probability)
        mask = np.asarray(self.object_mask)
        token_ids = np.asarray(self.token_ids)
        token_scores = np.asarray(self.token_scores)

        if not self.sample_id:
            raise CacheValidationError("sample_id must not be empty")
        if not self.fingerprint:
            raise CacheValidationError("fingerprint must not be empty")
        if maps.ndim != 3 or maps.shape[0] == 0:
            raise CacheValidationError("token_maps must have shape [N, H, W] with N > 0")
        if not np.isfinite(maps).all() or np.any(maps < 0):
            raise CacheValidationError("token_maps must be finite and non-negative")
        if probability.shape != maps.shape[1:] or mask.shape != maps.shape[1:]:
            raise CacheValidationError("object maps must match the token spatial shape")
        if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(
            probability > 1
        ):
            raise CacheValidationError("object_probability must be finite in [0, 1]")
        if not np.isfinite(mask).all() or not np.all(np.isin(mask, (0, 1))):
            raise CacheValidationError("object_mask must be binary and finite")
        if token_ids.ndim != 1 or token_ids.shape[0] != maps.shape[0]:
            raise CacheValidationError("token_ids must contain one id per token map")
        if len(self.token_texts) != maps.shape[0] or not all(
            isinstance(text, str) for text in self.token_texts
        ):
            raise CacheValidationError("token_texts must contain one string per token map")
        if token_scores.ndim != 1 or token_scores.shape[0] != maps.shape[0]:
            raise CacheValidationError("token_scores must contain one score per token map")
        if not np.isfinite(token_scores).all():
            raise CacheValidationError("token_scores must be finite")
        try:
            expected_scores = score_tokens(maps, mask)
        except ValueError as exc:
            raise CacheValidationError(str(exc)) from exc
        if not np.allclose(token_scores, expected_scores, rtol=1e-5, atol=1e-6):
            raise CacheValidationError("token_scores do not match token_maps and object_mask")
        if not isinstance(self.generated_sentence, str):
            raise CacheValidationError("generated_sentence must be a string")
        if not isinstance(self.metadata, dict):
            raise CacheValidationError("metadata must be a JSON object")
        try:
            json.dumps(self.metadata, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise CacheValidationError("metadata must be JSON serializable") from exc


def _metadata_payload(record: AttentionRecord) -> bytes:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "sample_id": record.sample_id,
        "fingerprint": record.fingerprint,
        "token_texts": list(record.token_texts),
        "generated_sentence": record.generated_sentence,
        "metadata": record.metadata,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")


def save_record_atomic(record: AttentionRecord, path: str | Path) -> None:
    """Validate and atomically replace a compressed NPZ cache."""

    record.validate()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        metadata_json = np.frombuffer(_metadata_payload(record), dtype=np.uint8)
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                metadata_json=metadata_json,
                token_maps=np.asarray(record.token_maps, dtype=np.float32),
                object_probability=np.asarray(
                    record.object_probability, dtype=np.float32
                ),
                object_mask=np.asarray(record.object_mask, dtype=np.float32),
                token_ids=np.asarray(record.token_ids, dtype=np.int64),
                token_scores=np.asarray(record.token_scores, dtype=np.float32),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_record(
    path: str | Path, expected_fingerprint: str | None = None
) -> AttentionRecord:
    """Load a cache only when its schema, fingerprint, and arrays validate."""

    cache_path = Path(path)
    try:
        with np.load(cache_path, allow_pickle=False) as archive:
            required = {
                "metadata_json",
                "token_maps",
                "object_probability",
                "object_mask",
                "token_ids",
                "token_scores",
            }
            missing = required.difference(archive.files)
            if missing:
                raise CacheValidationError(
                    f"cache is missing arrays: {', '.join(sorted(missing))}"
                )
            metadata_bytes = np.asarray(archive["metadata_json"], dtype=np.uint8).tobytes()
            payload = json.loads(metadata_bytes.decode("utf-8"))
            record = AttentionRecord(
                sample_id=payload["sample_id"],
                fingerprint=payload["fingerprint"],
                token_maps=np.array(archive["token_maps"], dtype=np.float32),
                object_probability=np.array(
                    archive["object_probability"], dtype=np.float32
                ),
                object_mask=np.array(archive["object_mask"], dtype=np.float32),
                token_ids=np.array(archive["token_ids"], dtype=np.int64),
                token_texts=tuple(payload["token_texts"]),
                token_scores=np.array(archive["token_scores"], dtype=np.float32),
                generated_sentence=payload["generated_sentence"],
                metadata=dict(payload["metadata"]),
            )
            if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
                raise CacheValidationError("unsupported cache schema version")
    except CacheValidationError:
        raise
    except Exception as exc:
        raise CacheValidationError(f"cannot load cache {cache_path}: {exc}") from exc

    if expected_fingerprint is not None and record.fingerprint != expected_fingerprint:
        raise CacheValidationError(
            f"fingerprint mismatch: expected {expected_fingerprint}, got {record.fingerprint}"
        )
    record.validate()
    return record


def record_is_reusable(path: str | Path, fingerprint: str) -> bool:
    try:
        load_record(path, expected_fingerprint=fingerprint)
    except (CacheValidationError, OSError):
        return False
    return True
