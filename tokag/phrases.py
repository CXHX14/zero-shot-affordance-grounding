"""Lightweight phrase extraction and phrase-aware token selection."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

import numpy as np

from .heatmaps import Selection, select_token_map


_DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "its"}
_BOUNDARIES = {
    "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "in", "is", "of", "on", "or", "that", "to", "use", "used", "uses",
    "was", "were", "which", "with",
}
_WORD = re.compile(r"[A-Za-z]+(?:[-_'][A-Za-z]+)*")


@dataclass(frozen=True)
class PhraseCandidate:
    text: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class PhraseSelection:
    selection: Selection
    phrase: str
    fallback: bool


def _decoded_text_and_intervals(
    token_texts: Sequence[str],
) -> tuple[str, tuple[tuple[int, int, int], ...]]:
    pieces: list[str] = []
    intervals: list[tuple[int, int, int]] = []
    offset = 0
    for index, piece in enumerate(token_texts):
        if piece.startswith("<|") and piece.endswith("|>"):
            continue
        start = offset
        pieces.append(piece)
        offset += len(piece)
        intervals.append((index, start, offset))
    return "".join(pieces), tuple(intervals)


def extract_phrase_candidates(
    token_texts: Sequence[str], max_words: int = 4
) -> tuple[PhraseCandidate, ...]:
    """Extract short determiner-led noun-like spans and map them to Qwen tokens."""

    if max_words < 2:
        raise ValueError("max_words must be at least 2")
    text, intervals = _decoded_text_and_intervals(token_texts)
    words = tuple(_WORD.finditer(text))
    candidates: list[PhraseCandidate] = []
    seen: set[tuple[int, ...]] = set()
    for position, word in enumerate(words):
        if word.group(0).lower() not in _DETERMINERS:
            continue
        end_position = position
        for next_position in range(position + 1, min(len(words), position + max_words)):
            next_word = words[next_position]
            between = text[words[next_position - 1].end() : next_word.start()]
            if next_word.group(0).lower() in _BOUNDARIES or re.search(r"[^\s]", between):
                break
            end_position = next_position
        if end_position == position:
            continue
        char_start = word.start()
        char_end = words[end_position].end()
        indices = tuple(
            index
            for index, token_start, token_end in intervals
            if token_end > char_start and token_start < char_end
        )
        if len(indices) < 2 or indices in seen:
            continue
        seen.add(indices)
        candidates.append(PhraseCandidate(text=text[char_start:char_end], indices=indices))
    return tuple(candidates)


def select_pats(
    token_maps: np.ndarray,
    scores: np.ndarray,
    token_texts: Sequence[str],
) -> PhraseSelection:
    """Select the highest masked-activation noun-like phrase, or TokAG Top-1."""

    top1 = select_token_map(token_maps, scores, "spatial_top1")
    candidates = extract_phrase_candidates(token_texts)
    if not candidates:
        selected_index = top1.indices[0]
        return PhraseSelection(
            selection=top1,
            phrase=str(token_texts[selected_index]).strip(),
            fallback=True,
        )

    token_scores = np.asarray(scores, dtype=np.float32)
    candidate_scores = np.asarray(
        [token_scores[np.asarray(candidate.indices)].mean() for candidate in candidates],
        dtype=np.float32,
    )
    candidate = candidates[int(np.argmax(candidate_scores))]
    maps = np.asarray(token_maps, dtype=np.float32)
    selected_map = maps[np.asarray(candidate.indices)].mean(
        axis=0, dtype=np.float64
    ).astype(np.float32)
    selection = Selection(
        map=selected_map,
        indices=candidate.indices,
        scores=tuple(float(token_scores[index]) for index in candidate.indices),
    )
    return PhraseSelection(selection=selection, phrase=candidate.text, fallback=False)
