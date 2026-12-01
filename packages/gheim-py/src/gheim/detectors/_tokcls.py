"""Backend-agnostic pieces of token-classification inference.

Shared by the PyTorch detectors (``LocalDetector``, ``CalibratedDetector``)
and ``LlamaCppDetector``, so a span comes out the same whichever runtime
computed the logits:

* ``window_char_ranges`` — sliding-window plan over a long input.
* ``decode_logits`` — per-token logits of one window to spans (O-bias
  calibration, argmax, ``aggregation_strategy="simple"``-style grouping).
* ``dedupe_spans`` — merge the spans of overlapping windows.

Only numpy is needed here; torch stays an optional dependency.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .base import Span, trim_span


def window_char_ranges(
    offsets: Sequence[tuple[int, int]], text_len: int, chunk_tokens: int, overlap_tokens: int,
) -> list[tuple[int, int]]:
    """Character ranges of the windows to run the model on.

    ``offsets`` are the (start, end) character offsets of the input's
    tokens, special tokens excluded. An input of at most ``chunk_tokens``
    tokens is one window covering the whole string; a longer one is split
    into windows of ``chunk_tokens`` tokens advancing by
    ``chunk_tokens - overlap_tokens``, so a span that straddles a window
    edge is seen whole in the next window.
    """
    if overlap_tokens >= chunk_tokens:
        raise ValueError(
            f"chunk_overlap_tokens ({overlap_tokens}) must be "
            f"smaller than chunk_tokens ({chunk_tokens})"
        )
    n_tokens = len(offsets)
    if n_tokens <= chunk_tokens:
        return [(0, text_len)]
    stride = chunk_tokens - overlap_tokens
    ranges: list[tuple[int, int]] = []
    for win_start in range(0, n_tokens, stride):
        win_end = min(win_start + chunk_tokens, n_tokens)
        ranges.append((offsets[win_start][0], offsets[win_end - 1][1]))
        if win_end >= n_tokens:
            break
    return ranges


def decode_logits(
    text: str,
    logits: Any,
    offsets: Sequence[tuple[int, int]],
    id2label: Mapping[int, str],
    *,
    o_id: int = 0,
    o_bias: float = 0.0,
    trim_whitespace: bool = True,
    char_offset: int = 0,
) -> list[Span]:
    """Turn one window's logits ``[n_tokens, n_labels]`` into spans.

    ``o_bias`` is subtracted from the O logit before the argmax. Contiguous
    tokens of the same category (B/I/E/S prefixes ignored) collapse into one
    span whose score is the mean probability of the chosen class, taken from
    the same biased logits. Tokens with an empty offset (special tokens) are
    skipped. ``char_offset`` shifts the spans from window into input
    coordinates; ``text`` is the window's text.
    """
    import numpy as np

    logits = np.array(logits, dtype=np.float32)  # copy: the bias is applied in place
    if logits.shape[0] != len(offsets):
        raise ValueError(f"{logits.shape[0]} logit rows for {len(offsets)} tokens")
    if o_bias != 0.0:
        logits[:, o_id] -= np.float32(o_bias)
    pred_ids = logits.argmax(axis=-1)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    token_probs = (probs.max(axis=-1) / probs.sum(axis=-1)).tolist()

    spans: list[Span] = []
    cur: tuple[int, int, str] | None = None
    cur_probs: list[float] = []

    def flush() -> None:
        if cur is None:
            return
        start, end, label = cur
        if trim_whitespace:
            trimmed = trim_span(text, start, end)
            if trimmed is None:
                return
            start, end = trimmed
        spans.append(Span(
            label=label,
            start=start + char_offset,
            end=end + char_offset,
            text=text[start:end],
            score=sum(cur_probs) / len(cur_probs),
        ))

    for (s, e), pid, prob in zip(offsets, pred_ids.tolist(), token_probs, strict=True):
        if s == e:
            continue
        lab = id2label[int(pid)]
        cat = None if lab == "O" else lab.split("-", 1)[-1]
        if cat is not None and cur is not None and cat == cur[2]:
            cur = (cur[0], e, cat)
            cur_probs.append(prob)
            continue
        flush()
        cur, cur_probs = ((s, e, cat), [prob]) if cat is not None else (None, [])
    flush()
    return spans


def dedupe_spans(window_spans: Iterable[Iterable[Span]]) -> list[Span]:
    """Concatenate per-window spans, dropping exact (start, end, label)
    repeats from window overlaps, sorted by position."""
    seen: set[tuple[int, int, str]] = set()
    out: list[Span] = []
    for spans in window_spans:
        for sp in spans:
            key = (sp.start, sp.end, sp.label)
            if key not in seen:
                seen.add(key)
                out.append(sp)
    out.sort(key=lambda s: (s.start, s.end))
    return out
