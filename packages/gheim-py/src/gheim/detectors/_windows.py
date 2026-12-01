"""Sentence-aligned window plan for long inputs.

Opt-in (``window_chars`` on ``LocalDetector`` / ``CalibratedDetector``,
``GHEIM_WINDOW_CHARS`` on gheim-server). An external evaluation on
entity-dense 6,000-character resident letters missed 18-24 % of the
entities with the server's 510-token windows and 11-14 % when the same
texts were split client-side into sentence-aligned pieces of at most 600
characters. The default stays at 510-token windows: an earlier in-repo
measurement found shorter windows add false positives once repeated names
are propagated, and synthetic letters re-run against gheim-server 0.1.2
showed no recall difference. Measure on your own documents before enabling it.

``plan_windows`` cuts a text into windows of at most ``max_chars``
characters, ending each window at a sentence end (or failing that, at
whitespace), and starts the next window ``overlap_chars`` or fewer
characters before the previous one ended, again at a sentence or word
start. An entity cut by a window edge is therefore seen whole in the
neighbouring window; the detectors merge the per-window spans
(``snap_to_words`` unions same-label overlaps).

The same algorithm is implemented in gheim-js (``planWindows`` in
``src/detectors/windows.ts``); ``testdata/sdk-vectors.json`` pins both to
the same windows. Offsets are in the host language's string units (code
points here, UTF-16 code units in JavaScript), so the two agree on any
text without characters outside the Basic Multilingual Plane.
"""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right

# Default window size and overlap, in characters. 600 is the piece size the
# evaluation measured; 150 characters of overlap (~40 tokens) is more than the
# previous 32-token overlap and covers a full address or IBAN.
DEFAULT_WINDOW_CHARS = 600
DEFAULT_WINDOW_OVERLAP_CHARS = 150

# A sentence starts after ., !, ? or … followed by whitespace, or after a newline.
_SENTENCE_START_RE = re.compile(r"(?<=[.!?…])\s+|\n\s*")
_WORD_START_RE = re.compile(r"\s+")


def _starts(pattern: re.Pattern[str], text: str) -> list[int]:
    n = len(text)
    return [m.end() for m in pattern.finditer(text) if 0 < m.end() < n]


def _last_in(bounds: list[int], lo: int, hi: int) -> int | None:
    """Largest boundary b with lo < b <= hi."""
    i = bisect_right(bounds, hi)
    if i > 0 and bounds[i - 1] > lo:
        return bounds[i - 1]
    return None


def _first_in(bounds: list[int], lo: int, hi: int) -> int | None:
    """Smallest boundary b with lo <= b <= hi."""
    i = bisect_left(bounds, lo)
    if i < len(bounds) and bounds[i] <= hi:
        return bounds[i]
    return None


def plan_windows(
    text: str,
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_WINDOW_OVERLAP_CHARS,
) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character ranges covering ``text``.

    A text of at most ``max_chars`` characters (or ``max_chars <= 0``, which
    disables character windows) is one window. Every window is at most
    ``max_chars`` long and consecutive windows overlap by at most
    ``overlap_chars`` characters (and by at least one character when no
    sentence or word start falls inside the overlap).
    """
    n = len(text)
    if max_chars <= 0 or n <= max_chars:
        return [(0, n)]
    if overlap_chars < 0 or 2 * overlap_chars > max_chars:
        raise ValueError(
            f"window overlap ({overlap_chars}) must be between 0 and half the "
            f"window size ({max_chars})"
        )
    sentences = _starts(_SENTENCE_START_RE, text)
    words = _starts(_WORD_START_RE, text)
    windows: list[tuple[int, int]] = []
    start = 0
    while True:
        if n - start <= max_chars:
            windows.append((start, n))
            return windows
        limit = start + max_chars
        floor = start + max_chars // 2
        end = _last_in(sentences, floor, limit) or _last_in(words, floor, limit) or limit
        windows.append((start, end))
        lo = max(end - overlap_chars, start + 1)
        hi = end - 1
        start = _first_in(sentences, lo, hi) or _first_in(words, lo, hi) or lo
