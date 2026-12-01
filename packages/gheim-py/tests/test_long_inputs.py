"""Long inputs (evaluation finding 4): the opt-in sentence-aligned window plan
and the merge of per-window spans, using spans recorded from gheim-server for
each window. No model is loaded. Mirrors gheim-js ``tests/long-inputs.test.ts``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gheim import LocalDetector, Session, Span
from gheim.detectors._windows import plan_windows

TESTDATA = Path(__file__).resolve().parents[3] / "testdata"


def _load(name: str) -> dict[str, Any]:
    return json.loads((TESTDATA / name).read_text("utf-8"))


class _RecordedPipeline:
    """Returns the spans gheim-server returned for each recorded window text."""

    def __init__(self, by_text: dict[str, list[dict[str, Any]]]) -> None:
        self.by_text = by_text
        self.tokenizer = _CharTokenizer()
        self.calls: list[str] = []

    def __call__(self, texts: list[str], **_: Any) -> list[list[dict[str, Any]]]:
        self.calls.extend(texts)
        return [
            [{"start": s["start"], "end": s["end"], "entity_group": s["label"], "score": s["score"]}
             for s in self.by_text[t]]
            for t in texts
        ]


class _CharTokenizer:
    """One token per 4 characters: 6,000 characters stay under 510 tokens per window."""

    def __call__(self, text: str, **_: Any) -> dict[str, Any]:
        return {"offset_mapping": [(i, min(i + 4, len(text))) for i in range(0, len(text), 4)]}


def test_recorded_long_text_windows_are_planned_and_merged() -> None:
    rec = _load("recorded-long-windows.json")
    text = rec["text"]
    planned = plan_windows(text, 600, 150)
    assert [[w["start"], w["end"]] for w in rec["windows"]] == [list(w) for w in planned]

    pipe = _RecordedPipeline({text[w["start"]:w["end"]]: w["spans"] for w in rec["windows"]})
    det = LocalDetector(window_chars=600)
    det._pipeline = pipe
    spans = det.detect(text)
    assert len(pipe.calls) == len(planned)

    # Every character any window tagged is covered once the spans are merged.
    tagged = {
        w["start"] + i
        for w in rec["windows"] for s in w["spans"] for i in range(s["start"], s["end"])
        if not text[w["start"] + i].isspace()
    }
    covered = {i for s in spans for i in range(s.start, s.end)}
    assert tagged <= covered
    # Spans from overlapping windows are merged: no two same-label spans overlap.
    by_label: dict[str, list[Span]] = {}
    for s in spans:
        by_label.setdefault(s.label, []).append(s)
    for group in by_label.values():
        group.sort(key=lambda s: s.start)
        assert all(a.end <= b.start for a, b in zip(group, group[1:], strict=False))
    # Numbering happens once over the whole text: a repeated person gets one index.
    session = Session()
    redacted = session.apply_spans(text, spans)
    assert len(set(session.mapping.values())) == len(session.mapping)
    assert "<PERSON_1>" in redacted


def test_window_chars_is_opt_in_and_keeps_token_windows_by_default() -> None:
    pipe = _RecordedPipeline({})
    det = LocalDetector()
    assert det.window_chars == 0
    det._pipeline = pipe
    text = "Satz eins. " * 300  # 3,300 characters, 825 fake tokens
    pipe.by_text = _AnyText()
    det.detect(text)
    # 510-token windows advancing by 478 tokens: 2 windows, as before.
    assert len(pipe.calls) == 2


class _AnyText(dict):  # type: ignore[type-arg]
    def __getitem__(self, key: str) -> list[dict[str, Any]]:
        return []


def test_window_over_the_token_limit_is_split_by_tokens() -> None:
    class OneTokenPerChar:
        def __call__(self, text: str, **_: Any) -> dict[str, Any]:
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    pipe = _RecordedPipeline(_AnyText())
    pipe.tokenizer = OneTokenPerChar()  # type: ignore[assignment]
    det = LocalDetector(window_chars=600, chunk_tokens=200, chunk_overlap_tokens=20)
    det._pipeline = pipe
    det.detect("7" * 600)
    assert all(len(c) <= 200 for c in pipe.calls)
    assert len(pipe.calls) == 4  # one 600-char window -> 4 token windows of <=200
