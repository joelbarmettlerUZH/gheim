"""Cross-language vectors shared with gheim-js (``testdata/sdk-vectors.json``).

gheim-js runs the same file in ``tests/sdk-vectors.test.ts``; both SDKs must
produce exactly the outputs stored there. Span offsets in the file are Unicode
code points, the unit of the gheim-server wire protocol and of Python strings.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from gheim import CompositeDetector, RemoteDetector, Session, Span, StreamDeanonymizer
from gheim.detectors._windows import plan_windows

VECTORS = json.loads(
    (Path(__file__).resolve().parents[3] / "testdata" / "sdk-vectors.json").read_text("utf-8")
)


def _ids(cases: list[dict[str, Any]]) -> list[str]:
    return [c["name"] for c in cases]


def _spans(case: dict[str, Any]) -> list[Span]:
    text = case["text"]
    return [Span(s["label"], s["start"], s["end"], text[s["start"]:s["end"]]) for s in case["spans"]]


@pytest.mark.parametrize("case", VECTORS.get("apply", []), ids=_ids(VECTORS.get("apply", [])))
def test_apply_vector(case: dict[str, Any]) -> None:
    session = Session()
    result = session.apply_spans_detailed(case["text"], _spans(case))
    assert result.redacted == case["redacted"]
    assert session.mapping == case["mapping"]
    assert [{"label": m.label, "text": case["text"][m.start:m.end]} for m in result.merged] == case["merged"]


@pytest.mark.parametrize("case", VECTORS.get("apply", []), ids=_ids(VECTORS.get("apply", [])))
def test_apply_vector_round_trips_including_streaming(case: dict[str, Any]) -> None:
    """Masking more must not break restoration: the restored text equals the
    input up to the casing of coalesced repeats (they restore to the first-seen
    surface), whole or streamed one character at a time."""
    session = Session()
    redacted = session.apply_spans(case["text"], _spans(case))
    restored = session.restore(redacted)
    assert restored.casefold() == case["text"].casefold()
    buf = StreamDeanonymizer(session.mapping)
    streamed = "".join(buf.feed(ch) for ch in redacted) + buf.flush()
    assert streamed == restored


@pytest.mark.parametrize("case", VECTORS.get("apply", []), ids=_ids(VECTORS.get("apply", [])))
def test_apply_vector_through_remote_detector(case: dict[str, Any]) -> None:
    """The vector spans as a gheim-server response (code-point offsets)."""
    payload = {"model": "m", "elapsed_ms": 1.0,
               "spans": [dict(s, score=0.99) for s in case["spans"]]}
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))
    det = RemoteDetector(base_url="http://test", client=httpx.Client(base_url="http://test", transport=transport))
    session = Session()
    assert session.apply_spans(case["text"], det.detect(case["text"])) == case["redacted"]


@pytest.mark.parametrize("case", VECTORS.get("windows", []), ids=_ids(VECTORS.get("windows", [])))
def test_window_vector(case: dict[str, Any]) -> None:
    got = plan_windows(case["text"], case["max_chars"], case["overlap_chars"])
    assert [list(w) for w in got] == case["windows"]
    # Windows cover the text, each within the size limit, overlapping by at most overlap_chars.
    assert got[0][0] == 0 and got[-1][1] == len(case["text"])
    for (s1, e1), (s2, _) in zip(got, got[1:], strict=False):
        assert s1 < s2 <= e1
        assert e1 - s2 <= case["overlap_chars"]
    if case["max_chars"] > 0:
        assert all(e - s <= case["max_chars"] for s, e in got)


class _NoModel:
    def detect(self, text: str, **_: Any) -> list[Span]:
        return []


@pytest.mark.parametrize("case", VECTORS.get("structured", []), ids=_ids(VECTORS.get("structured", [])))
def test_structured_identifier_vector(case: dict[str, Any]) -> None:
    spans = CompositeDetector(model=_NoModel()).detect(case["text"])
    assert [{"label": s.label, "text": s.text} for s in spans] == case["expect"]
