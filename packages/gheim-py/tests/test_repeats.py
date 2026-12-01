"""Repeated entities (evaluation finding 1): every occurrence of a masked
surface gets the same placeholder. Uses spans recorded from gheim-server; no
model is loaded. Mirrors gheim-js ``tests/repeats.test.ts``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gheim import Session, Span

TESTDATA = Path(__file__).resolve().parents[3] / "testdata"


def _load(name: str) -> dict[str, Any]:
    return json.loads((TESTDATA / name).read_text("utf-8"))


def test_recorded_repeats_are_all_masked_with_one_placeholder_each() -> None:
    rec = _load("recorded-repeats.json")
    text = rec["text"]
    spans = [Span(s["label"], s["start"], s["end"], text[s["start"]:s["end"]]) for s in rec["spans"]]
    assert len(spans) == 5  # the model tagged 5 spans for 19 occurrences
    session = Session()
    redacted = session.apply_spans(text, spans)
    assert not re.search(r"(?i)simone|gerber|079 456", redacted)
    assert redacted.count("<PERSON_1>") == 11
    assert redacted.count("<PHONE_1>") == 8
    assert set(re.findall(r"<[A-Z]+_\d+>", redacted)) == {"<PERSON_1>", "<PHONE_1>"}
    assert session.restore(redacted).casefold() == text.casefold()


def test_surface_from_an_earlier_text_of_the_session_is_masked() -> None:
    session = Session()
    first = "Ich bin Simone Gerber."
    session.apply_spans(first, [Span("private_person", 8, 21, "Simone Gerber")])
    # The detector finds nothing in the second message (and in the old code an
    # empty span list returned the text unchanged).
    assert session.apply_spans("Gruss, simone gerber", []) == "Gruss, <PERSON_1>"


def test_propagation_skips_pre_existing_sentinels_and_keeps_their_index() -> None:
    session = Session()
    text = "<PERSON_1> und Lea Brändli, LEA BRÄNDLI"
    out = session.apply_spans(text, [Span("private_person", 15, 26, "Lea Brändli")])
    assert out == "<PERSON_1> und <PERSON_2>, <PERSON_2>"


def test_propagation_never_masks_less_than_the_detector() -> None:
    text = "Peter Keller-Huber und Peter"
    spans = [Span("private_person", 0, 18, "Peter Keller-Huber")]
    result = Session().apply_spans_detailed(text, spans)
    covered = {(m.start, m.end) for m in result.merged}
    assert (0, 18) in covered  # the longer span is kept, not split by "Peter"
