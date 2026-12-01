"""Character offsets with astral characters (evaluation finding 2). Python
strings and the gheim-server wire protocol both count code points; these pin
that the regex front-end and masking stay aligned. Mirrors gheim-js
``tests/offsets.test.ts``.
"""
from __future__ import annotations

from typing import Any

from gheim import CompositeDetector, Span


def test_composite_masks_regex_spans_at_code_point_offsets_with_emoji() -> None:
    seen: list[str] = []

    class Model:
        def detect(self, text: str, **_: Any) -> list[Span]:
            seen.append(text)
            return []

    text = "😀😀 Mail lea@example.ch bitte"
    spans = CompositeDetector(model=Model()).detect(text)
    assert [(s.label, s.text) for s in spans] == [("private_email", "lea@example.ch")]
    # The model sees the email blanked exactly, nothing else touched.
    assert seen == ["😀😀 Mail " + " " * len("lea@example.ch") + " bitte"]
