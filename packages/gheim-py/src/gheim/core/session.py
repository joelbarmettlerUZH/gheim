"""Session state: tracks which sentinels map to which originals for one round-trip."""
from __future__ import annotations

import json
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

from .sentinels import SENTINEL_RE, TAG_TO_LABEL, Sentinel, find_sentinels, label_tag

if TYPE_CHECKING:
    from ..detectors.base import Detector, Span
    from ..normalizers import Normalizer


# Two same-label spans separated by at most ``_MERGE_GAP`` characters, all of
# them whitespace or ``_MERGE_PUNCT``, are one entity. Token classifiers split
# Swiss phone numbers (``079 123 45`` + ``67``), hyphenated names and emails
# into adjacent pieces; numbering each piece separately gives one entity two
# placeholders. A comma only joins addresses (``Seeweg 3`` + ``, 8000 Zürich``):
# between two names it separates two people.
_MERGE_GAP = 2
_MERGE_PUNCT = frozenset("-./()+'\u2019")
_MERGE_PUNCT_BY_LABEL: dict[str, frozenset[str]] = {"private_address": frozenset(",")}

# Labels whose surface never ends in sentence punctuation; a detector that
# includes the full stop after a phone number (``12.``) would otherwise store
# ``079 123 45 12.`` and miss every repeat that is not followed by a stop.
_TRAILING_PUNCT_LABELS = frozenset({
    "private_phone", "private_email", "private_url", "account_number",
})
_TRAILING_PUNCT = ".,;:!?"

# Repeat propagation: a known surface is matched case-insensitively only when it
# has at least this many characters; shorter ones are matched with exact case.
_PROPAGATE_MIN_CASELESS = 3

@dataclass(frozen=True, slots=True)
class MergedSpan:
    """A span after merge: same shape as :class:`Span` but without
    ``text``/``score`` carried. Returned by :meth:`Session.apply_spans_detailed`."""

    start: int
    end: int
    label: str


@dataclass(frozen=True, slots=True)
class ApplySpansResult:
    """Return type of :meth:`Session.apply_spans_detailed`."""

    redacted: Annotated[str, "Text with each detected span replaced by its sentinel."]
    merged: Annotated[list[MergedSpan], "The post-merge span list (offsets into the original text)."]


def _normalize_surface(s: str) -> str:
    """Normalize a surface form for sentinel-coalescing key purposes.

    NFKC unicode normalization (so "ﬁ" ligature == "fi"), Unicode-aware
    casefolding (so "Joel" == "JOEL" == "joel" and "Müller" == "MÜLLER";
    casefold also expands German "ß" → "ss"), then collapse all
    whitespace runs to a single space and strip. The mapping still
    stores the original surface so restoration preserves the first-seen
    casing; only the lookup key is normalized.
    """
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def _mergeable_gap(gap: str, label: str) -> bool:
    if len(gap) > _MERGE_GAP:
        return False
    extra = _MERGE_PUNCT_BY_LABEL.get(label, frozenset())
    return all(ch.isspace() or ch in _MERGE_PUNCT or ch in extra for ch in gap)


def _merge_adjacent(text: str, spans: list[Span]) -> list[tuple[int, int, str]]:
    """Merge same-label spans that overlap or are separated only by a short
    gap of whitespace or joining punctuation (see ``_MERGE_GAP``).

    ``spans`` must be sorted by (start, -length). A span overlapping the
    previous one of a *different* label is dropped (first wins); one of the
    same label extends it, so the tail of an overlapping span is never left
    unmasked.
    """
    out: list[tuple[int, int, str]] = []
    for span in spans:
        if span.start < 0 or span.end > len(text) or span.start >= span.end:
            continue
        if not out:
            out.append((span.start, span.end, span.label))
            continue
        prev_start, prev_end, prev_label = out[-1]
        if span.start < prev_end:
            if span.label == prev_label:
                out[-1] = (prev_start, max(prev_end, span.end), prev_label)
            continue
        if span.label == prev_label and _mergeable_gap(text[prev_end:span.start], span.label):
            out[-1] = (prev_start, span.end, prev_label)
        else:
            out.append((span.start, span.end, span.label))
    return [_trim_trailing_punct(text, t) for t in out]


def _trim_trailing_punct(text: str, span: tuple[int, int, str]) -> tuple[int, int, str]:
    start, end, label = span
    if label in _TRAILING_PUNCT_LABELS:
        while end - 1 > start and text[end - 1] in _TRAILING_PUNCT:
            end -= 1
    return start, end, label


@dataclass
class Session:
    """Mutable per-request state for anonymizing outbound text and restoring inbound text.

    - ``mapping`` goes from rendered sentinel (``"<PERSON_1>"``) to the original surface form.
    - Same (tag, surface) reuses the same sentinel so the LLM can refer back coherently
      ("Joel said Joel's email is ...").

    Sessions are JSON-serializable so callers can persist them across requests if they want
    long-lived conversations (same `Joel` keeps mapping to `<PERSON_1>` across turns).
    """

    mapping: Annotated[
        dict[str, str], "Rendered sentinel ('<PERSON_1>') → original surface form."
    ] = field(default_factory=dict)
    _coalesce: dict[tuple[str, str], str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    detector: Annotated[
        Detector | None, "Optional default detector reused across calls in this session."
    ] = None
    normalizers: Annotated[
        Mapping[str, str | Normalizer] | None,
        "Optional per-label canonical-form normalizers, e.g. "
        "``{'private_phone': 'e164', 'private_date': 'iso_date'}`` or "
        "``{'private_phone': e164(region='CH')}``. A label not listed "
        "here uses the default NFKC+casefold key. See "
        "``gheim.normalizers``.",
    ] = None
    _resolved_normalizers: dict[str, Normalizer] = field(
        default_factory=dict, init=False, repr=False,
    )

    def __post_init__(self) -> None:
        if self.normalizers:
            from ..normalizers import resolve_normalizer
            self._resolved_normalizers = {
                label: resolve_normalizer(spec)
                for label, spec in self.normalizers.items()
            }

    def allocate(
        self,
        label: Annotated[str, "Detector label (e.g. 'private_person')."],
        surface: Annotated[str, "Original surface form to be hidden behind a sentinel."],
    ) -> str:
        """Return (or allocate) the sentinel for this (label, surface) pair.

        The coalesce key uses a normalized form of ``surface`` (NFKC +
        casefold + collapsed whitespace) so trivial variants of the same
        identity collapse to one sentinel: ``Joel`` / ``JOEL`` / ``joel``,
        ``Müller`` / ``MÜLLER``, ``"alice@example.com"`` / ``"ALICE@EXAMPLE.COM"``.
        When a per-label normalizer is configured (via ``normalizers=``)
        it overrides the default key for that label — used to collapse
        e.g. phone-format variants under E.164. If the normalizer
        returns ``None`` (un-parseable), the default NFKC+casefold key
        is used as a safe fallback so the surface still gets a sentinel.

        The mapping stores the original (first-seen) surface so
        restoration preserves casing.
        """
        tag = label_tag(label)
        norm_fn = self._resolved_normalizers.get(label)
        normalized: str | None = None
        if norm_fn is not None:
            normalized = norm_fn(surface)
        if normalized is None:
            normalized = _normalize_surface(surface)
        key = (tag, normalized)
        existing = self._coalesce.get(key)
        if existing is not None:
            return existing
        self._counters[tag] = self._counters.get(tag, 0) + 1
        sentinel = Sentinel(tag=tag, index=self._counters[tag]).render()
        self._coalesce[key] = sentinel
        self.mapping[sentinel] = surface
        return sentinel

    def reserve(
        self,
        value: Annotated[
            Any,
            "Text that may already carry sentinels from an earlier anonymisation, "
            "or a list/tuple/dict of them (searched recursively, e.g. a whole "
            "chat-message list or request kwargs).",
        ],
    ) -> None:
        """Make sure no sentinel already present in ``value`` is ever allocated again.

        Raises each tag's counter to at least every sentinel index found, so a
        caller's ``<PERSON_1>`` keeps its meaning and a newly detected entity
        gets a fresh index. ``apply_spans`` does this for its own text; when one
        session anonymises several texts, reserve all of them first (as
        ``anonymize_messages`` and the OpenAI proxies do), otherwise allocating
        for the first text can hand out an index a later one already carries.
        """
        if isinstance(value, str):
            for _, _, sentinel in find_sentinels(value):
                self._bump_counter(sentinel)
        elif isinstance(value, Mapping):
            for v in value.values():
                self.reserve(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self.reserve(v)

    def _bump_counter(self, sentinel: Sentinel) -> None:
        self._counters[sentinel.tag] = max(self._counters.get(sentinel.tag, 0), sentinel.index)

    def apply_spans(
        self,
        text: Annotated[str, "Original text the spans were detected in."],
        spans: Annotated[list[Span], "Detected PII spans, possibly unsorted."],
    ) -> str:
        """Replace each span in ``text`` with an allocated sentinel. Left-to-right, non-overlapping.

        Overlapping spans are resolved by keeping the earliest-starting, longest span.
        Adjacent same-label spans (``alice@example`` + ``.com``) are merged before
        allocation so a split email doesn't end up as two separate sentinels.
        """
        return self.apply_spans_detailed(text, spans).redacted

    def apply_spans_detailed(
        self,
        text: Annotated[str, "Original text the spans were detected in."],
        spans: Annotated[list[Span], "Detected PII spans, possibly unsorted."],
    ) -> ApplySpansResult:
        """Like :meth:`apply_spans` but also returns the post-merge span list.

        UI consumers (segment renderers, bar overlays, ablation scripts)
        typically need both the redacted text *and* the merged spans so
        they can highlight the redacted runs at their original character
        positions. Without this method they'd have to call the internal
        merge again on the same input. Pure convenience — no extra cost
        over ``apply_spans``.
        """
        taken: list[tuple[int, int]] = []
        for start, end, sentinel in find_sentinels(text):
            self._bump_counter(sentinel)
            taken.append((start, end))
        if taken:
            spans = _cut_out_sentinels(text, spans, taken)
        sorted_spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
        merged_tuples = _merge_adjacent(text, sorted_spans)

        # Repeat propagation: the model often tags one occurrence of a name or
        # number and misses the others (a 1,200-character letter repeating one
        # name 11 times and one phone 8 times came back with 5 spans for the 19
        # occurrences). Every other whole-word occurrence of a surface found in
        # this text, or already held by the session, gets the same placeholder.
        merged_tuples = _propagate_known_surfaces(text, merged_tuples, self.mapping, taken)
        if not merged_tuples:
            return ApplySpansResult(redacted=text, merged=[])

        out: list[str] = []
        cursor = 0
        for span_start, span_end, label in merged_tuples:
            surface = text[span_start:span_end]
            out.append(text[cursor:span_start])
            out.append(self.allocate(label, surface))
            cursor = span_end
        out.append(text[cursor:])
        redacted = "".join(out)

        merged_spans = [
            MergedSpan(start=s, end=e, label=label) for s, e, label in merged_tuples
        ]
        return ApplySpansResult(redacted=redacted, merged=merged_spans)

    def restore(
        self,
        text: Annotated[str, "Text containing sentinels (typically an LLM response)."],
    ) -> str:
        """Replace every known sentinel in ``text`` with its original surface form.

        Unknown sentinels (ones not in ``mapping``) are left as-is so callers can see leaks.
        """
        if not self.mapping:
            return text

        def _sub(m: Any) -> str:
            s = m.group(0)
            return self.mapping.get(s, s)

        return SENTINEL_RE.sub(_sub, text)

    def to_json(self) -> str:
        return json.dumps({"mapping": self.mapping})

    @classmethod
    def from_json(
        cls,
        raw: Annotated[str, "JSON string previously produced by Session.to_json()."],
        *,
        normalizers: Annotated[
            Mapping[str, str | Normalizer] | None,
            "Re-apply the same normalizers the session was created with. "
            "Required if the session originally used custom normalizers; "
            "otherwise dedup of new variants will fall back to NFKC+casefold "
            "and miss e.g. phone-format collapses.",
        ] = None,
    ) -> Session:
        data = json.loads(raw)
        mapping: dict[str, str] = data.get("mapping", {})
        s = cls(mapping=dict(mapping), normalizers=normalizers)
        # The persisted form is just the {sentinel: surface} mapping. To
        # rebuild the coalesce map we re-normalize each surface, using
        # any per-label normalizer that was passed back in.
        for sentinel, surface in mapping.items():
            parsed = Sentinel.parse(sentinel)
            if parsed is None:
                continue
            # Reverse-lookup the label name from the tag — we don't store
            # the original label, so try every label that maps to this tag.
            normalized: str | None = None
            for label, fn in s._resolved_normalizers.items():
                if label_tag(label) == parsed.tag:
                    normalized = fn(surface)
                    if normalized is not None:
                        break
            if normalized is None:
                normalized = _normalize_surface(surface)
            s._coalesce[(parsed.tag, normalized)] = sentinel
            s._bump_counter(parsed)
        return s


def _cut_out_sentinels(
    text: str,
    spans: list[Span],
    taken: list[tuple[int, int]],
) -> list[Span]:
    """Remove pre-existing sentinel ranges from ``spans``.

    A sentinel already in the text is never PII, but a detector span may run
    into one (``"<PERSON_1> Meier"``). Dropping such a span whole would leak
    the real PII next to the sentinel, so each span is split around the
    sentinels it touches and the remaining pieces, trimmed of surrounding
    whitespace, are kept with the span's label. ``taken`` is sorted by start
    and non-overlapping (it comes from one left-to-right regex scan).
    """
    starts = [ts for ts, _ in taken]
    out: list[Span] = []
    for span in spans:
        # First sentinel that could overlap: the one starting before span.end,
        # walking back from there until sentinels end before span.start.
        i = bisect_left(starts, span.end)
        hits = []
        while i > 0 and taken[i - 1][1] > span.start:
            i -= 1
            hits.append(taken[i])
        if not hits:
            out.append(span)
            continue
        cursor = span.start
        for ts, te in sorted(hits):
            out.extend(_trimmed_piece(text, span, cursor, ts))
            cursor = max(cursor, te)
        out.extend(_trimmed_piece(text, span, cursor, span.end))
    return out


def _trimmed_piece(text: str, span: Span, start: int, end: int) -> list[Span]:
    from ..detectors.base import Span

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return []
    return [Span(span.label, start, end, text[start:end], span.score)]


def _label_for_tag(tag: str) -> str:
    """Label to allocate under for a sentinel tag held by the session.

    ``allocate`` maps a label to its tag with :func:`label_tag`, which upper-cases
    unknown labels, so lower-casing an unknown tag gives a label with that tag.
    """
    return TAG_TO_LABEL.get(tag, tag.lower())


def _propagate_known_surfaces(
    text: str,
    spans: list[tuple[int, int, str]],
    mapping: Mapping[str, str],
    taken: list[tuple[int, int]],
) -> list[tuple[int, int, str]]:
    """Add a span for every other occurrence of a known surface in ``text``.

    Known surfaces are the ones of ``spans`` (found in this text) plus every
    surface the session already holds in ``mapping``. An occurrence matches as
    a whole word (no letter, digit or underscore on either side); surfaces of
    at least ``_PROPAGATE_MIN_CASELESS`` characters match case-insensitively,
    shorter ones only with exact case. Longer surfaces are tried first. An
    occurrence inside an existing span, or straddling one, is skipped; one
    that wholly contains shorter spans (``SIMONE`` of ``SIMONE GERBER``)
    replaces them. The result is sorted, non-overlapping, and never covers
    less than ``spans`` did.
    """
    known: dict[str, str] = {}
    for start, end, label in spans:
        known.setdefault(text[start:end], label)
    for sentinel, surface in mapping.items():
        parsed = Sentinel.parse(sentinel)
        if parsed is not None and surface:
            known.setdefault(surface, _label_for_tag(parsed.tag))

    result = list(spans)
    for surface in sorted(known, key=lambda x: (-len(x), x)):
        if not surface.strip():
            continue
        flags = re.IGNORECASE if len(surface) >= _PROPAGATE_MIN_CASELESS else 0
        pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", flags)
        for m in pattern.finditer(text):
            start, end = m.start(), m.end()
            if any(start < te and ts < end for ts, te in taken):
                continue
            hits = [sp for sp in result if start < sp[1] and sp[0] < end]
            if any(sp[0] <= start and end <= sp[1] for sp in hits):
                continue  # already covered by a span at least as long
            if any(sp[0] < start or end < sp[1] for sp in hits):
                continue  # straddles a span boundary: leave it to the detector
            result = [sp for sp in result if sp not in hits]
            result.append((start, end, known[surface]))
    result.sort(key=lambda sp: sp[0])
    return result
