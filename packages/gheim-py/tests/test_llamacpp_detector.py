"""LlamaCppDetector: unit tests with the HTTP layer mocked, plus an opt-in
integration test against a real llama-server.

The unit tests build a tiny head (3 labels over a 4-dim "hidden state") and a
fake llama-server that returns, for each token, a hidden state chosen from
the token's surface form, so the expected spans are known exactly. The
tokenizer is the real gheim-ch-560m ``tokenizer.json`` (from the HF cache or
Hub); tests skip if it cannot be loaded.

Integration (needs a running ``llama-server --embeddings --pooling none``
with the gheim GGUF)::

    GHEIM_LLAMACPP_URL=http://127.0.0.1:8080 \\
    GHEIM_LLAMACPP_HEAD=/path/gheim-ch-560m.head.npz \\
    uv run pytest packages/gheim-py/tests/test_llamacpp_detector.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from gheim import LlamaCppDetector
from gheim.detectors._tokcls import decode_logits, dedupe_spans, window_char_ranges

tokenizers = pytest.importorskip("tokenizers")

MODEL = "joelbarmettler/gheim-ch-560m"
LABELS = ["O", "B-private_person", "E-private_person"]
# Hidden states: unit vectors; the head maps dim k to label k (dim 3 = O too).
H_O, H_B, H_E = [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]


@pytest.fixture(scope="module")
def tokenizer_json() -> Path:
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(MODEL, "tokenizer.json"))
    except Exception as e:  # pragma: no cover - offline without cache
        pytest.skip(f"tokenizer.json for {MODEL} unavailable: {e}")


@pytest.fixture
def head(tmp_path: Path) -> Path:
    weight = np.zeros((3, 4), dtype=np.float32)
    weight[0, 0] = weight[1, 1] = weight[2, 2] = 10.0
    path = tmp_path / "head.npz"
    np.savez(path, weight=weight, bias=np.zeros(3, dtype=np.float32), labels=np.array(LABELS))
    return path


class FakeServer:
    """Mimics llama-server's /embeddings with --pooling none."""

    def __init__(self, tok_path: Path, names: dict[str, list[float]]):
        self.tok = tokenizers.Tokenizer.from_file(str(tok_path))
        self.names = names  # token piece -> hidden state
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embeddings"
        body = json.loads(request.content)
        self.requests.append({"body": body, "auth": request.headers.get("authorization")})
        out = []
        for i, ids in enumerate(body["content"]):
            rows = [self.names.get(self.tok.id_to_token(t), H_O) for t in ids]
            out.append({"index": i, "embedding": rows})
        return httpx.Response(200, json=out[::-1])  # order must not matter


def make(tok: Path, head: Path, server: FakeServer, **kw) -> LlamaCppDetector:
    client = httpx.Client(base_url="http://llama", transport=httpx.MockTransport(server))
    return LlamaCppDetector(head=str(head), tokenizer=str(tok), client=client, **kw)


def test_spans_offsets_and_auth(tokenizer_json: Path, head: Path) -> None:
    server = FakeServer(tokenizer_json, {"▁Hans": H_B, "▁Müller": H_E})
    det = make(tokenizer_json, head, server, api_key="k", o_bias=0.0)
    text = "Hallo, ich bin Hans Müller aus Bern."
    [span] = det.detect(text)
    assert (span.label, span.text) == ("private_person", "Hans Müller")
    assert text[span.start:span.end] == "Hans Müller"
    assert 0.99 < span.score <= 1.0
    sent = server.requests[0]["body"]["content"][0]
    assert sent[0] == 0 and sent[-1] == 2  # <s> ... </s>
    assert server.requests[0]["auth"] == "Bearer k"


def test_long_input_is_windowed_and_batched(tokenizer_json: Path, head: Path) -> None:
    server = FakeServer(tokenizer_json, {"▁Hans": H_B, "▁Müller": H_E})
    det = make(tokenizer_json, head, server, chunk_tokens=64, chunk_overlap_tokens=16,
               batch_size=4)
    filler = "Das Wetter ist heute schön und es regnet nicht. " * 30
    text = "Hans Müller. " + filler + "Hans Müller. " + filler + "Hans Müller."
    spans = det.detect(text)
    assert [s.text for s in spans] == ["Hans Müller"] * 3
    assert [s.start for s in spans] == [i for i in range(len(text))
                                        if text.startswith("Hans Müller", i)]
    windows = [w for r in server.requests for w in r["body"]["content"]]
    assert len(windows) > 4  # several windows, spread over several requests
    assert all(len(r["body"]["content"]) <= 4 for r in server.requests)
    assert all(len(w) <= 66 for w in windows)


def test_detect_batch_keeps_positions(tokenizer_json: Path, head: Path) -> None:
    server = FakeServer(tokenizer_json, {"▁Hans": H_B, "▁Müller": H_E})
    det = make(tokenizer_json, head, server)
    out = det.detect_batch(["Hans Müller", "", "nichts hier"])
    assert [[s.text for s in o] for o in out] == [["Hans Müller"], [], []]
    assert len(server.requests) == 1


def test_pooled_server_is_rejected(tokenizer_json: Path, head: Path) -> None:
    def pooled(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]}])

    client = httpx.Client(base_url="http://llama", transport=httpx.MockTransport(pooled))
    det = LlamaCppDetector(head=str(head), tokenizer=str(tokenizer_json), client=client)
    with pytest.raises(RuntimeError, match="--pooling none"):
        det.detect("Hans Müller")


def test_model_override_rejected(head: Path) -> None:
    with pytest.raises(ValueError, match="per-call model override"):
        LlamaCppDetector(head=str(head)).detect("x", model="other")


def test_window_plan() -> None:
    offs = [(i, i + 1) for i in range(10)]
    assert window_char_ranges(offs, 10, 10, 2) == [(0, 10)]
    assert window_char_ranges(offs, 10, 4, 1) == [(0, 4), (3, 7), (6, 10)]
    with pytest.raises(ValueError):
        window_char_ranges(offs, 10, 4, 4)


def test_decode_groups_categories_and_applies_o_bias() -> None:
    id2label = dict(enumerate(LABELS))
    text = "Hans Müller"
    offsets = [(0, 0), (0, 4), (5, 11), (0, 0)]
    # Second token is only barely O: o_bias flips it to the person label.
    logits = np.array([[5, 0, 0], [0, 5, 0], [1.0, 0, 0.8], [5, 0, 0]], dtype=np.float32)
    assert [s.text for s in decode_logits(text, logits, offsets, id2label)] == ["Hans"]
    [span] = decode_logits(text, logits, offsets, id2label, o_bias=0.5)
    assert (span.text, span.start, span.end) == ("Hans Müller", 0, 11)
    shifted = decode_logits(text, logits, offsets, id2label, o_bias=0.5, char_offset=7)
    assert (shifted[0].start, shifted[0].end) == (7, 18)
    assert dedupe_spans([[span], [span]]) == [span]


# ── integration ─────────────────────────────────────────────────────────

_URL = os.getenv("GHEIM_LLAMACPP_URL")
_HEAD = os.getenv("GHEIM_LLAMACPP_HEAD")


@pytest.mark.skipif(not (_URL and _HEAD), reason="set GHEIM_LLAMACPP_URL and GHEIM_LLAMACPP_HEAD")
def test_real_server_finds_pii_in_four_languages_and_long_input() -> None:
    """Token-level parity with PyTorch is measured by
    scripts/llamacpp_parity.py; this checks the wiring end to end."""
    det = LlamaCppDetector(base_url=_URL, head=_HEAD)
    long_text = ("Kontakt: hans.mueller@example.ch. " + "Lorem ipsum dolor sit amet. " * 150
                 + "Gezeichnet, Hans Müller, Bern.")
    cases = {
        "Hallo, ich bin Hans Müller, Bahnhofstrasse 12, 8001 Zürich.":
            {("private_person", "Hans Müller"), ("private_address", "Bahnhofstrasse 12, 8001 Zürich")},
        "Je m'appelle Marie Dupont, écrivez à marie.dupont@example.ch.":
            {("private_person", "Marie Dupont"), ("private_email", "marie.dupont@example.ch")},
        "Mi chiamo Giulia Bernasconi e abito a Lugano.": {("private_person", "Giulia Bernasconi")},
        "Jau sun Gian Caduff.": {("private_person", "Gian Caduff")},
        long_text: {("private_email", "hans.mueller@example.ch"), ("private_person", "Hans Müller")},
    }
    texts = list(cases)
    for text, spans in zip(texts, det.detect_batch(texts), strict=True):
        assert all(text[s.start:s.end] == s.text for s in spans)
        assert cases[text] <= {(s.label, s.text) for s in spans}, spans
    assert len(det._tok.encode(long_text).ids) > 512  # really multi-window
