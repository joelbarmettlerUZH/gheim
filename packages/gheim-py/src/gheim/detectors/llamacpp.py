"""llama.cpp detector backend: the encoder runs in ``llama-server``, the
token-classification head and the decoding run here.

llama.cpp has no token-classification head, but it runs the XLM-RoBERTa
encoder of gheim-ch-560m (converted with
``packages/gheim-py/scripts/convert_gguf.py``), and
``llama-server --embeddings --pooling none`` returns the final hidden state
of every input token. This detector

1. tokenizes with the model's own HF tokenizer (``tokenizer.json`` via the
   ``tokenizers`` library), so character offsets come from the same
   tokenization the model was trained with;
2. sends the token ids (with ``<s>``/``</s>``) to ``/embeddings``;
3. multiplies the hidden states with the classifier head from the
   ``.head.npz`` sidecar (numpy, no torch);
4. decodes and windows exactly like ``CalibratedDetector`` (shared code in
   ``_tokcls``), then widens spans to whole words.

Start the server with::

    llama-server -m gheim-ch-560m-q8_0.gguf --embeddings --pooling none \\
        -c 4096 -np 8 -b 4096 -ub 4096

``-c / -np`` must leave at least 512 tokens per slot, and ``-ub`` must hold a
whole 512-token window (encoders are not split across micro-batches).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import httpx

from ._tokcls import decode_logits, dedupe_spans, window_char_ranges
from .base import Span, snap_to_words
from .local import _DEFAULT_CHUNK_TOKENS, _DEFAULT_OVERLAP_TOKENS, DEFAULT_MODEL

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_GGUF_REPO = "joelbarmettler/gheim-ch-560m-gguf"
DEFAULT_HEAD_FILENAME = "gheim-ch-560m.head.npz"


@dataclass
class LlamaCppDetector:
    """PII detection against a ``llama-server`` serving the gheim GGUF.

    Same decoding as ``CalibratedDetector`` with the same ``o_bias``; the
    spans differ only where llama.cpp's f16 / q8_0 arithmetic flips a
    borderline token (see eval/llamacpp_parity_*.json). Needs only
    ``httpx``, ``numpy`` and ``tokenizers`` client side. Install with
    ``uv add 'gheim[llamacpp]'``.

    The tokenizer and head are loaded lazily on the first ``detect``;
    by default they come from the Hugging Face Hub (``tokenizer`` from the
    model repo, the head from ``head_repo``). Pass local paths to run
    offline.
    """

    base_url: Annotated[
        str | None, "llama-server URL. Falls back to GHEIM_LLAMACPP_URL, then localhost:8080."
    ] = None
    api_key: Annotated[
        str | None, "llama-server --api-key, if set. Falls back to GHEIM_LLAMACPP_API_KEY."
    ] = None
    head: Annotated[
        str | None,
        "Path to the classifier-head sidecar (.head.npz) written by convert_gguf.py. "
        "None downloads head_filename from head_repo.",
    ] = None
    head_repo: Annotated[str, "HF repo holding the GGUFs and the head sidecar."] = DEFAULT_GGUF_REPO
    head_filename: Annotated[str, "Sidecar file name inside head_repo."] = DEFAULT_HEAD_FILENAME
    tokenizer: Annotated[
        str,
        "HF model id, a directory containing tokenizer.json, or a tokenizer.json path. "
        "Must be the tokenizer of the converted model.",
    ] = DEFAULT_MODEL
    o_bias: Annotated[
        float, "Subtracted from the O logit before argmax, as in CalibratedDetector. "
        "0 = plain argmax.",
    ] = 0.5
    trim_whitespace: Annotated[bool, "Strip leading/trailing whitespace from each span."] = True
    chunk_tokens: Annotated[int, "Sliding-window size in model tokens (see LocalDetector)."] = (
        _DEFAULT_CHUNK_TOKENS
    )
    chunk_overlap_tokens: Annotated[int, "Token overlap between consecutive windows."] = (
        _DEFAULT_OVERLAP_TOKENS
    )
    batch_size: Annotated[
        int, "Windows per /embeddings request. Match the server's --parallel."
    ] = 8
    timeout: Annotated[float, "Per-request timeout in seconds."] = 60.0
    client: Annotated[httpx.Client | None, "Pre-built httpx client; created on demand if None."] = (
        None
    )

    _tok: Any = field(default=None, init=False, repr=False)
    _cls_sep: tuple[int, int] = field(default=(0, 2), init=False, repr=False)
    _weight: Any = field(default=None, init=False, repr=False)
    _bias: Any = field(default=None, init=False, repr=False)
    _id2label: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _o_id: int = field(default=0, init=False, repr=False)
    _owns_client: bool = field(default=False, init=False, repr=False)
    _load_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.base_url = (
            self.base_url or os.getenv("GHEIM_LLAMACPP_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        if self.api_key is None:
            self.api_key = os.getenv("GHEIM_LLAMACPP_API_KEY")
        self._owns_client = self.client is None

    # ── loading ──────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._weight is not None:
            return
        with self._load_lock:
            if self._weight is not None:
                return
            try:
                import numpy as np
                from tokenizers import Tokenizer
            except ImportError as e:  # pragma: no cover - import guard
                raise ImportError(
                    "LlamaCppDetector requires `numpy` and `tokenizers`. "
                    "Install with: uv add 'gheim[llamacpp]'"
                ) from e

            tok = Tokenizer.from_file(str(_resolve_file(self.tokenizer, "tokenizer.json")))
            tok.no_truncation()
            tok.no_padding()
            cls_id, sep_id = tok.token_to_id("<s>"), tok.token_to_id("</s>")
            if cls_id is None or sep_id is None:
                raise ValueError("tokenizer has no <s> / </s> tokens; not an XLM-R tokenizer?")

            head_path = Path(self.head) if self.head else _hub_file(
                self.head_repo, self.head_filename
            )
            with np.load(head_path, allow_pickle=False) as npz:
                weight = npz["weight"].astype(np.float32)
                bias = npz["bias"].astype(np.float32)
                labels = [str(x) for x in npz["labels"]]
            if weight.shape[0] != len(labels) or bias.shape != (len(labels),):
                raise ValueError(f"malformed head sidecar {head_path}")
            self._id2label = dict(enumerate(labels))
            self._o_id = labels.index("O") if "O" in labels else 0
            self._bias = bias
            self._tok, self._cls_sep = tok, (cls_id, sep_id)
            self._weight = weight  # set last: the readiness flag

    def _http(self) -> httpx.Client:
        if self.client is None:
            self.client = httpx.Client(base_url=self.base_url or DEFAULT_BASE_URL,
                                       timeout=self.timeout)
        return self.client

    # ── inference ────────────────────────────────────────────────────────

    def _hidden_states(self, batch: list[list[int]]) -> list[Any]:
        """POST token ids to llama-server; one [n_tokens, hidden] array per input."""
        import numpy as np

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        resp = self._http().post("/embeddings", json={"content": batch}, headers=headers)
        resp.raise_for_status()
        items = resp.json()
        if isinstance(items, dict):  # single input answered without the list wrapper
            items = [items]
        items = sorted(items, key=lambda it: int(it.get("index", 0)))
        if len(items) != len(batch):
            raise RuntimeError(f"llama-server returned {len(items)} results for {len(batch)} inputs")
        out = []
        for ids, item in zip(batch, items, strict=True):
            hidden = np.asarray(item["embedding"], dtype=np.float32)
            if hidden.ndim != 2 or hidden.shape[0] != len(ids):
                raise RuntimeError(
                    "llama-server must run with `--embeddings --pooling none` "
                    f"(got embedding shape {hidden.shape} for {len(ids)} tokens)"
                )
            out.append(hidden)
        return out

    def logits(self, token_ids: list[list[int]]) -> list[Any]:
        """Per-token logits for already-tokenized windows (incl. special tokens).

        Exposed for parity checks against the PyTorch model.
        """
        self._ensure_loaded()
        out = []
        for i in range(0, len(token_ids), self.batch_size):
            for hidden in self._hidden_states(token_ids[i:i + self.batch_size]):
                if hidden.shape[1] != self._weight.shape[1]:
                    raise RuntimeError(
                        f"hidden size {hidden.shape[1]} does not match the head "
                        f"({self._weight.shape[1]}); wrong GGUF or head sidecar?"
                    )
                out.append(hidden @ self._weight.T + self._bias)
        return out

    def _encode_window(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """``<s> tokens </s>``, truncated to ``chunk_tokens`` like
        ``tokenizer(text, truncation=True, max_length=chunk_tokens + 2)``."""
        enc = self._tok.encode(text, add_special_tokens=False)
        n = self.chunk_tokens
        cls_id, sep_id = self._cls_sep
        return [cls_id, *enc.ids[:n], sep_id], [(0, 0), *enc.offsets[:n], (0, 0)]

    def detect(
        self,
        text: Annotated[str, "Source text to scan for PII."],
        *,
        model: Annotated[str | None, "Unsupported; the server decides the model."] = None,
    ) -> list[Span]:
        if not text:
            return []
        return self.detect_batch([text], model=model)[0]

    def detect_batch(
        self,
        texts: Annotated[list[str], "Source texts; all windows go out in batched requests."],
        *,
        model: Annotated[str | None, "Unsupported; the server decides the model."] = None,
    ) -> list[list[Span]]:
        if model is not None:
            raise ValueError("LlamaCppDetector serves whatever GGUF llama-server loaded; "
                             "per-call model override not supported.")
        if not texts:
            return []
        self._ensure_loaded()
        # (input index, char offset, window text, ids, offsets) per window.
        plan: list[tuple[int, int, str, list[int], list[tuple[int, int]]]] = []
        for idx, text in enumerate(texts):
            if not text:
                continue
            offsets = self._tok.encode(text, add_special_tokens=False).offsets
            for a, b in window_char_ranges(
                offsets, len(text), self.chunk_tokens, self.chunk_overlap_tokens,
            ):
                sub = text[a:b]
                plan.append((idx, a, sub, *self._encode_window(sub)))
        logits = self.logits([ids for _, _, _, ids, _ in plan])

        per_input: list[list[list[Span]]] = [[] for _ in texts]
        for (idx, a, sub, _, offsets), lg in zip(plan, logits, strict=True):
            per_input[idx].append(decode_logits(
                sub, lg, offsets, self._id2label,
                o_id=self._o_id, o_bias=self.o_bias,
                trim_whitespace=self.trim_whitespace, char_offset=a,
            ))
        return [snap_to_words(texts[i], dedupe_spans(w)) for i, w in enumerate(per_input)]

    def close(self) -> None:
        if self.client is not None and self._owns_client:
            self.client.close()
            self.client = None

    def __enter__(self) -> LlamaCppDetector:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _hub_file(repo: str, filename: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover - import guard
        raise ImportError(
            f"Downloading {filename} from {repo} needs `huggingface_hub` "
            "(uv add 'gheim[llamacpp]'), or pass a local path."
        ) from e
    return Path(hf_hub_download(repo, filename))


def _resolve_file(ref: str, filename: str) -> Path:
    """A file path, a directory containing ``filename``, or an HF repo id."""
    path = Path(ref).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        return path / filename
    return _hub_file(ref, filename)
