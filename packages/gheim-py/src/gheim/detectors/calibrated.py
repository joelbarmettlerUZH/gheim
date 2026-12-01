"""Calibrated detector — subtracts a constant `o_bias` from the O-class
logit before argmax. Originally introduced to recover the v1 model's
"single-category mode" pathology (Müller + IBAN co-occurrence flipped the
person prediction to O); the v3 / gheim-ch-560m training pipeline
(Geonames gazetteer + overlap resolver + multi-LLM consensus labelling)
largely resolved that pathology, but the calibration still buys a small
precision/recall improvement and remains the default.

Sweep on gheim-ch-560m (see eval/calibration_sweep.json):
``o_bias=0.5`` is the Pareto-clean default — probe perfect-rate is
flat at 91.5% across bias 0.0 and 0.5, and test char-F1 lifts by
0.27pp at no probe cost. Higher biases (1.0--1.5) trade test F1 for
marginal probe gains.

Python users running this detector through ``transformers`` on fp32 or
through ``optimum.onnxruntime`` on either fp32 or q8 see the same
near-fp32 reference numbers. (A separate JS-side sweep through
``transformers.js`` showed a much larger calibration effect on the
int8 path; that gap is a JS-runtime divergence, not a quantisation
issue --- see eval/q8_quality_report.md --- and it does not affect
Python consumers.)

This is what ``default_detector()`` returns, so users get the better
behavior without having to opt in.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Annotated, Any

from ._tokcls import decode_logits, dedupe_spans, window_char_ranges
from .base import Span, snap_to_words
from .local import _DEFAULT_CHUNK_TOKENS, _DEFAULT_OVERLAP_TOKENS, DEFAULT_MODEL


@dataclass
class CalibratedDetector:
    """Local model with O-logit calibration.

    Same surface as ``LocalDetector`` (lazy weight load, sliding-window
    chunking for long inputs, threadsafe; a span's ``score`` is the mean
    token probability, as with ``aggregation_strategy="simple"``), but bypasses the HF
    ``pipeline("token-classification")`` so it can intercept raw logits
    and apply ``o_bias`` before argmax. The aggregation that follows is
    a from-scratch reimplementation of ``aggregation_strategy="simple"``:
    contiguous same-label tokens collapse into one span; offsets are
    char-level via the tokenizer's ``offset_mapping``.

    Default ``o_bias=0.5`` is the Pareto-clean point from the bias sweep
    on gheim-ch-560m: +0.27pp test char-F1 with no probe cost (91.5%
    perfect at both 0.0 and 0.5). See eval/calibration_sweep.json.
    """

    model_id: Annotated[
        str, "HuggingFace model id (token-classification head)."
    ] = DEFAULT_MODEL
    o_bias: Annotated[
        float,
        "Constant subtracted from the O-class logit before argmax. 0 = "
        "uncalibrated (matches LocalDetector). Higher values recover more "
        "suppressed entities at the cost of precision. Sweet spot per "
        "eval/calibration_sweep.json: 0.5 (Pareto-clean), 1.0 (more "
        "aggressive), 1.5+ starts trading too much precision.",
    ] = 0.5
    device: Annotated[
        str, "'auto', 'cpu', 'cuda', or 'cuda:N'."
    ] = "auto"
    dtype: Annotated[Any, "Optional torch dtype override (e.g. torch.bfloat16)."] = None
    trim_whitespace: Annotated[
        bool, "Strip leading/trailing whitespace from each span."
    ] = True
    chunk_tokens: Annotated[
        int, "Sliding-window size in model tokens. Default 510 covers a "
        "512-token model with [CLS]/[SEP] reserved.",
    ] = _DEFAULT_CHUNK_TOKENS
    chunk_overlap_tokens: Annotated[
        int, "Token overlap between consecutive windows. Default 32.",
    ] = _DEFAULT_OVERLAP_TOKENS
    batch_size: Annotated[
        int, "Forward-pass batch size for the chunked + multi-input path.",
    ] = 8

    _model: Any = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _id2label: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _o_id: int = field(default=0, init=False, repr=False)
    _device: str = field(default="cpu", init=False, repr=False)
    _load_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForTokenClassification, AutoTokenizer
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "CalibratedDetector requires `torch` and `transformers`. "
                    "Install with: uv add 'gheim[local]'"
                ) from e

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
            mdl = AutoModelForTokenClassification.from_pretrained(self.model_id)
            if self.dtype is not None:
                mdl = mdl.to(dtype=self.dtype)
            resolved_device = (
                "cuda" if (self.device == "auto" and torch.cuda.is_available())
                else "cpu" if self.device == "auto"
                else self.device
            )
            mdl = mdl.to(resolved_device).eval()
            self._device = resolved_device
            self._model = mdl
            self._id2label = mdl.config.id2label
            # Resolve "O" class id (model config or fall back to label2id).
            label2id = mdl.config.label2id
            self._o_id = int(label2id.get("O", 0))

    def detect(
        self,
        text: Annotated[str, "Input text to scan."],
        model: Annotated[
            str | None, "Per-call model override; must equal self.model_id if set."
        ] = None,
    ) -> list[Span]:
        if model is not None and model != self.model_id:
            raise ValueError(
                f"CalibratedDetector was constructed with model_id={self.model_id!r}; "
                f"per-call override {model!r} not supported."
            )
        if not text:
            return []
        self._ensure_loaded()
        return snap_to_words(text, self._detect_chunked(text))

    def _detect_chunked(self, text: str) -> list[Span]:
        """Chunk-aware inference. For inputs that fit in one window the
        chunking is a no-op; for longer ones we slide the window with
        overlap and reproject offsets back to the original text.
        """
        # Tokenize the whole input once to plan the windows; each window is
        # re-encoded on its own because the model expects [CLS]/[SEP].
        offsets_full = self._tokenizer(
            text, return_offsets_mapping=True,
            add_special_tokens=False, truncation=False,
        )["offset_mapping"]
        ranges = window_char_ranges(
            offsets_full, len(text), self.chunk_tokens, self.chunk_overlap_tokens,
        )
        return dedupe_spans(
            self._detect_window(text[a:b], char_offset=a) for a, b in ranges
        )

    def _detect_window(self, text: str, char_offset: int) -> list[Span]:
        """Single forward pass on `text`; decoding (o_bias, argmax, span
        grouping) is shared with the other backends in ``_tokcls``.
        char_offset shifts emitted spans into the original text frame."""
        import torch  # noqa: PLC0415

        enc = self._tokenizer(
            text, return_offsets_mapping=True, return_tensors="pt",
            truncation=True, max_length=self.chunk_tokens + 2,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits[0].float().cpu().numpy()
        return decode_logits(
            text, logits, offsets, self._id2label,
            o_id=self._o_id, o_bias=self.o_bias,
            trim_whitespace=self.trim_whitespace, char_offset=char_offset,
        )
