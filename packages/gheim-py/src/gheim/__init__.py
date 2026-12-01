"""gheim — PII round-trip for LLM APIs.

Public API:

- ``Session`` — per-request state (sentinel mapping)
- ``LocalDetector`` / ``RemoteDetector`` / ``LlamaCppDetector`` — pluggable PII
  detection backends
- ``anonymize`` / ``deanonymize`` — message-level helpers
- ``anonymize_text`` / ``deanonymize_text`` — string-level helpers
- ``deanonymize_stream`` — wrap a chunk iterator
- ``gheim.openai.OpenAI`` — drop-in OpenAI client (subpackage import)
"""
from .core.session import ApplySpansResult, MergedSpan, Session
from .core.stream import StreamDeanonymizer
from .detectors import (
    CalibratedDetector,
    CompositeDetector,
    CustomPattern,
    Detector,
    LlamaCppDetector,
    LocalDetector,
    RemoteDetector,
    Span,
    default_detector,
)
from .plain import (
    anonymize,
    anonymize_messages,
    anonymize_text,
    deanonymize,
    deanonymize_stream,
    deanonymize_text,
)

__version__ = "0.1.14"

__all__ = [
    "ApplySpansResult",
    "CalibratedDetector",
    "CompositeDetector",
    "CustomPattern",
    "Detector",
    "LlamaCppDetector",
    "LocalDetector",
    "MergedSpan",
    "RemoteDetector",
    "Session",
    "Span",
    "StreamDeanonymizer",
    "__version__",
    "anonymize",
    "anonymize_messages",
    "anonymize_text",
    "deanonymize",
    "deanonymize_stream",
    "deanonymize_text",
    "default_detector",
]
