"""Convert gheim-ch-560m to GGUF for llama.cpp, plus a classification-head sidecar.

llama.cpp has no token-classification head, but it runs XLM-RoBERTa encoders
(the BERT graph, as for bge-m3) and ``llama-server --embeddings --pooling none``
returns the final hidden state of every token. This script writes:

* ``<name>-<outtype>.gguf`` per requested ``--outtype`` (f16, q8_0, ...): the
  encoder. llama.cpp's converter knows ``XLMRobertaForSequenceClassification``
  but not ``...ForTokenClassification``; the two checkpoints have the same
  tensor names (a linear ``classifier`` on top of ``roberta``), so we stage the
  checkpoint with its architecture renamed. The converter then also stores the
  head as ``cls.output.*`` and the labels as
  ``bert.classifier.output_labels``. llama.cpp loads but does not use them with
  ``--pooling none``; they make the GGUF self-describing.
* ``<name>.head.npz``: the classifier ``weight`` [num_labels, hidden] and
  ``bias`` [num_labels] in float32 and the ``labels`` in id order. This is what
  ``gheim.LlamaCppDetector`` multiplies the hidden states with, client side.

The converter comes from a llama.cpp checkout (``--llama-cpp``); it imports
its own ``gguf-py`` from that tree. Run from the repo root, e.g.::

    uv run --with sentencepiece --with 'protobuf<5' \\
        python packages/gheim-py/scripts/convert_gguf.py \\
        --llama-cpp ~/src/llama.cpp --outdir out/ --outtype f16 --outtype q8_0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_MODEL = "joelbarmettler/gheim-ch-560m"
_CONVERTER_ARCH = "XLMRobertaForSequenceClassification"
_SOURCE_ARCH = "XLMRobertaForTokenClassification"


def resolve_model_dir(model: str) -> Path:
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=[
        "config.json", "model.safetensors", "sentencepiece.bpe.model",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    ]))


def stage_checkpoint(src: Path, dst: Path) -> None:
    """Symlink the checkpoint into ``dst`` with ``architectures`` renamed."""
    config = json.loads((src / "config.json").read_text())
    archs = config.get("architectures") or []
    if archs != [_SOURCE_ARCH]:
        raise SystemExit(f"expected architectures [{_SOURCE_ARCH!r}], got {archs!r}")
    config["architectures"] = [_CONVERTER_ARCH]
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    for f in src.iterdir():
        if f.name != "config.json" and f.is_file():
            (dst / f.name).symlink_to(f.resolve())


def export_head(src: Path, out: Path) -> None:
    import numpy as np
    from safetensors import safe_open

    config = json.loads((src / "config.json").read_text())
    id2label = {int(k): v for k, v in config["id2label"].items()}
    labels = [id2label[i] for i in range(len(id2label))]
    with safe_open(str(src / "model.safetensors"), framework="np") as f:
        weight = f.get_tensor("classifier.weight").astype(np.float32)
        bias = f.get_tensor("classifier.bias").astype(np.float32)
    if weight.shape != (len(labels), config["hidden_size"]) or bias.shape != (len(labels),):
        raise SystemExit(f"unexpected head shapes {weight.shape} / {bias.shape}")
    np.savez(out, weight=weight, bias=bias, labels=np.array(labels))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local directory.")
    p.add_argument("--llama-cpp", required=True, type=Path,
                   help="llama.cpp checkout containing convert_hf_to_gguf.py and gguf-py/.")
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--outtype", action="append", choices=["f32", "f16", "bf16", "q8_0"],
                   help="GGUF weight type; repeatable. Default: f16 and q8_0.")
    p.add_argument("--name", default=None, help="Output file stem. Default: model name.")
    args = p.parse_args()

    src = resolve_model_dir(args.model)
    name = args.name or args.model.rstrip("/").split("/")[-1]
    converter = args.llama_cpp.expanduser() / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise SystemExit(f"{converter} not found")
    args.outdir.mkdir(parents=True, exist_ok=True)

    head = args.outdir / f"{name}.head.npz"
    export_head(src, head)
    print(f"wrote {head}")

    with tempfile.TemporaryDirectory(prefix="gheim-gguf-") as tmp:
        stage_checkpoint(src, Path(tmp))
        for outtype in args.outtype or ["f16", "q8_0"]:
            out = args.outdir / f"{name}-{outtype}.gguf"
            subprocess.run(
                [sys.executable, str(converter), tmp, "--outtype", outtype, "--outfile", str(out)],
                check=True,
            )
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
