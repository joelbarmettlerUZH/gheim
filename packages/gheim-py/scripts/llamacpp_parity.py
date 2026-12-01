"""Parity + speed check: PyTorch (CPU) vs llama.cpp for gheim-ch-560m.

For each llama-server URL (one per GGUF, e.g. f16 and q8_0) this compares,
on a seeded language-stratified sample of the gheim-ch-pii-171k test split
plus long multi-window documents and a few fixed probes:

* tokenization: ``tokenizers`` (what LlamaCppDetector uses) vs the
  ``transformers`` fast tokenizer (ids and offsets), and llama-server's own
  ``/tokenize`` vs the HF ids (informational: the detector sends ids);
* logits: max |torch - llama.cpp| over every token of every window;
* spans: ``CalibratedDetector`` vs ``LlamaCppDetector`` at ``o_bias`` 0 and
  0.5 (exact (start, end, label) agreement), and strict-span F1 of each
  against the gold labels;
* CPU speed: sequential single-text wall time for both, and batched
  ``detect_batch`` for llama.cpp.

Two stages, so the PyTorch model and llama-server never share memory::

    S=packages/gheim-py/scripts/llamacpp_parity.py
    uv run python $S reference --work /tmp/parity --n 400
    # start llama-server with the f16 GGUF, then:
    uv run python $S compare --work /tmp/parity --url http://127.0.0.1:8080 \\
        --head out/gheim-ch-560m.head.npz --out eval/llamacpp_parity_f16.json
    # same for q8_0
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from gheim import LlamaCppDetector
from gheim.detectors._tokcls import window_char_ranges
from huggingface_hub import hf_hub_download

MODEL = "joelbarmettler/gheim-ch-560m"
DATASET = "joelbarmettler/gheim-ch-pii-171k"

PROBES = {
    "de": "Hallo, ich bin Hans Müller, wohnhaft an der Bahnhofstrasse 12, 8001 Zürich. "
          "Ruf mich an unter +41 79 123 45 67 oder hans.mueller@example.ch.",
    "fr": "Je m'appelle Marie Dupont, j'habite Rue de Lausanne 5, 1201 Genève. "
          "Mon IBAN est CH93 0076 2011 6238 5295 7, née le 3 mars 1985.",
    "it": "Mi chiamo Giulia Bernasconi, abito in Via Nassa 7, 6900 Lugano, "
          "telefono 091 234 56 78, email giulia.b@esempio.ch.",
    "rm": "Jau sun Gian Caduff e stun a la Via da la Staziun 3, 7000 Cuira. "
          "Mes numer da telefon è 081 252 11 22.",
    "en": "Hi, my name is Alice Smith, my email is alice@example.com and my "
          "AHV number is 756.1234.5678.97.",
}


def load_sample(n: int, n_long: int, seed: int) -> list[dict]:
    path = hf_hub_download(DATASET, "test.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rng = random.Random(seed)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
    per = n // len(by_lang)
    sample = [
        {"id": r["id"], "lang": lang, "text": r["text"],
         "gold": [(s["start"], s["end"], s["label"]) for s in r["spans"]]}
        for lang in sorted(by_lang) for r in rng.sample(by_lang[lang], per)
    ]
    # Long inputs: join 6 random same-language chunks (> 512 tokens, several windows).
    for i in range(n_long):
        lang = sorted(by_lang)[i % len(by_lang)]
        parts = rng.sample(by_lang[lang], 6)
        text, gold = "", []
        for r in parts:
            off = len(text)
            gold += [(s["start"] + off, s["end"] + off, s["label"]) for s in r["spans"]]
            text += r["text"] + "\n\n"
        sample.append({"id": f"long-{i}", "lang": lang, "text": text, "gold": gold})
    for lang, text in PROBES.items():
        sample.append({"id": f"probe-{lang}", "lang": lang, "text": text, "gold": None})
    return sample


def strict_f1(pred: list[list[tuple]], gold: list[list[tuple] | None]) -> float:
    tp = fp = fn = 0
    for p, g in zip(pred, gold, strict=True):
        if g is None:
            continue
        ps, gs = set(p), set(g)
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def keys(spans) -> list[tuple]:
    return [(s.start, s.end, s.label) for s in spans]


def reference(args: argparse.Namespace) -> None:
    """Stage 1, no server needed: PyTorch logits + spans, written to --work."""
    import torch
    from gheim import CalibratedDetector

    torch.set_num_threads(args.threads)
    sample = load_sample(args.n, args.n_long, args.seed)
    texts = [s["text"] for s in sample]
    det = CalibratedDetector(device="cpu")  # one fp32 model; o_bias switched below
    det._ensure_loaded()
    hf_tok, model = det._tokenizer, det._model

    # Windows exactly as the detectors cut them, tokenized by transformers.
    windows: list[str] = []
    for t in texts:
        offs = hf_tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        windows += [t[a:b] for a, b in window_char_ranges(offs, len(t), 510, 32)]
    encs = [hf_tok(w, truncation=True, max_length=512, return_offsets_mapping=True)
            for w in windows]
    with torch.no_grad():
        logits = [model(torch.tensor([e["input_ids"]])).logits[0].numpy() for e in encs]

    meta: dict = {"sample": sample, "windows": windows,
                  "win_ids": [e["input_ids"] for e in encs],
                  "win_offsets": [[list(o) for o in e["offset_mapping"]] for e in encs],
                  "torch_threads": args.threads, "seed": args.seed, "n_long": args.n_long}
    det.detect("warm up")
    for bias in (0.0, 0.5):
        det.o_bias = bias
        t0 = time.perf_counter()
        meta[f"spans_o{bias}"] = [keys(det.detect(t)) for t in texts]
        meta[f"torch_fp32_sequential_o{bias}_s"] = time.perf_counter() - t0
    args.work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.work / "torch_logits.npz", *logits)
    (args.work / "reference.json").write_text(json.dumps(meta))
    print(f"reference: {len(texts)} texts, {len(windows)} windows, "
          f"{meta['torch_fp32_sequential_o0.5_s']:.1f}s torch (o_bias 0.5)")


def compare(args: argparse.Namespace) -> None:
    """Stage 2, one llama-server: compare against the stored reference."""
    meta = json.loads((args.work / "reference.json").read_text())
    with np.load(args.work / "torch_logits.npz") as z:
        torch_logits = [z[f"arr_{i}"] for i in range(len(z.files))]
    sample, windows, win_ids = meta["sample"], meta["windows"], meta["win_ids"]
    texts = [s["text"] for s in sample]
    gold = [[tuple(g) for g in s["gold"]] if s["gold"] is not None else None for s in sample]
    torch_spans = {b: [[tuple(k) for k in ks] for ks in meta[f"spans_o{b}"]] for b in (0.0, 0.5)}

    det = LlamaCppDetector(head=args.head, base_url=args.url, batch_size=args.batch_size)
    det._ensure_loaded()
    res: dict = {"n_texts": len(texts), "n_windows": len(windows),
                 "n_long_texts": meta["n_long"], "total_chars": sum(map(len, texts)),
                 "total_window_tokens": sum(map(len, win_ids)),
                 "torch_threads": meta["torch_threads"]}
    for b in (0.0, 0.5):
        res[f"torch_fp32_sequential_o{b}_s"] = meta[f"torch_fp32_sequential_o{b}_s"]
        res[f"torch_o{b}_strict_f1_vs_gold"] = strict_f1(torch_spans[b], gold)
    res["tokenizers_vs_transformers_mismatched_windows"] = sum(
        (enc[0] != ids) or ([list(o) for o in enc[1]] != offs)
        for enc, ids, offs in zip(
            (det._encode_window(w) for w in windows), win_ids, meta["win_offsets"], strict=True)
    )
    with httpx.Client(base_url=args.url, timeout=60) as c:
        res["llama_tokenize_vs_hf_mismatched_windows"] = sum(
            c.post("/tokenize", json={"content": w, "add_special": True}).json()["tokens"] != ids
            for w, ids in zip(windows, win_ids, strict=True)
        )
    llama_logits = det.logits(win_ids)
    diffs = [float(np.abs(a - b).max()) for a, b in zip(torch_logits, llama_logits, strict=True)]
    res["max_abs_logit_diff"] = max(diffs)
    res["median_window_max_abs_logit_diff"] = float(np.median(diffs))
    res["token_argmax_agreement"] = float(np.mean(np.concatenate([
        a.argmax(-1) == b.argmax(-1) for a, b in zip(torch_logits, llama_logits, strict=True)
    ])))
    for bias in (0.0, 0.5):
        det.o_bias = bias
        det.detect("warm up")
        t0 = time.perf_counter()
        spans = [keys(det.detect(t)) for t in texts]
        res[f"llama_sequential_o{bias}_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        batched = [keys(s) for s in det.detect_batch(texts)]
        res[f"llama_batched_o{bias}_s"] = time.perf_counter() - t0
        same = [a == b for a, b in zip(spans, torch_spans[bias], strict=True)]
        res[f"o{bias}_identical_span_lists"] = f"{sum(same)}/{len(same)}"
        res[f"o{bias}_batch_equals_sequential"] = batched == spans
        ref_set = {(i, *k) for i, ks in enumerate(torch_spans[bias]) for k in ks}
        got_set = {(i, *k) for i, ks in enumerate(spans) for k in ks}
        res[f"o{bias}_span_agreement_jaccard"] = len(ref_set & got_set) / max(1, len(ref_set | got_set))
        res[f"o{bias}_strict_f1_vs_gold"] = strict_f1(spans, gold)
        res[f"o{bias}_differing"] = [
            {"id": sample[i]["id"], "torch": torch_spans[bias][i], "llama": spans[i]}
            for i, s in enumerate(same) if not s
        ]
    print(json.dumps(res, indent=1))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("reference", help="PyTorch pass; writes --work")
    r.add_argument("--n", type=int, default=400)
    r.add_argument("--n-long", type=int, default=20)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--threads", type=int, default=16)
    c = sub.add_parser("compare", help="one llama-server against --work")
    c.add_argument("--url", required=True)
    c.add_argument("--head", required=True)
    c.add_argument("--batch-size", type=int, default=8)
    c.add_argument("--out", type=Path)
    for p in (r, c):
        p.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    (reference if args.stage == "reference" else compare)(args)


if __name__ == "__main__":
    main()
