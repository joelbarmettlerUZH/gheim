<div align="center">

<p align="center">
  <img src="https://raw.githubusercontent.com/joelbarmettlerUZH/gheim/main/assets/logo.png" alt="gheim" width="420">
</p>

<p align="center"><strong>PII round-trip for LLM APIs. Anonymise before the request, de-anonymise the stream on the way back.</strong></p>

<p align="center">
  <a href="https://gheim.ch"><img src="https://img.shields.io/badge/demo-gheim.ch-black" alt="gheim.ch"></a>
  <a href="https://pypi.org/project/gheim/"><img src="https://img.shields.io/pypi/v/gheim?color=blue&label=PyPI" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/gheim"><img src="https://img.shields.io/npm/v/gheim?color=blue&label=npm" alt="npm"></a>
  <a href="https://huggingface.co/joelbarmettler/gheim-ch-560m"><img src="https://img.shields.io/badge/HF%20model-gheim--ch--560m-yellow" alt="HF model"></a>
  <a href="https://huggingface.co/datasets/joelbarmettler/gheim-ch-pii-212k"><img src="https://img.shields.io/badge/HF%20dataset-gheim--ch--pii--212k-yellow" alt="HF dataset"></a>
  <a href="https://github.com/joelbarmettlerUZH/gheim/pkgs/container/gheim-server"><img src="https://img.shields.io/badge/ghcr.io-gheim--server-blue" alt="ghcr"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="Apache 2.0"></a>
  <a href="https://github.com/joelbarmettlerUZH/gheim"><img src="https://img.shields.io/github/stars/joelbarmettlerUZH/gheim?style=social" alt="GitHub stars"></a>
</p>

</div>

---

Swiss companies want to use GPT, Claude, and Gemini. Their lawyers do not.
Every prompt with a customer name, a Swiss address, or an IBAN is a compliance
problem the moment it crosses the Atlantic.

`gheim` solves it locally. A small on-device model finds the PII, swaps it for
stable sentinels, sends the redacted text to any LLM, and restores the
originals as the response streams back. The user sees `Joel`. OpenAI only ever
sees `<PERSON_1>`.

The round-trip is four steps: (1) detect PII spans on the input, (2) swap
each span for a stable sentinel like `<PERSON_1>` or `<ACCOUNT_1>`, (3)
send the redacted text to any LLM, (4) substitute the originals back into
the response on the way out, including across SSE token boundaries via a
bounded hold-back buffer.

## What ships

| | what | where | how |
|---|---|---|---|
| 🌐 | Live demo | [gheim.ch](https://gheim.ch) | runs the model in your browser |
| 🐍 | Python SDK | [`packages/gheim-py`](packages/gheim-py) · [PyPI](https://pypi.org/project/gheim/) | `uv add "gheim[openai]"` |
| 🟦 | JS / TS SDK | [`packages/gheim-js`](packages/gheim-js) · [npm](https://www.npmjs.com/package/gheim) | `npm install gheim openai` |
| 🐳 | Detection server | [`server`](server) | `docker pull ghcr.io/joelbarmettlerUZH/gheim-server` |
| 🤗 | Model | [`gheim-ch-560m`](https://huggingface.co/joelbarmettler/gheim-ch-560m) · [model card](MODEL_CARD.md) | 560M, Apache 2.0, ONNX int8 |
| 📚 | Dataset | [`gheim-ch-pii-212k`](https://huggingface.co/datasets/joelbarmettler/gheim-ch-pii-212k) · [dataset card](DATASET_CARD.md) | 212k chunks, 5 langs, CC BY 4.0 |

## Quick start

### Python · drop-in OpenAI client

```bash
uv add "gheim[local,openai]"
```

```python
from gheim.openai import OpenAI    # same constructor as openai.OpenAI

client = OpenAI()  # detector defaults to joelbarmettler/gheim-ch-560m
r = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hi, my name is Joel."}],
)
# r.choices[0].message.content contains "Joel".
# OpenAI only ever saw "<PERSON_1>".
```

Custom endpoint or key (e.g. OpenRouter, local vLLM) — pass straight through:

```python
client = OpenAI(api_key="sk-or-...", base_url="https://openrouter.ai/api/v1")
```

Streaming, async (`AsyncOpenAI`), tool calls, and 9 other text-carrying
endpoints (`responses`, `embeddings`, `moderations`, `audio.*`, `images.*`)
are wrapped automatically. See the
[Python SDK README](packages/gheim-py/README.md) for the full surface.

### JavaScript / TypeScript

```bash
npm install gheim openai @huggingface/transformers
```

```ts
import { OpenAI } from "gheim/openai";

const client = new OpenAI();  // detector defaults to gheim-ch-560m
const r = await client.chat.completions.create({
  model: "gpt-4o",
  messages: [{ role: "user", content: "Hi, my name is Joel." }],
});
```

`apiKey` and `baseURL` work at the top level (mirrors the official
`openai` client). Dual ESM + CJS, full `.d.ts`, Node 18+, Bun 1.1+,
modern browsers (auto WebGPU + WASM fallback). See the
[JS SDK README](packages/gheim-js/README.md).

### Self-host the detection server

```bash
docker run -p 8080:8080 -e GHEIM_API_KEYS=your-key \
  ghcr.io/joelbarmettlerUZH/gheim-server:latest
```

```python
from gheim import RemoteDetector
det = RemoteDetector(base_url="http://your-host:8080", api_key="your-key")
```

Model weights are baked into the image, `HF_HUB_OFFLINE=1` at runtime;
works in air-gapped environments. `latest` follows `main`; pin a release tag
(`0.1.2`, and `v0.1.3` onwards) or the digest from its GitHub release notes.
Images up to 0.1.1 served `openai/privacy-filter`, not `gheim-ch-560m`. See the [server README](server/README.md).

## The Swiss-tuned model

`joelbarmettler/gheim-ch-560m` is the default detector when running locally:
a fine-tune of `xlm-roberta-large` on the 212k-chunk `gheim-ch-pii-212k`
dataset across the four official Swiss languages (de_CH, fr_CH, it_CH, rm)
plus English.

| | strict-span F1 | char F1 |
|---|---:|---:|
| `gheim-ch-560m` (this) | **0.910** | **0.946** |
| `openai/privacy-filter` (1.4B MoE, ONNX, zero-shot) | 0.449 | 0.619 |
| Microsoft Presidio Analyzer | 0.398 | 0.501 |
| `Davlan/xlm-roberta-base-ner-hrl` (PER cell) | n/a | 0.733 PER |
| spaCy `de/fr/it_core_news_lg` (PER cell) | n/a | 0.574 PER |

All contestants scored on the same 21,246-chunk held-out test split.
Full comparison matrix and methodology in [`MODEL_CARD.md`](MODEL_CARD.md);
every number above comes from [`eval/RELEASE_NUMBERS.md`](eval/RELEASE_NUMBERS.md),
the single source of truth for released figures.

A sibling checkpoint, [`gheim-ch-560m-research`](https://huggingface.co/joelbarmettler/gheim-ch-560m-research),
transfers better to Swiss news text but is licensed **CC BY-NC-SA 4.0 with a
Reuters research-only rider: non-commercial use only**.

The model also ships as `onnx/model_quantized.onnx` (int8, 562 MB) and
`onnx/model_fp16.onnx` (fp16, 1.1 GB), so the demo at [gheim.ch](https://gheim.ch)
runs entirely in the browser via `@huggingface/transformers` (fp16 on WebGPU,
int8 otherwise).

## The dataset

`joelbarmettler/gheim-ch-pii-212k` is the training corpus released with the
model. 212,503 chunks (179,355 real, 33,148 synthetic) across de_CH / fr_CH /
it_CH / rm / en, 8 PII categories, BIOES-tagged, split 170,001 / 21,256 /
21,246. Annotations are machine-generated (three open-weights LLM labellers
plus checksum-validated regex augmentation, with synthetic gap-fill for
sparse cells). See [`DATASET_CARD.md`](DATASET_CARD.md) for the curation
pipeline, the label-noise audit, per-cell distribution, and reuse
instructions.

## License

Apache 2.0; see [LICENSE](LICENSE). The published model weights and the
training dataset are licensed Apache 2.0 and CC BY 4.0 respectively;
attribution to the upstream `swiss-ai/apertus-pretrain-*` corpora is
required when reusing the dataset.

## Citation

```bibtex
@software{barmettler2026gheim,
  author = {Barmettler, Joel},
  title  = {gheim: PII Round-Trip for LLM APIs},
  year   = {2026},
  url    = {https://github.com/joelbarmettlerUZH/gheim}
}
```
