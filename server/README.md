<div align="center">

<p align="center">
  <img src="https://github.com/joelbarmettlerUZH/gheim/blob/main/assets/logo.png" alt="gheim" width="360">
</p>

<p align="center"><strong>gheim-server. PII detection HTTP server, pairs with the <code>gheim</code> client libraries.</strong></p>

<p align="center">
  <a href="https://github.com/joelbarmettlerUZH/gheim/pkgs/container/gheim-server"><img src="https://img.shields.io/badge/ghcr.io-gheim--server-blue" alt="ghcr"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="Apache 2.0"></a>
</p>

</div>

See the [monorepo README](https://github.com/joelbarmettlerUZH/gheim) for the
product pitch.

## Run

```bash
docker run -p 8080:8080 ghcr.io/joelbarmettlerUZH/gheim-server:latest
```

`latest` follows `main`. Each release is also tagged `X.Y.Z` and (from 0.1.3) `vX.Y.Z`,
and its GitHub release notes list the image digest; pin
`ghcr.io/joelbarmettleruzh/gheim-server@sha256:…` for a reference that can never move.

With API-key auth:

```bash
docker run -p 8080:8080 \
  -e GHEIM_API_KEYS=key_a,key_b \
  ghcr.io/joelbarmettlerUZH/gheim-server:latest
```

The image bakes the `joelbarmettler/gheim-ch-560m` weights at build time and serves that model by
default. No HuggingFace download at runtime. `HF_HUB_OFFLINE=1` — works in air-gapped
environments. Images up to 0.1.1 baked and served `openai/privacy-filter`; to serve it (or any other
model) rebuild with `--build-arg GHEIM_DEFAULT_MODEL=<hf-id>`: the build argument both bakes the weights and
becomes the runtime default.

## Wire protocol

```
POST /v1/detect
Authorization: Bearer <key>            # optional if GHEIM_API_KEYS is unset

{ "model": "joelbarmettler/gheim-ch-560m", "text": "Hi, my name is Joel" }
```

```
200 OK
{
  "model": "joelbarmettler/gheim-ch-560m",
  "spans": [
    { "label": "private_person", "start": 15, "end": 19, "score": 0.999 }
  ],
  "elapsed_ms": 74.2
}
```

Inputs longer than the model's 512-token limit are split into overlapping windows
(510 tokens, 32 overlap) and the spans merged, so PII anywhere in a long document is
found. `GHEIM_WINDOW_CHARS=600` switches to sentence-aligned windows of at most that many
characters (150 overlap) before the token limit applies; see `LocalDetector.window_chars`
in the Python SDK for when that helps. Spans that start or end inside a word are widened to the whole word, and
touching fragments of one label are merged. The server returns what the model finds:
for the regex layer (IBAN, AHV, phone, ...), your own patterns and repeated-name
handling, wrap the client: `CompositeDetector(model=RemoteDetector(base_url=...))`.

**Offsets are Unicode code points**, counted on the `text` exactly as sent (no
normalisation): `start` is inclusive, `end` exclusive, as Python string indices. A client
whose strings use another unit must convert: JavaScript indexes UTF-16 code units, so each
character outside the Basic Multilingual Plane (emoji, `𝐀`) before a span shifts it by one;
the `gheim` JS SDK's `RemoteDetector` converts. Combining marks count as their own code
point (`e` + U+0301 is two), in every language.

That's the entire surface. The server only ever sees input text and returns
character-offset spans — no LLM-bound traffic, no response data. This is the
foundation of the Swiss-data-residency story: customers can point
`gheim.RemoteDetector` at a CH-hosted instance of this server without
introducing a full LLM proxy.

## Health

```
GET /health   → { "status": "ok", "version": "0.1.0" }
```

## Point the client at it

Python:

```python
from gheim import RemoteDetector
det = RemoteDetector(base_url="http://your-host:8080", api_key="key_a")
```

JavaScript:

```ts
import { RemoteDetector } from "gheim";
const det = new RemoteDetector({ baseUrl: "http://your-host:8080", apiKey: "key_a" });
```

## Environment variables

| var | default | purpose |
|---|---|---|
| `HOST` | `0.0.0.0` | bind address |
| `PORT` | `8080` | bind port |
| `GHEIM_API_KEYS` | *(unset)* | comma-separated allowlist; unset = open mode |
| `GHEIM_DEFAULT_MODEL` | `joelbarmettler/gheim-ch-560m` | model id used when the request body omits it |
| `GHEIM_ALLOWED_MODELS` | *= `GHEIM_DEFAULT_MODEL`* | comma-separated model allowlist |
| `GHEIM_WINDOW_CHARS` | `0` | opt-in sentence-aligned windows of at most this many characters; `0` = 510-token windows only |
| `GHEIM_SKIP_WARMUP` | *(unset)* | if `1`, skip model preload on startup (useful in tests) |

## Run from source

```bash
uv run gheim-server
# or:
uv run uvicorn gheim_server.main:app --host 0.0.0.0 --port 8080
```
