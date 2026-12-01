/**
 * Cross-language vectors shared with gheim-py (`testdata/sdk-vectors.json`).
 *
 * gheim-py runs the same file in `tests/test_sdk_vectors.py`; both SDKs must
 * produce exactly the outputs stored there. Span offsets in the file are
 * Unicode code points (the gheim-server wire unit); this SDK converts them to
 * UTF-16 code units with `codePointOffsets`, as `RemoteDetector` does.
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Session } from "../src/core/session.ts";
import { StreamDeanonymizer } from "../src/core/stream.ts";
import { type Span, codePointOffsets } from "../src/detectors/base.ts";
import { CompositeDetector } from "../src/detectors/composite.ts";
import { RemoteDetector } from "../src/detectors/remote.ts";
import { planWindows } from "../src/detectors/windows.ts";

interface WireSpan {
  label: string;
  start: number;
  end: number;
}
interface ApplyCase {
  name: string;
  text: string;
  spans: WireSpan[];
  redacted: string;
  mapping: Record<string, string>;
  merged: Array<{ label: string; text: string }>;
}
interface WindowCase {
  name: string;
  text: string;
  max_chars: number;
  overlap_chars: number;
  windows: Array<[number, number]>;
}
interface StructuredCase {
  name: string;
  text: string;
  expect: Array<{ label: string; text: string }>;
}

const VECTORS = JSON.parse(
  readFileSync(join(import.meta.dir, "..", "..", "..", "testdata", "sdk-vectors.json"), "utf8"),
) as { apply?: ApplyCase[]; windows?: WindowCase[]; structured?: StructuredCase[] };

function toUnits(c: ApplyCase): Span[] {
  const at = codePointOffsets(c.text);
  return c.spans.map((s) => {
    const start = at(s.start);
    const end = at(s.end);
    return { label: s.label, start, end, text: c.text.slice(start, end) };
  });
}

describe("apply vectors", () => {
  for (const c of VECTORS.apply ?? []) {
    test(c.name, () => {
      const session = new Session();
      const result = session.applySpansDetailed(c.text, toUnits(c));
      expect(result.redacted).toBe(c.redacted);
      expect(session.mapping).toEqual(c.mapping);
      expect(result.merged.map((m) => ({ label: m.label, text: c.text.slice(m.start, m.end) }))).toEqual(
        c.merged,
      );
    });

    test(`${c.name}: round trip, whole and streamed`, async () => {
      const session = new Session();
      const redacted = session.applySpans(c.text, toUnits(c));
      const restored = session.restore(redacted);
      expect(restored.toLowerCase()).toBe(c.text.toLowerCase());
      const buf = new StreamDeanonymizer(session.mapping);
      let streamed = "";
      for await (const piece of buf.transform([...redacted])) streamed += piece;
      expect(streamed).toBe(restored);
    });

    test(`${c.name}: through RemoteDetector (code-point offsets on the wire)`, async () => {
      const fakeFetch = (async () =>
        new Response(JSON.stringify({ model: "m", elapsed_ms: 1, spans: c.spans.map((s) => ({ ...s, score: 0.99 })) }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })) as unknown as typeof fetch;
      const det = new RemoteDetector({ baseUrl: "http://test", fetch: fakeFetch });
      const session = new Session();
      expect(session.applySpans(c.text, await det.detect(c.text))).toBe(c.redacted);
    });
  }
});

describe("window vectors", () => {
  for (const c of VECTORS.windows ?? []) {
    test(c.name, () => {
      expect(planWindows(c.text, c.max_chars, c.overlap_chars)).toEqual(c.windows);
    });
  }
});

describe("structured identifier vectors", () => {
  const noModel = { detect: async () => [] as Span[] };
  for (const c of VECTORS.structured ?? []) {
    test(c.name, async () => {
      const spans = await new CompositeDetector({ model: noModel }).detect(c.text);
      expect(spans.map((s) => ({ label: s.label, text: s.text }))).toEqual(c.expect);
    });
  }
});
