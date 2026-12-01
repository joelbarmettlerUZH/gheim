/**
 * Long inputs (evaluation finding 4): the opt-in sentence-aligned window plan
 * and the merge of per-window spans, using spans recorded from gheim-server for
 * each window. No model is loaded. Mirrors gheim-py's `tests/test_long_inputs.py`.
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Session } from "../src/core/session.ts";
import { LocalDetector } from "../src/detectors/local.ts";
import { planWindows } from "../src/detectors/windows.ts";

const TESTDATA = join(import.meta.dir, "..", "..", "..", "testdata");
const load = (name: string) => JSON.parse(readFileSync(join(TESTDATA, name), "utf8"));

interface RecordedSpan {
  label: string;
  start: number;
  end: number;
  score: number;
}

describe("finding 4: long texts", () => {
  test("recorded long-text windows are planned and merged", async () => {
    const rec = load("recorded-long-windows.json") as {
      text: string;
      windows: Array<{ start: number; end: number; spans: RecordedSpan[] }>;
    };
    const text = rec.text;
    expect(planWindows(text, 600, 150)).toEqual(rec.windows.map((w) => [w.start, w.end]));
    const byText = new Map(rec.windows.map((w) => [text.slice(w.start, w.end), w.spans]));
    const calls: string[] = [];
    const pipe = async (texts: string | string[]) => {
      const list = Array.isArray(texts) ? texts : [texts];
      calls.push(...list);
      return list.map((t) =>
        (byText.get(t) ?? []).map((s) => ({ start: s.start, end: s.end, entity_group: s.label, score: s.score })),
      );
    };
    const det = new LocalDetector({ pipelineInstance: pipe, windowChars: 600 });
    const spans = await det.detect(text);
    expect(calls.length).toBe(rec.windows.length);
    const tagged = new Set<number>();
    for (const w of rec.windows) {
      for (const s of w.spans) {
        for (let i = s.start; i < s.end; i++) if (!/\s/.test(text[w.start + i]!)) tagged.add(w.start + i);
      }
    }
    const covered = new Set<number>();
    for (const s of spans) for (let i = s.start; i < s.end; i++) covered.add(i);
    for (const i of tagged) expect(covered.has(i)).toBe(true);
    const session = new Session();
    session.applySpans(text, spans);
    expect(new Set(Object.values(session.mapping)).size).toBe(Object.keys(session.mapping).length);
  });

  test("windowChars is opt-in; the default plan is unchanged", async () => {
    const calls: string[] = [];
    const pipe = async (texts: string | string[]) => {
      const list = Array.isArray(texts) ? texts : [texts];
      calls.push(...list);
      return list.map(() => []);
    };
    const det = new LocalDetector({ pipelineInstance: pipe });
    expect(det.windowChars).toBe(0);
    await det.detect("Satz eins. ".repeat(300)); // 3,300 characters, no tokenizer offsets
    expect(calls.length).toBe(3); // the previous 1,500-character windows
  });
});
