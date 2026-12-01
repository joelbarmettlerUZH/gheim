/**
 * Repeated entities (evaluation finding 1): every occurrence of a masked
 * surface gets the same placeholder. Uses spans recorded from gheim-server; no
 * model is loaded. Mirrors gheim-py's `tests/test_repeats.py`.
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Session } from "../src/core/session.ts";
import { type Span, codePointOffsets } from "../src/detectors/base.ts";

const TESTDATA = join(import.meta.dir, "..", "..", "..", "testdata");
const load = (name: string) => JSON.parse(readFileSync(join(TESTDATA, name), "utf8"));

interface RecordedSpan {
  label: string;
  start: number;
  end: number;
  score: number;
}

describe("finding 1: repeated entities", () => {
  test("recorded repeats are all masked with one placeholder each", () => {
    const rec = load("recorded-repeats.json") as { text: string; spans: RecordedSpan[] };
    const at = codePointOffsets(rec.text);
    const spans: Span[] = rec.spans.map((s) => ({
      label: s.label,
      start: at(s.start),
      end: at(s.end),
      text: rec.text.slice(at(s.start), at(s.end)),
    }));
    expect(spans.length).toBe(5);
    const session = new Session();
    const redacted = session.applySpans(rec.text, spans);
    expect(redacted).not.toMatch(/simone|gerber|079 456/i);
    expect(redacted.split("<PERSON_1>").length - 1).toBe(11);
    expect(redacted.split("<PHONE_1>").length - 1).toBe(8);
    expect(new Set(redacted.match(/<[A-Z]+_\d+>/g))).toEqual(new Set(["<PERSON_1>", "<PHONE_1>"]));
    expect(session.restore(redacted).toLowerCase()).toBe(rec.text.toLowerCase());
  });

  test("a surface from an earlier text of the session is masked", () => {
    const session = new Session();
    session.applySpans("Ich bin Simone Gerber.", [
      { label: "private_person", start: 8, end: 21, text: "Simone Gerber" },
    ]);
    expect(session.applySpans("Gruss, simone gerber", [])).toBe("Gruss, <PERSON_1>");
  });

  test("propagation skips pre-existing sentinels and keeps their index", () => {
    const session = new Session();
    const out = session.applySpans("<PERSON_1> und Lea Brändli, LEA BRÄNDLI", [
      { label: "private_person", start: 15, end: 26, text: "Lea Brändli" },
    ]);
    expect(out).toBe("<PERSON_1> und <PERSON_2>, <PERSON_2>");
  });
});
