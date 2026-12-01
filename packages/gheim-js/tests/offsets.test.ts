/**
 * Character offsets (evaluation finding 2): gheim-server counts code points,
 * JavaScript strings UTF-16 code units, and transformers.js gives decoded
 * (NFKC) surfaces instead of offsets. Mirrors gheim-py's `tests/test_offsets.py`.
 */
import { describe, expect, test } from "bun:test";
import { Session } from "../src/core/session.ts";
import { type Span, locateSurface } from "../src/detectors/base.ts";
import { CompositeDetector } from "../src/detectors/composite.ts";
import { LocalDetector } from "../src/detectors/local.ts";
import { RemoteDetector } from "../src/detectors/remote.ts";

describe("finding 2: character offsets", () => {
  test("RemoteDetector converts code points to UTF-16 (emoji before a name)", async () => {
    const text = "Hallo 😀 ich bin Anna Muster.";
    // What gheim-server 0.1.2 returned for this text: code points 16..27.
    const fakeFetch = (async () =>
      new Response(JSON.stringify({ spans: [{ label: "private_person", start: 16, end: 27, score: 1 }] }), {
        status: 200,
      })) as unknown as typeof fetch;
    const [span] = await new RemoteDetector({ baseUrl: "http://t", fetch: fakeFetch }).detect(text);
    expect(span?.text).toBe("Anna Muster");
    expect(new Session().applySpans(text, [span!])).toBe("Hallo 😀 ich bin <PERSON_1>.");
  });

  test("CompositeDetector blanks regex spans at UTF-16 offsets after emoji", async () => {
    const seen: string[] = [];
    const model = {
      detect: async (t: string) => {
        seen.push(t);
        return [] as Span[];
      },
    };
    const text = "😀😀 Mail lea@example.ch bitte";
    const spans = await new CompositeDetector({ model }).detect(text);
    expect(spans.map((s) => [s.label, s.text])).toEqual([["private_email", "lea@example.ch"]]);
    expect(seen).toEqual([`😀😀 Mail ${" ".repeat("lea@example.ch".length)} bitte`]);
  });

  test("locateSurface finds an NFKC-decoded surface in decomposed text", () => {
    const text = "Bonjour, je suis Zélie Dupont.";
    expect(text.indexOf("Zélie Dupont")).toBe(-1);
    const hit = locateSurface(text, "Zélie Dupont");
    expect(hit && text.slice(hit.start, hit.end)).toBe("Zélie Dupont");
    // No-break space and double space in the input, single space decoded.
    const t2 = "Tel. 079  123 45 67";
    const h2 = locateSurface(t2, "079 123 45 67");
    expect(h2 && t2.slice(h2.start, h2.end)).toBe("079  123 45 67");
  });

  test("LocalDetector keeps a span whose decoded word differs in normal form", async () => {
    // transformers.js 4.x returns no offsets, only the decoded word (NFKC).
    const pipe = async (texts: string | string[]) => {
      const list = Array.isArray(texts) ? texts : [texts];
      return list.map(() => [{ entity_group: "private_person", word: " Zélie Dupont", score: 0.99 }]);
    };
    const text = "Bonjour, je suis Zélie Dupont.";
    const spans = await new LocalDetector({ pipelineInstance: pipe }).detect(text);
    expect(spans.map((s) => s.text)).toEqual(["Zélie Dupont"]);
  });
});
