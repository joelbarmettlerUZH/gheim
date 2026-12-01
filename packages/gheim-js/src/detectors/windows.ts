/**
 * Sentence-aligned window plan for long inputs. Mirrors gheim-py's
 * `gheim/detectors/_windows.py`; `testdata/sdk-vectors.json` pins both to the
 * same windows.
 *
 * Opt-in (`windowChars` on `LocalDetector` / `CalibratedDetector`). An
 * external evaluation on entity-dense 6,000-character texts missed 18-24 % of
 * the entities with 510-token windows and 11-14 % with sentence-aligned pieces
 * of at most 600 characters; an earlier in-repo measurement and a re-run on
 * synthetic letters did not show that gain, so the default plan is unchanged.
 * `planWindows`
 * cuts a text into windows of at most `maxChars` characters, ending each at a
 * sentence end (failing that, at whitespace), and starts the next window at
 * most `overlapChars` characters before the previous one ended, again at a
 * sentence or word start. An entity cut by a window edge is seen whole in the
 * neighbouring window, and `snapToWords` unions the per-window spans.
 *
 * Offsets are UTF-16 code units (gheim-py uses code points), so the two SDKs
 * agree on any text without characters outside the Basic Multilingual Plane.
 * A hard cut never splits a surrogate pair.
 */

export const DEFAULT_WINDOW_CHARS = 600;
export const DEFAULT_WINDOW_OVERLAP_CHARS = 150;

const SENTENCE_START = /(?<=[.!?…])\s+|\n\s*/g;
const WORD_START = /\s+/g;

function starts(pattern: RegExp, text: string): number[] {
  const out: number[] = [];
  pattern.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = pattern.exec(text)) !== null) {
    const end = m.index + m[0].length;
    if (end > 0 && end < text.length) out.push(end);
    if (m[0].length === 0) pattern.lastIndex += 1;
  }
  return out;
}

/** Largest boundary b with lo < b <= hi, or null. */
function lastIn(bounds: number[], lo: number, hi: number): number | null {
  for (let i = bounds.length - 1; i >= 0; i--) {
    const b = bounds[i]!;
    if (b <= hi) return b > lo ? b : null;
  }
  return null;
}

/** Smallest boundary b with lo <= b <= hi, or null. */
function firstIn(bounds: number[], lo: number, hi: number): number | null {
  for (const b of bounds) {
    if (b >= lo) return b <= hi ? b : null;
  }
  return null;
}

/** Move a hard cut off the low half of a surrogate pair. */
function unitSafe(text: string, i: number): number {
  const c = text.charCodeAt(i);
  return c >= 0xdc00 && c <= 0xdfff && i > 0 ? i - 1 : i;
}

/**
 * Return `[start, end]` ranges covering `text`. A text of at most `maxChars`
 * characters (or `maxChars <= 0`, which disables character windows) is one
 * window. Every window is at most `maxChars` long; consecutive windows overlap
 * by at most `overlapChars` (and by at least one character when no sentence or
 * word start falls inside the overlap).
 */
export function planWindows(
  text: string,
  maxChars: number = DEFAULT_WINDOW_CHARS,
  overlapChars: number = DEFAULT_WINDOW_OVERLAP_CHARS,
): Array<[number, number]> {
  const n = text.length;
  if (maxChars <= 0 || n <= maxChars) return [[0, n]];
  if (overlapChars < 0 || 2 * overlapChars > maxChars) {
    throw new Error(
      `window overlap (${overlapChars}) must be between 0 and half the window size (${maxChars})`,
    );
  }
  const sentences = starts(SENTENCE_START, text);
  const words = starts(WORD_START, text);
  const windows: Array<[number, number]> = [];
  let start = 0;
  for (;;) {
    if (n - start <= maxChars) {
      windows.push([start, n]);
      return windows;
    }
    const limit = start + maxChars;
    const floor = start + Math.floor(maxChars / 2);
    let end = lastIn(sentences, floor, limit) ?? lastIn(words, floor, limit) ?? limit;
    if (end === limit) end = Math.max(start + 1, unitSafe(text, end));
    windows.push([start, end]);
    const lo = Math.max(end - overlapChars, start + 1);
    const hi = end - 1;
    let next = firstIn(sentences, lo, hi) ?? firstIn(words, lo, hi) ?? lo;
    if (next === lo) next = Math.max(start + 1, unitSafe(text, next));
    start = next;
  }
}
