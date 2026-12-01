/** Detector protocol — anything that maps text to PII spans. */

/**
 * Strip leading/trailing whitespace from a span range. The upstream
 * privacy-filter model tends to include leading whitespace in spans as a BPE
 * tokenization artifact; trimming fixes cosmetically-broken restored text.
 * Returns null if the trimmed range is empty.
 */
export function trimSpan(
  text: string,
  start: number,
  end: number,
): { start: number; end: number } | null {
  while (start < end && /\s/.test(text[start] ?? "")) start += 1;
  while (end > start && /\s/.test(text[end - 1] ?? "")) end -= 1;
  if (start >= end) return null;
  return { start, end };
}

/**
 * Build a converter from Unicode code-point offsets to UTF-16 code-unit
 * offsets for `text`.
 *
 * The gheim-server wire protocol counts characters in code points (Python
 * string indices). JavaScript strings index UTF-16 code units, so every
 * character outside the Basic Multilingual Plane (emoji, mathematical
 * letters, some CJK) before a span shifts it by one unit per character.
 * Combining marks and other BMP characters are one unit in both. Offsets past
 * the end clamp to `text.length`.
 */
export function codePointOffsets(text: string): (cp: number) => number {
  if (!/[\uD800-\uDFFF]/.test(text)) {
    return (cp) => Math.max(0, Math.min(cp, text.length));
  }
  const map: number[] = [];
  let unit = 0;
  for (const ch of text) {
    map.push(unit);
    unit += ch.length;
  }
  map.push(unit);
  return (cp) => map[Math.max(0, Math.min(cp, map.length - 1))] ?? text.length;
}

/**
 * Find `surface` (a decoded token group) in `text` at or after `from` and
 * return its UTF-16 range, or null.
 *
 * transformers.js returns no character offsets for token classification, so
 * the local detectors locate the decoded surface in the input. The decoded
 * surface is NFKC-normalised by the XLM-R tokenizer and has whitespace runs
 * collapsed, so a plain `indexOf` fails on decomposed accents (`e` + U+0301),
 * ligatures, full-width forms, no-break spaces or double spaces, and the span
 * was silently dropped, leaving the PII unmasked. This falls back to a search
 * over an NFKC copy of the text that maps every match back to whole
 * characters (base character plus its combining marks) of the original.
 */
export function locateSurface(
  text: string,
  surface: string,
  from = 0,
): { start: number; end: number } | null {
  if (!surface) return null;
  const direct = text.indexOf(surface, from);
  if (direct !== -1) return { start: direct, end: direct + surface.length };

  // Normalised copy, built per cluster so each normalised unit maps back to
  // the original cluster it came from.
  let norm = "";
  const startOf: number[] = [];
  const endOf: number[] = [];
  const cluster = /\P{M}\p{M}*|\p{M}+/gsu;
  let m: RegExpExecArray | null;
  while ((m = cluster.exec(text)) !== null) {
    const piece = m[0].normalize("NFKC");
    for (let i = 0; i < piece.length; i++) {
      startOf.push(m.index);
      endOf.push(m.index + m[0].length);
    }
    norm += piece;
  }
  const pattern = surface
    .normalize("NFKC")
    .trim()
    .split(/\s+/)
    .map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("\\s+");
  if (!pattern) return null;
  const re = new RegExp(pattern, "gu");
  // First normalised unit whose cluster starts at or after `from`.
  let i0 = 0;
  while (i0 < startOf.length && startOf[i0]! < from) i0++;
  re.lastIndex = i0;
  const hit = re.exec(norm);
  if (!hit || hit[0].length === 0) return null;
  const start = startOf[hit.index];
  const end = endOf[hit.index + hit[0].length - 1];
  if (start === undefined || end === undefined) return null;
  return { start, end };
}

export interface Span {
  /** e.g. "private_person", "private_email" */
  label: string;
  /** Inclusive character offset in the original string. */
  start: number;
  /** Exclusive. */
  end: number;
  /** Original surface form (text.slice(start, end)). */
  text: string;
  score?: number;
}

export interface Detector {
  detect(text: string, opts?: { model?: string }): Promise<Span[]>;
}

const WORD_CHAR = /[\p{L}\p{N}_]/u;
const isWordChar = (ch: string | undefined): boolean => ch !== undefined && WORD_CHAR.test(ch);

/**
 * Widen spans that start or end inside a word to the whole word, then merge
 * same-label spans that overlap or touch.
 *
 * A token classifier sometimes tags only part of a word (`gano` of `Lugano`,
 * `Zbind` + `en` of `Zbinden`), and a window boundary can cut a word in half.
 * Masking a fragment leaves the rest of the word readable and splits one entity
 * into two placeholders. A span is widened only when the characters on both
 * sides of its edge are word characters, so edges at spaces or punctuation
 * (`Gay` in `Gay-Crosier`) are left alone. The merged span's score is the
 * length-weighted mean of its parts.
 */
export function snapToWords(text: string, spans: Span[]): Span[] {
  const snapped: Span[] = spans.map((sp) => {
    let { start, end } = sp;
    while (start > 0 && isWordChar(text[start - 1]) && isWordChar(text[start])) start -= 1;
    while (end < text.length && isWordChar(text[end - 1]) && isWordChar(text[end])) end += 1;
    return start === sp.start && end === sp.end ? sp : { ...sp, start, end, text: text.slice(start, end) };
  });

  snapped.sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: Span[] = [];
  const lastByLabel = new Map<string, number>();
  for (const sp of snapped) {
    const i = lastByLabel.get(sp.label);
    const prev = i === undefined ? undefined : merged[i];
    if (i !== undefined && prev !== undefined && sp.start <= prev.end) {
      const end = Math.max(prev.end, sp.end);
      const wPrev = prev.end - prev.start;
      const wSp = sp.end - sp.start;
      const score = ((prev.score ?? 1) * wPrev + (sp.score ?? 1) * wSp) / (wPrev + wSp);
      merged[i] = { ...prev, end, text: text.slice(prev.start, end), score };
    } else {
      lastByLabel.set(sp.label, merged.length);
      merged.push(sp);
    }
  }
  return merged.sort((a, b) => a.start - b.start || a.end - b.end);
}
