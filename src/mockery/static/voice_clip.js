/* Voice clip helpers: cut long takes at pauses for ASR and long prompts between sentences for TTS. */
export const ASR_SAMPLE_RATE = 16000, ASR_PIECE_SECONDS = 110, ASR_PAUSE_SEARCH_SECONDS = 8;
const FRAME_SAMPLES = ASR_SAMPLE_RATE / 10;
const oddTicks = (s) => (s.split("`").length - 1) % 2 === 1;

export function splitClipForAsr(samples, opts = {}) {
  const max = opts.maxSamples ?? ASR_PIECE_SECONDS * ASR_SAMPLE_RATE;
  const search = opts.searchSamples ?? ASR_PAUSE_SEARCH_SECONDS * ASR_SAMPLE_RATE;
  const frame = opts.frameSamples ?? FRAME_SAMPLES;
  const pieces = [];
  let start = 0;
  while (samples.length - start > max) {
    const limit = start + max;
    let cut = limit, quietest = Infinity;
    for (let f = Math.max(start + frame, limit - search); f + frame <= limit; f += frame) {
      let energy = 0;
      for (let i = f; i < f + frame; i++) energy += Math.abs(samples[i]);
      if (energy < quietest) [quietest, cut] = [energy, f + (frame >> 1)];
    }
    pieces.push(samples.subarray(start, cut));
    start = cut;
  }
  if (samples.length - start >= frame || !pieces.length) pieces.push(samples.subarray(start));
  return pieces;
}

function wordBreakOutsideCode(text, maxChars) {
  const last = text.lastIndexOf(" ", maxChars);
  for (let at = last; at > 0; at = text.lastIndexOf(" ", at - 1)) if (!oddTicks(text.slice(0, at))) return at;
  return last > 0 ? last : maxChars;
}

export function splitForSpeech(text, maxChars) {
  const pieces = [], units = [];
  const raw = String(text || "").replace(/```[\s\S]*?```/g, " ").split(/(?<=[.!?])\s+|\n+/);
  for (const s of raw.map((x) => x.trim()).filter(Boolean)) {
    if (units.length && oddTicks(units.at(-1))) units[units.length - 1] += ` ${s}`;
    else units.push(s);
  }
  for (let rest of units) {
    const prev = pieces.at(-1);
    if (prev && prev.length + 1 + rest.length <= maxChars) pieces[pieces.length - 1] = `${prev} ${rest}`;
    else {
      for (let cut; rest.length > maxChars; rest = rest.slice(cut).trim())
        pieces.push(rest.slice(0, (cut = wordBreakOutsideCode(rest, maxChars))).trim());
      if (rest) pieces.push(rest);
    }
  }
  return pieces;
}
