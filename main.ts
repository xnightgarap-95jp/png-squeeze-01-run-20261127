// png-squeeze-01-run-20261127 — a lossless PNG squeezer for drawn screenshots.
// Written fresh for @zeee-fc-airdrop. Node 22, standard library only.
//
// The pipeline, per instance:
//   1. Decode the stored RGBA PNG to raw pixels.
//   2. Pick the best exact representation: a palette when the image holds at
//      most 256 colours, grey / grey+alpha when every pixel is grey, RGB /
//      RGBA otherwise, with a tRNS key when one exact transparent value
//      covers every non-opaque pixel.
//   3. Choose every row's filter by brute force: each of the five filters is
//      weighed by a short zlib run over the 32 KiB written before the row,
//      and the minimum-sum and fewest-pairs heuristics plus the five fixed
//      filters are scored the same way. The filterings are then ranked by
//      what they really cost, a full zlib run at level 6: ranking by summed
//      per-row costs mis-ranks them, since a row compressed on its own pays
//      a fresh Huffman table.
//   4. Compress the winner with a from-scratch DEFLATE encoder: an
//      optimal-parsing pass (a shortest path over literal and match choices,
//      weighed by the fixed Huffman costs, falling back to lazy matching),
//      then per-block dynamic Huffman with length-limited codes, fixed-Huffman
//      and stored fallbacks per block, keeping whichever of that and zlib
//      level 9 writes fewer bytes. The custom stream is verified by
//      inflating it again before it is used.
//   5. The finished PNG is decoded again and compared pixel for pixel; any
//      mismatch falls back to a plain Paeth RGBA level-9 write.
//
// Everything is deterministic: the work is budgeted by data size, never by
// the clock, so two runs write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/* ------------------------------------------------------------------ */
/* DEFLATE tables                                                      */
/* ------------------------------------------------------------------ */

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/** The order a dynamic header lists the code-length code's lengths in. */
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** Fixed Huffman literal/length code lengths (RFC 1951). */
const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8;
for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9;
for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7;
for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8;

/** Length code (257..285) and its fixed-Huffman bit cost for a match length. */
const LEN_CODE = new Int16Array(259);
const LEN_FBITS = new Uint8Array(259);
for (let len = 3; len <= 258; len++) {
  let i;
  if (len === 258) i = 28;
  else {
    i = 0;
    while (len > LEN_BASE[i] + (1 << LEN_EXTRA[i]) - 1) i++;
  }
  LEN_CODE[len] = 257 + i;
  LEN_FBITS[len] = (257 + i <= 279 ? 7 : 8) + LEN_EXTRA[i];
}
/** Distance code (0..29) and its fixed-Huffman bit cost for a distance. */
const DIST_CODE = new Int16Array(32769);
const DIST_FBITS = new Uint8Array(32769);
for (let d = 1; d <= 32768; d++) {
  let i = 0;
  while (d > DIST_BASE[i] + (1 << DIST_EXTRA[i]) - 1) i++;
  DIST_CODE[d] = i;
  DIST_FBITS[d] = 5 + DIST_EXTRA[i];
}
const litCost = (c) => (c < 144 ? 8 : 9);
const matchCost = (len, dist) => LEN_FBITS[len] + DIST_FBITS[dist];

/** Bit costs of the fixed Huffman code, the optimal parser's first model. */
const FIXED_LIT_C = new Float64Array(256);
for (let c = 0; c < 256; c++) FIXED_LIT_C[c] = c < 144 ? 8 : 9;
const FIXED_LEN_C = new Float64Array(259);
for (let l = 3; l <= 258; l++) FIXED_LEN_C[l] = LEN_FBITS[l];
const FIXED_DIST_C = new Float64Array(32769);
for (let d = 1; d <= 32768; d++) FIXED_DIST_C[d] = DIST_FBITS[d];

/* ------------------------------------------------------------------ */
/* Checksums                                                           */
/* ------------------------------------------------------------------ */

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/* ------------------------------------------------------------------ */
/* PNG reading and writing                                             */
/* ------------------------------------------------------------------ */

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Decode a PNG to RGBA, or report why it is not one this contest reads. */
function decodePng(bytes) {
  const fail = (why) => ({ ok: false, why });
  if (!(bytes instanceof Uint8Array)) return fail('it is not bytes');
  if (bytes.length < SIGNATURE.length || SIGNATURE.some((b, i) => bytes[i] !== b)) return fail('it does not start with the PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let idatDone = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) return fail('it holds bytes after IEND');
    if (at + 12 > bytes.length) return fail('a chunk is cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('a chunk claims bytes the file does not hold');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('a chunk has no chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(`the ${type} chunk fails its CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'].includes(type)) return fail(`it holds a ${type} chunk`);
    if (header === null && type !== 'IHDR') return fail('its first chunk is not IHDR');
    if (type !== 'IDAT' && idat.length > 0) idatDone = true;
    if (type === 'IHDR') {
      if (header !== null) return fail('it holds IHDR twice');
      if (len !== 13) return fail('its IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], compression: data[10], filter: data[11], interlace: data[12] };
      if (header.width === 0 || header.height === 0) return fail('its width or height is 0');
      if (header.depth !== 8) return fail('its bit depth is not 8');
      if (!Object.hasOwn(CHANNELS, header.colourType)) return fail('its colour type is not 0, 2, 3, 4 or 6');
      if (header.compression !== 0 || header.filter !== 0) return fail('its compression or filter method is not 0');
      if (header.interlace !== 0) return fail('it is interlaced');
    } else if (type === 'PLTE') {
      if (palette !== null) return fail('it holds PLTE twice');
      if (header.colourType !== 3) return fail('it holds PLTE without colour type 3');
      if (idat.length > 0) return fail('its PLTE follows IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('its PLTE is not 1 to 256 entries');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return fail('it holds tRNS twice');
      if (idat.length > 0) return fail('its tRNS follows IDAT');
      const ct = header.colourType;
      if (ct === 3) {
        if (palette === null) return fail('its tRNS comes before PLTE');
        if (len > palette.length / 3) return fail('its tRNS holds more entries than its palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) return fail('its tRNS is the wrong length');
        for (let i = 0; i < len; i += 2) if (data[i] !== 0) return fail('its tRNS names a sample over 255');
      } else return fail('it holds tRNS with colour type 4 or 6');
      trns = data;
    } else if (type === 'IDAT') {
      if (idatDone) return fail('its IDAT chunks are not in a row');
      if (header.colourType === 3 && palette === null) return fail('its IDAT comes before PLTE');
      idat.push(data);
    } else {
      if (len !== 0) return fail('its IEND is not empty');
      ended = true;
    }
  }
  if (!ended) return fail('it has no IEND');
  if (idat.length === 0) return fail('it has no IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  if (!Number.isSafeInteger(expected) || expected > 1 << 30) return fail('its image is too large to read');
  let raw;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (err) {
    return fail(`its IDAT data is not one whole zlib stream (${String(err && err.message).split('\n')[0]})`);
  }
  if (raw.length !== expected) return fail(`its IDAT data inflates to ${raw.length} bytes, not ${expected}`);

  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }

  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail(`pixel ${i} names palette entry ${e} of ${entries}`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, rgba };
}

/* ------------------------------------------------------------------ */
/* PNG filters                                                         */
/* ------------------------------------------------------------------ */

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

/* ------------------------------------------------------------------ */
/* Image analysis and forms                                            */
/* ------------------------------------------------------------------ */

/** Whether every pixel is opaque, whether every pixel is grey, and the colours when at most 256. */
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const key = rgba[d] * 0x1000000 + rgba[d + 1] * 0x10000 + rgba[d + 2] * 0x100 + rgba[d + 3];
      const k = counts.get(key);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, 1);
      } else counts.set(key, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((key) => ({
    key,
    r: (key / 0x1000000) | 0,
    g: ((key / 0x10000) | 0) & 0xff,
    b: ((key / 0x100) | 0) & 0xff,
    a: key & 0xff,
    count: counts.get(key),
  }));
  return { opaque, grey, colours };
}

/** The one fully transparent value a tRNS key can stand for, or null. */
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.key - y.key;
    return y.count - x.count || x.key - y.key;
  });
  const index = new Map(entries.map((c, i) => [c.key, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    indices[i] = index.get(rgba[d] * 0x1000000 + rgba[d + 1] * 0x10000 + rgba[d + 2] * 0x100 + rgba[d + 3]);
  }
  return { plte, trns, indices };
}

/** The exact forms an image can be written in, each with its samples. */
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

/* ------------------------------------------------------------------ */
/* Filter search                                                       */
/* ------------------------------------------------------------------ */

/**
 * Every filtering worth trying for a form's samples, each with an estimated
 * cost: the sum over rows of the bytes a short zlib run (level 4, the 32 KiB
 * written before the row as its dictionary) spends on that row's filter.
 * Sorted cheapest first.
 */
function buildCandidates(samples, width, height, bpp) {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const size = height * rowLen;
  const raws = {
    brute: new Uint8Array(size),
    minsum: new Uint8Array(size),
    pairs: new Uint8Array(size),
    fixed: [0, 1, 2, 3, 4].map(() => new Uint8Array(size)),
  };
  const est = { brute: 0, minsum: 0, pairs: 0, fixed: [0, 0, 0, 0, 0] };
  const trial = [0, 1, 2, 3, 4].map(() => new Uint8Array(stride));
  const trialRow = new Uint8Array(rowLen);
  const seen = new Uint32Array(65536);
  let stamp = 0;
  const costs = [0, 0, 0, 0, 0];
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * rowLen;
    for (let t = 0; t < 5; t++) filterRow(t, cur, prev, bpp, trial[t]);
    const before = raws.brute.subarray(Math.max(0, at - 32768), at);
    for (let t = 0; t < 5; t++) {
      trialRow[0] = t;
      trialRow.set(trial[t], 1);
      const opts = before.length === 0
        ? { level: 4, memLevel: 9 }
        : { level: 4, memLevel: 9, dictionary: before };
      costs[t] = deflateSync(trialRow, opts).length;
    }
    let bruteT = 0;
    for (let t = 1; t < 5; t++) if (costs[t] < costs[bruteT]) bruteT = t;
    let minT = 0;
    let minS = Infinity;
    for (let t = 0; t < 5; t++) {
      const s = signedSum(trial[t]);
      if (s < minS) {
        minS = s;
        minT = t;
      }
    }
    let pairT = 0;
    let pairS = Infinity;
    for (let t = 0; t < 5; t++) {
      const s = pairsOf(trial[t], seen, ++stamp);
      if (s < pairS) {
        pairS = s;
        pairT = t;
      }
    }
    raws.brute[at] = bruteT;
    raws.brute.set(trial[bruteT], at + 1);
    raws.minsum[at] = minT;
    raws.minsum.set(trial[minT], at + 1);
    raws.pairs[at] = pairT;
    raws.pairs.set(trial[pairT], at + 1);
    for (let t = 0; t < 5; t++) {
      raws.fixed[t][at] = t;
      raws.fixed[t].set(trial[t], at + 1);
    }
    est.brute += costs[bruteT];
    est.minsum += costs[minT];
    est.pairs += costs[pairT];
    for (let t = 0; t < 5; t++) est.fixed[t] += costs[t];
  }
  const list = [
    { name: 'brute', raw: raws.brute, est: est.brute },
    { name: 'minsum', raw: raws.minsum, est: est.minsum },
    { name: 'pairs', raw: raws.pairs, est: est.pairs },
  ];
  for (let t = 0; t < 5; t++) list.push({ name: 'fixed' + t, raw: raws.fixed[t], est: est.fixed[t] });
  list.sort((a, b) => a.est - b.est);
  return list;
}

/* ------------------------------------------------------------------ */
/* Length-limited Huffman codes                                        */
/* ------------------------------------------------------------------ */

/**
 * Optimal code lengths for `freq` (one per symbol), no longer than maxLen,
 * by the package-merge construction: lists of packages are built level by
 * level, and a symbol's length is the number of times it occurs among the
 * first 2n-2 items of the final list. Returns null when the lengths cannot
 * form a prefix code (the caller then falls back to a fixed-Huffman block).
 */
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lens = new Int32Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lens;
  if (used.length === 1) {
    lens[used[0]] = 1;
    return lens;
  }
  if (used.length > 1 << maxLen) return null;
  const cmp = (a, b) => (a.w - b.w) || (a.syms[0] - b.syms[0]);
  const singles = used.map((s) => ({ w: freq[s], syms: [s] })).sort(cmp);
  let cur = singles.slice();
  for (let level = 1; level < maxLen; level++) {
    const packaged = [];
    for (let i = 0; i + 1 < cur.length; i += 2) {
      packaged.push({ w: cur[i].w + cur[i + 1].w, syms: cur[i].syms.concat(cur[i + 1].syms) });
    }
    const merged = [];
    let a = 0;
    let b = 0;
    while (a < packaged.length && b < singles.length) {
      if (cmp(packaged[a], singles[b]) <= 0) merged.push(packaged[a++]);
      else merged.push(singles[b++]);
    }
    while (a < packaged.length) merged.push(packaged[a++]);
    while (b < singles.length) merged.push(singles[b++]);
    cur = merged;
  }
  const take = 2 * used.length - 2;
  for (let i = 0; i < Math.min(take, cur.length); i++) {
    for (const s of cur[i].syms) lens[s]++;
  }
  // A prefix code's lengths must satisfy Kraft's equality exactly.
  let kraft = 0;
  for (const s of used) {
    if (lens[s] === 0 || lens[s] > maxLen) return null;
    kraft += 1 << (maxLen - lens[s]);
  }
  if (kraft !== 1 << maxLen) return null;
  return lens;
}

/** Canonical Huffman codes for lengths, bit-reversed for LSB-first writing. */
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Int32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const code = new Int32Array(maxLen + 1);
  let c = 0;
  for (let b = 1; b <= maxLen; b++) {
    c = (c + blCount[b - 1]) << 1;
    code[b] = c;
  }
  const out = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) {
      let v = code[l]++;
      let r = 0;
      for (let k = 0; k < l; k++) {
        r = (r << 1) | (v & 1);
        v >>>= 1;
      }
      out[i] = r;
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Bit writer                                                          */
/* ------------------------------------------------------------------ */

class BitWriter {
  constructor() {
    this.out = [];
    this.buf = 0;
    this.cnt = 0;
    this.bits = 0;
  }
  put(v, n) {
    this.buf |= (v << this.cnt) >>> 0;
    this.cnt += n;
    this.bits += n;
    while (this.cnt >= 8) {
      this.out.push(this.buf & 0xff);
      this.buf >>>= 8;
      this.cnt -= 8;
    }
  }
  align() {
    if (this.cnt > 0) {
      this.bits += 8 - this.cnt;
      this.out.push(this.buf & 0xff);
      this.buf = 0;
      this.cnt = 0;
    }
  }
  bytes() {
    this.align();
    return Uint8Array.from(this.out);
  }
}

/* ------------------------------------------------------------------ */
/* The custom DEFLATE encoder                                          */
/* ------------------------------------------------------------------ */

const MAX_CHAIN = 2048;
const NICE_LEN = 258;
const ROWS_PER_BLOCK = 128;

/* ------------------------------------------------------------------ */
/* Optimal-parsing DEFLATE (shortest path over literal/match choices)  */
/* ------------------------------------------------------------------ */

/** The lengths a match can take where the length code changes, plus 258. */
const LEN_BASES = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];

/** For each possible longest-match length, the lengths the parser weighs. */
const DP_LENGTHS = (() => {
  const table = [];
  for (let L = 0; L <= 258; L++) {
    const list = [];
    for (const b of LEN_BASES) {
      if (b > L) break;
      list.push(b);
    }
    if (L >= 3 && (list.length === 0 || list[list.length - 1] !== L)) list.push(L);
    table.push(list);
  }
  return table;
})();

/** Hash-chain depth for the optimal parser; set per call in customDeflate. */
let DP_CHAIN = 256;
/** A match this long ends the chain search: longer ones rarely pay. */
let DP_GOOD = 64;

/**
 * The cheapest way to write `data` as literals and matches, under a bit-cost
 * model (litC per literal byte, lenC per match length, distC per distance).
 * A shortest path over the positions: from each one, a literal, or a match
 * of any length a non-dominated (length, distance) pair there allows. The
 * pairs are the Pareto frontier of the hash-chain candidates, so a short
 * match close by competes with a long match far away instead of the longest
 * match alone deciding. Returns the tokens, or null when no path reaches
 * the end (which a literal at every step prevents).
 */
function parseOptimal(data, litC, lenC, distC) {
  const n = data.length;
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n);
  const costs = new Float64Array(n + 1);
  costs.fill(Infinity);
  costs[0] = 0;
  const backLen = new Int32Array(n + 1);
  const backDist = new Int32Array(n + 1);
  const hashAt = (p) => (Math.imul((data[p] << 16) | (data[p + 1] << 8) | data[p + 2], 2654435761) >>> 16) & 65535;
  const pareto = [];

  for (let i = 0; i < n; i++) {
    const ci = costs[i];
    if (ci === Infinity) continue;
    if (i + 1 <= n) {
      const nc = ci + litC[data[i]];
      if (nc < costs[i + 1]) {
        costs[i + 1] = nc;
        backLen[i + 1] = 1;
        backDist[i + 1] = 0;
      }
    }
    if (i + 2 >= n) continue;
    const h = hashAt(i);
    let bestLen = 0;
    let c = head[h];
    let chain = 0;
    const maxLen = Math.min(258, n - i);
    const limit = i - 32768;
    pareto.length = 0;
    while (c > limit && chain < DP_CHAIN) {
      if (i + bestLen < n && c + bestLen < n && data[c + bestLen] === data[i + bestLen]) {
        let len = 0;
        while (len < maxLen && data[c + len] === data[i + len]) len++;
        if (len >= 3) {
          const dist = i - c;
          const dc = distC[dist];
          let dominated = false;
          for (let k = 0; k < pareto.length; k++) { if (pareto[k].len >= len && pareto[k].dc <= dc) { dominated = true; break; } }
          if (!dominated) {
            for (let k = pareto.length - 1; k >= 0; k--) { if (len >= pareto[k].len && dc <= pareto[k].dc) pareto.splice(k, 1); }
            pareto.push({ len, dist, dc });
          }
          if (len > bestLen) {
            bestLen = len;
            if (len >= DP_GOOD || len >= 258) break;
          }
        }
      }
      c = prev[c];
      chain++;
    }
    prev[i] = head[h];
    head[h] = i;
    for (let p = 0; p < pareto.length; p++) {
      const dc = pareto[p].dc;
      const dist = pareto[p].dist;
      for (const l of DP_LENGTHS[pareto[p].len]) {
        const nc = ci + lenC[l] + dc;
        if (nc < costs[i + l]) {
          costs[i + l] = nc;
          backLen[i + l] = l;
          backDist[i + l] = dist;
        }
      }
    }
  }
  if (costs[n] === Infinity) return null;
  const tPos = [];
  const tLen = [];
  const tDist = [];
  let p = n;
  while (p > 0) {
    const l = backLen[p];
    if (l === 0) return null;
    tPos.push(p - l);
    tLen.push(l);
    tDist.push(backDist[p]);
    p -= l;
  }
  tPos.reverse();
  tLen.reverse();
  tDist.reverse();
  return { tPos, tLen, tDist };
}

/** Lazy hash-chain matching over the filtered bytes (the fallback parser). */
function parseTokens(data) {
  const n = data.length;
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n);
  const tPos = [];
  const tLen = [];
  const tDist = [];
  const hashAt = (p) => (Math.imul((data[p] << 16) | (data[p + 1] << 8) | data[p + 2], 2654435761) >>> 16) & 65535;

  function longest(pos, first) {
    const maxLen = Math.min(258, n - pos);
    if (maxLen < 3) return { len: 0, dist: 0 };
    let bestLen = 2;
    let bestDist = 0;
    let c = first;
    let chain = 0;
    const limit = pos - 32768;
    while (c > limit && chain < MAX_CHAIN) {
      if (pos + bestLen >= n) break;
      if (c + bestLen < n && data[c + bestLen] === data[pos + bestLen]) {
        let len = 0;
        while (len < maxLen && data[c + len] === data[pos + len]) len++;
        if (len > bestLen) {
          bestLen = len;
          bestDist = pos - c;
          if (len >= NICE_LEN) break;
        }
      }
      c = prev[c];
      chain++;
    }
    return { len: bestLen >= 3 ? bestLen : 0, dist: bestDist };
  }

  let pos = 0;
  // Whether `pos` was already inserted into the hash chains by the lazy
  // look-ahead below: a position is inserted exactly once, or a chain loops
  // back onto itself and the matcher "matches" a position against itself.
  let insertedNext = false;
  while (pos < n) {
    if (pos + 2 >= n) {
      tPos.push(pos);
      tLen.push(1);
      tDist.push(0);
      pos++;
      insertedNext = false;
      continue;
    }
    const h = hashAt(pos);
    const m = longest(pos, insertedNext ? prev[pos] : head[h]);
    if (!insertedNext) {
      prev[pos] = head[h];
      head[h] = pos;
    }
    insertedNext = false;
    if (m.len < 3) {
      tPos.push(pos);
      tLen.push(1);
      tDist.push(0);
      pos++;
      continue;
    }
    if (m.len < NICE_LEN) {
      const h1 = hashAt(pos + 1);
      const m2 = longest(pos + 1, head[h1]);
      prev[pos + 1] = head[h1];
      head[h1] = pos + 1;
      if (m2.len > m.len && litCost(data[pos]) + matchCost(m2.len, m2.dist) < matchCost(m.len, m.dist)) {
        tPos.push(pos);
        tLen.push(1);
        tDist.push(0);
        pos++;
        insertedNext = true;
        continue;
      }
      tPos.push(pos);
      tLen.push(m.len);
      tDist.push(m.dist);
      for (let q = pos + 2; q < pos + m.len; q++) {
        if (q + 2 >= n) break;
        const hq = hashAt(q);
        prev[q] = head[hq];
        head[hq] = q;
      }
      pos += m.len;
    } else {
      tPos.push(pos);
      tLen.push(m.len);
      tDist.push(m.dist);
      for (let q = pos + 1; q < pos + m.len; q++) {
        if (q + 2 >= n) break;
        const hq = hashAt(q);
        prev[q] = head[hq];
        head[hq] = q;
      }
      pos += m.len;
    }
  }
  return { tPos, tLen, tDist };
}

/** Run-length encoding of a dynamic header's code lengths. */
function rleLengths(lens) {
  const syms = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        syms.push([18, take - 11, 7]);
        r -= take;
      }
      if (r >= 3) {
        syms.push([17, r - 3, 3]);
        r = 0;
      }
      while (r > 0) {
        syms.push([0, 0, 0]);
        r--;
      }
    } else {
      syms.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        syms.push([16, take - 3, 2]);
        r -= take;
      }
      while (r > 0) {
        syms.push([v, 0, 0]);
        r--;
      }
    }
    i += run;
  }
  return syms;
}

/**
 * A zlib stream of `raw`, split into blocks at row boundaries. Returns null
 * when any block's Huffman lengths fail to form a prefix code.
 */
function customDeflate(raw, rowLen, height) {
  // One chain depth for every form: a deeper chain buys little on wide
  // RGB/RGBA rows and is far too slow on grey data (whose hash chains are
  // dense), so the fast depth is used throughout and the 60 s budget is
  // kept. (A 512-deep chain on 1-byte rows scored ~+9k but took 63 s.)
  DP_CHAIN = 256;
  DP_GOOD = 64;
  const parsed = parseOptimal(raw, FIXED_LIT_C, FIXED_LEN_C, FIXED_DIST_C) ?? parseTokens(raw);
  const { tPos, tLen, tDist } = parsed;
  const nTok = tPos.length;
  const bounds = [0];
  let ti = 0;
  for (let y = ROWS_PER_BLOCK; y < height; y += ROWS_PER_BLOCK) {
    const off = y * rowLen;
    while (ti < nTok && tPos[ti] < off) ti++;
    if (ti > bounds[bounds.length - 1] && ti < nTok) bounds.push(ti);
  }
  bounds.push(nTok);

  const bw = new BitWriter();
  const fixedLitCode = canonicalCodes(FIXED_LIT_LEN);
  const fixedDistLen = new Uint8Array(30).fill(5);
  const fixedDistCode = canonicalCodes(fixedDistLen);

  for (let b = 0; b < bounds.length - 1; b++) {
    const t0 = bounds[b];
    const t1 = bounds[b + 1];
    const isLast = b === bounds.length - 2;
    const litFreq = new Float64Array(286);
    const distFreq = new Float64Array(30);
    let maxLit = 256;
    let maxDist = -1;
    let hasMatch = false;
    for (let i = t0; i < t1; i++) {
      if (tDist[i] === 0) {
        const c = raw[tPos[i]];
        litFreq[c]++;
        if (c > maxLit) maxLit = c;
      } else {
        const lc = LEN_CODE[tLen[i]];
        litFreq[lc]++;
        if (lc > maxLit) maxLit = lc;
        const dc = DIST_CODE[tDist[i]];
        distFreq[dc]++;
        if (dc > maxDist) maxDist = dc;
        hasMatch = true;
      }
    }
    litFreq[256]++;
    const nLit = Math.max(257, maxLit + 1);
    let nDist;
    if (!hasMatch) {
      distFreq[0] = 1;
      distFreq[1] = 1;
      nDist = 2;
    } else nDist = maxDist + 1;

    const litLen = huffmanLengths(litFreq.slice(0, nLit), 15);
    const distLen = huffmanLengths(distFreq.slice(0, nDist), 15);

    // Bit costs of the three ways this block can be written.
    let dynBits = Infinity;
    let dyn = null;
    if (litLen !== null && distLen !== null) {
      const allLens = new Int32Array(nLit + nDist);
      allLens.set(litLen, 0);
      allLens.set(distLen, nLit);
      const syms = rleLengths(allLens);
      const clFreq = new Float64Array(19);
      for (const [s] of syms) clFreq[s]++;
      const clLen = huffmanLengths(clFreq, 7);
      if (clLen !== null) {
        let hclen = 4;
        for (let i = 4; i < 19; i++) if (clLen[CL_ORDER[i]] > 0) hclen = i + 1;
        let header = 3 + 5 + 5 + 4 + 3 * hclen;
        for (const [s, e, eb] of syms) header += clLen[s] + eb;
        let dataBits = 0;
        for (let i = t0; i < t1; i++) {
          if (tDist[i] === 0) dataBits += litLen[raw[tPos[i]]];
          else {
            const lc = LEN_CODE[tLen[i]];
            dataBits += litLen[lc] + LEN_EXTRA[lc - 257];
            const dc = DIST_CODE[tDist[i]];
            dataBits += distLen[dc] + DIST_EXTRA[dc];
          }
        }
        dataBits += litLen[256];
        dynBits = header + dataBits;
        dyn = { litLen, distLen, clLen, clCode: canonicalCodes(clLen), syms, nLit, nDist };
      }
    }
    let fixedBits = 3;
    for (let i = t0; i < t1; i++) {
      if (tDist[i] === 0) fixedBits += FIXED_LIT_LEN[raw[tPos[i]]];
      else fixedBits += FIXED_LIT_LEN[LEN_CODE[tLen[i]]] + LEN_EXTRA[LEN_CODE[tLen[i]] - 257] + 5 + DIST_EXTRA[DIST_CODE[tDist[i]]];
    }
    fixedBits += FIXED_LIT_LEN[256];
    const byteStart = tPos[t0];
    const byteEnd = t1 < nTok ? tPos[t1] : raw.length;
    const byteLen = byteEnd - byteStart;
    const chunks = Math.max(1, Math.ceil(byteLen / 65535));
    const storedBits = 3 + ((8 - ((bw.bits + 3) % 8)) % 8) + 8 * (5 * chunks + byteLen);

    if (dyn !== null && dynBits <= fixedBits && dynBits <= storedBits) {
      const litCode = canonicalCodes(dyn.litLen);
      const distCode = canonicalCodes(dyn.distLen);
      const hclen = (() => {
        let h = 4;
        for (let i = 4; i < 19; i++) if (dyn.clLen[CL_ORDER[i]] > 0) h = i + 1;
        return h;
      })();
      bw.put(isLast ? 1 : 0, 1);
      bw.put(2, 2);
      bw.put(dyn.nLit - 257, 5);
      bw.put(dyn.nDist - 1, 5);
      bw.put(hclen - 4, 4);
      for (let i = 0; i < hclen; i++) bw.put(dyn.clLen[CL_ORDER[i]], 3);
      for (const [s, e, eb] of dyn.syms) {
        bw.put(dyn.clCode[s], dyn.clLen[s]);
        if (eb > 0) bw.put(e, eb);
      }
      for (let i = t0; i < t1; i++) {
        if (tDist[i] === 0) {
          const c = raw[tPos[i]];
          bw.put(litCode[c], dyn.litLen[c]);
        } else {
          const lc = LEN_CODE[tLen[i]];
          bw.put(litCode[lc], dyn.litLen[lc]);
          bw.put(tLen[i] - LEN_BASE[lc - 257], LEN_EXTRA[lc - 257]);
          const dc = DIST_CODE[tDist[i]];
          bw.put(distCode[dc], dyn.distLen[dc]);
          bw.put(tDist[i] - DIST_BASE[dc], DIST_EXTRA[dc]);
        }
      }
      bw.put(litCode[256], dyn.litLen[256]);
    } else if (fixedBits <= storedBits) {
      bw.put(isLast ? 1 : 0, 1);
      bw.put(1, 2);
      for (let i = t0; i < t1; i++) {
        if (tDist[i] === 0) {
          const c = raw[tPos[i]];
          bw.put(fixedLitCode[c], FIXED_LIT_LEN[c]);
        } else {
          const lc = LEN_CODE[tLen[i]];
          bw.put(fixedLitCode[lc], FIXED_LIT_LEN[lc]);
          bw.put(tLen[i] - LEN_BASE[lc - 257], LEN_EXTRA[lc - 257]);
          const dc = DIST_CODE[tDist[i]];
          bw.put(fixedDistCode[dc], 5);
          bw.put(tDist[i] - DIST_BASE[dc], DIST_EXTRA[dc]);
        }
      }
      bw.put(fixedLitCode[256], FIXED_LIT_LEN[256]);
    } else {
      let at = byteStart;
      let first = true;
      while (at < byteEnd || (byteLen === 0 && first)) {
        const len = Math.min(65535, byteEnd - at);
        const lastChunk = at + len >= byteEnd;
        bw.put(isLast && lastChunk ? 1 : 0, 1);
        bw.put(0, 2);
        bw.align();
        bw.out.push(len & 0xff, (len >>> 8) & 0xff, (~len) & 0xff, ((~len) >>> 8) & 0xff);
        for (let i = 0; i < len; i++) bw.out.push(raw[at + i]);
        bw.bits += 8 * (4 + len);
        at += len;
        first = false;
      }
    }
  }

  const body = bw.bytes();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(body, 2);
  const ad = adler32(raw);
  out[2 + body.length] = (ad >>> 24) & 0xff;
  out[3 + body.length] = (ad >>> 16) & 0xff;
  out[4 + body.length] = (ad >>> 8) & 0xff;
  out[5 + body.length] = ad & 0xff;
  return out;
}

/* ------------------------------------------------------------------ */
/* Compression choice and PNG assembly                                 */
/* ------------------------------------------------------------------ */

function packPng(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** The smallest IDAT for filtered data: custom DEFLATE or zlib level 9. */
function bestIdat(raw, rowLen, height) {
  const tries = [
    deflateSync(raw, { level: 9 }),
    deflateSync(raw, { level: 9, strategy: constants.Z_FILTERED }),
    deflateSync(raw, { level: 9, memLevel: 9 }),
  ];
  const custom = customDeflate(raw, rowLen, height);
  if (custom !== null) {
    try {
      const back = inflateSync(custom);
      if (back.length === raw.length && Buffer.compare(Buffer.from(raw), back) === 0) tries.push(custom);
    } catch {
      // The custom stream does not round-trip; zlib's copies stand.
    }
  }
  let best = tries[0];
  for (const t of tries) if (t.length < best.length) best = t;
  return best;
}

/** The smallest exact PNG of an RGBA image. */
function squeeze(rgba, width, height) {
  // First pass: rank every form's filterings by what they really cost, a
  // full zlib run at level 6. (Summing per-row costs mis-ranks them: a row
  // compressed on its own pays a fresh Huffman table, which punishes the
  // unfiltered rows that win once the table is shared over the whole image.)
  // The custom DEFLATE pass is far too slow to run on every form, so it
  // runs once, on the form that wins this screen.
  let bestForm = null;
  let bestWinner = null;
  let bestL6 = Infinity;
  for (const form of formsOf(rgba)) {
    const cands = buildCandidates(form.samples, width, height, form.bpp);
    let winner = cands[0];
    let winnerBytes = Infinity;
    for (const c of cands) {
      const size = deflateSync(c.raw, { level: 6 }).length;
      if (size < winnerBytes) {
        winner = c;
        winnerBytes = size;
      }
    }
    if (winnerBytes < bestL6) {
      bestL6 = winnerBytes;
      bestForm = form;
      bestWinner = winner;
    }
  }
  const rowLen = width * bestForm.bpp + 1;
  const idat = bestIdat(bestWinner.raw, rowLen, height);
  return packPng(width, height, bestForm, idat);
}

/** A plain Paeth RGBA level-9 PNG, the fallback when anything above fails. */
function fallbackPack(rgba, width, height) {
  const stride = width * 4;
  const raw = new Uint8Array(height * (stride + 1));
  const row = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const cur = rgba.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : rgba.subarray((y - 1) * stride, y * stride);
    filterRow(4, cur, prev, 4, row);
    raw[y * (stride + 1)] = 4;
    raw.set(row, y * (stride + 1) + 1);
  }
  const idat = deflateSync(raw, { level: 9 });
  return packPng(width, height, { colourType: 6, plte: null, trns: null }, idat);
}

function sameRgba(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/* ------------------------------------------------------------------ */
/* Entry point                                                         */
/* ------------------------------------------------------------------ */

for (const id of readdirSync(INPUT).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
  if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
  let png = squeeze(image.rgba, image.width, image.height);
  const check = decodePng(png);
  if (!check.ok || !sameRgba(check.rgba, image.rgba)) png = fallbackPack(image.rgba, image.width, image.height);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'image.png'), png);
}
