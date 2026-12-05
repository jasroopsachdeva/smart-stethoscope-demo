// Murmur screener pipeline: a JavaScript port of ai/steth (features.py, quality.py, export.py) following
// docs/PREPROCESSING.md, with constants from model/preprocess.json and model/gate.json. Runs in browsers
// and in Node (npm test). Maths is float64; values are rounded to float32 (Math.fround) where the Python
// reference holds float32 arrays, so outputs match it closely.

const f32 = Math.fround;

/** WAV bytes -> {sr, x}: mono, raw sample values as scipy.io.wavfile gives them (scale never matters). */
export function decodeWav(buffer) {
  const v = new DataView(buffer);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Not a WAV file");
  let fmt = null, data = null;
  for (let o = 12; o + 8 <= buffer.byteLength; ) {
    const id = tag(o), size = v.getUint32(o + 4, true);
    if (id === "fmt ") {
      fmt = { code: v.getUint16(o + 8, true), ch: v.getUint16(o + 10, true), sr: v.getUint32(o + 12, true),
              bits: v.getUint16(o + 22, true) };
      if (fmt.code === 0xfffe) fmt.code = v.getUint16(o + 32, true); // WAVE_FORMAT_EXTENSIBLE sub-format
    } else if (id === "data") {
      data = { at: o + 8, bytes: Math.min(size, buffer.byteLength - o - 8) };
    }
    o += 8 + size + (size & 1);
  }
  if (!fmt || !data) throw new Error("WAV file without fmt or data chunk");
  const bps = fmt.bits / 8, n = Math.floor(data.bytes / (bps * fmt.ch));
  const read = {
    "1/8": (o) => v.getUint8(o),
    "1/16": (o) => v.getInt16(o, true),
    "1/24": (o) => ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) * 256),
    "1/32": (o) => v.getInt32(o, true),
    "3/32": (o) => v.getFloat32(o, true),
    "3/64": (o) => v.getFloat64(o, true),
  }[`${fmt.code}/${fmt.bits}`];
  if (!read) throw new Error(`Unsupported WAV format ${fmt.code}, ${fmt.bits}-bit`);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let c = 0; c < fmt.ch; c++) s += f32(read(data.at + (i * fmt.ch + c) * bps));
    x[i] = f32(s / fmt.ch);
  }
  return { sr: fmt.sr, x };
}

/** 16-bit PCM mono WAV bytes from integer samples. */
export function encodeWav(samples, sr) {
  const buf = new ArrayBuffer(44 + 2 * samples.length), v = new DataView(buf);
  const put = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  put(0, "RIFF"); v.setUint32(4, 36 + 2 * samples.length, true); put(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, 2 * sr, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  put(36, "data"); v.setUint32(40, 2 * samples.length, true);
  samples.forEach((s, i) => v.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(s))), true));
  return buf;
}

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

function besselI0(x) {
  let sum = 1, term = 1;
  for (let k = 1; k < 100 && term > 1e-17 * sum; k++) { term *= (x / (2 * k)) ** 2; sum += term; }
  return sum;
}

/** scipy.signal.firwin(numtaps, cutoff, window=("kaiser", beta)): low-pass, unit gain at DC. */
function firwinKaiser(numtaps, cutoff, beta) {
  const alpha = (numtaps - 1) / 2, h = new Float64Array(numtaps), i0b = besselI0(beta);
  for (let n = 0; n < numtaps; n++) {
    const a = cutoff * (n - alpha);
    const sinc = a === 0 ? 1 : Math.sin(Math.PI * a) / (Math.PI * a);
    h[n] = cutoff * sinc * (besselI0(beta * Math.sqrt(1 - ((n - alpha) / alpha) ** 2)) / i0b);
  }
  const s = h.reduce((a, b) => a + b, 0);
  return h.map((c) => c / s);
}

/** Resample to `target` Hz like scipy.signal.resample_poly with its defaults (float32 filter and output). */
export function resample(x, sr, target) {
  if (sr === target) return x;
  const g = gcd(sr, target), up = target / g, down = sr / g, nIn = x.length;
  const nOut = Math.ceil((nIn * up) / down), halfLen = 10 * Math.max(up, down);
  const h = firwinKaiser(2 * halfLen + 1, 1 / Math.max(up, down), 5.0).map((c) => f32(f32(c) * up));
  const pre = down - (halfLen % down), skip = Math.floor((halfLen + pre) / down);
  const y = new Float64Array(nOut);
  for (let o = 0; o < nOut; o++) { // y[o] = sum_k hpad[k] * upsampled(x)[(o + skip) * down - k]
    const j0 = (o + skip) * down;
    let acc = 0;
    for (let k = j0 % up; k <= j0; k += up) {
      const i = (j0 - k) / up, t = k - pre;
      if (t >= h.length) break;
      if (t >= 0 && i < nIn) acc += h[t] * x[i];
    }
    y[o] = f32(acc);
  }
  return y;
}

/** scipy.signal.sosfilt_zi for second-order sections with a0 = 1. */
function sosfiltZi(sos) {
  let scale = 1;
  return sos.map(([b0, b1, b2, , a1, a2]) => {
    const B0 = b1 - a1 * b0, B1 = b2 - a2 * b0, det = 1 + a1 + a2; // solve [[1+a1, -1], [a2, 1]] z = B
    const z = [scale * ((B0 + B1) / det), scale * (((1 + a1) * B1 - a2 * B0) / det)];
    scale *= (b0 + b1 + b2) / (1 + a1 + a2);
    return z;
  });
}

function sosfilt(sos, x, zi) {
  const y = new Float64Array(x.length), z = zi.map((r) => r.slice());
  for (let n = 0; n < x.length; n++) {
    let xc = x[n];
    for (let s = 0; s < sos.length; s++) {
      const c = sos[s], zz = z[s], yn = c[0] * xc + zz[0];
      zz[0] = c[1] * xc - c[4] * yn + zz[1];
      zz[1] = c[2] * xc - c[5] * yn;
      xc = yn;
    }
    y[n] = xc;
  }
  return y;
}

/** Zero-phase filtering like scipy.signal.sosfiltfilt (odd padding, default pad length). */
export function sosfiltfilt(sos, x) {
  const ntaps = 2 * sos.length + 1 - Math.min(sos.filter((s) => s[2] === 0).length, sos.filter((s) => s[5] === 0).length);
  const pad = 3 * ntaps, n = x.length;
  if (n <= pad) throw new Error(`Clip too short to filter (${n} samples)`);
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) {
    ext[i] = f32(2 * x[0] - x[pad - i]);
    ext[pad + n + i] = f32(2 * x[n - 1] - x[n - 2 - i]);
  }
  ext.set(x, pad);
  const zi = sosfiltZi(sos);
  const fwd = sosfilt(sos, ext, zi.map(([a, b]) => [a * ext[0], b * ext[0]])).reverse();
  const bwd = sosfilt(sos, fwd, zi.map(([a, b]) => [a * fwd[0], b * fwd[0]])).reverse();
  return bwd.slice(pad, pad + n);
}

/** Windows of `win` samples every `hop`; a clip shorter than one window is zero-padded. */
export function windows(x, win, hop) {
  if (x.length < win) { const p = new Float64Array(win); p.set(x); x = p; }
  const out = [];
  for (let s = 0; s + win <= x.length; s += hop) out.push(x.subarray(s, s + win));
  return out;
}

/** Band-pass, unit RMS, float32: the model's input signal. */
export function prep(x, P) {
  const b = sosfiltfilt(P.bandpass_sos, x);
  let ss = 0;
  for (const v of b) ss += v * v;
  const d = Math.sqrt(ss / b.length) + 1e-8;
  return b.map((v) => f32(v / d));
}

const ffts = new Map();
function fftPlan(n) {
  if (!ffts.has(n)) {
    const bits = Math.log2(n), rev = new Uint32Array(n), cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n; i++) rev[i] = parseInt(i.toString(2).padStart(bits, "0").split("").reverse().join(""), 2);
    for (let k = 0; k < n / 2; k++) { cos[k] = Math.cos((2 * Math.PI * k) / n); sin[k] = Math.sin((2 * Math.PI * k) / n); }
    ffts.set(n, { rev, cos, sin });
  }
  return ffts.get(n);
}

function fft(re, im) { // in place, forward, radix 2
  const n = re.length, { rev, cos, sin } = fftPlan(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = i, k = 0; j < i + half; j++, k += step) {
        const l = j + half, tr = re[l] * cos[k] + im[l] * sin[k], ti = im[l] * cos[k] - re[l] * sin[k];
        re[l] = re[j] - tr; im[l] = im[j] - ti; re[j] += tr; im[j] += ti;
      }
    }
  }
}

/** Log-mel windows: Float32Array (windows x n_mels x frames) and the window count. */
export function logmel(xn, P) {
  const W = windows(xn, P.window, P.hop), N = P.n_fft, nB = N / 2 + 1, nM = P.n_mels, nF = P.frames;
  const hann = Float64Array.from(P.hann, f32);
  const bands = P.mel_filterbank.map((row) => {
    const lo = row.findIndex((c) => c > 0), hi = row.findLastIndex((c) => c > 0);
    return lo < 0 ? { lo: 0, w: [] } : { lo, w: row.slice(lo, hi + 1) };
  });
  const out = new Float32Array(W.length * nM * nF), re = new Float64Array(N), im = new Float64Array(N), pw = new Float64Array(nB);
  W.forEach((w, wi) => {
    for (let f = 0; f < nF; f++) {
      for (let i = 0; i < N; i++) { re[i] = f32(w[f * P.frame_hop + i] * hann[i]); im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < nB; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
      bands.forEach(({ lo, w: c }, m) => {
        let s = 0;
        for (let k = 0; k < c.length; k++) s += c[k] * pw[lo + k];
        out[(wi * nM + m) * nF + f] = Math.log(s + 1e-6);
      });
    }
  });
  return { data: out, n: W.length };
}

/** Quality-gate features per window (f1 >400 Hz ratio, f2 periodicity, f3 kurtosis) of the 2 kHz signal. */
export function gateFeatures(x, P) {
  const blk = P.frame_hop, lags = [Math.trunc((0.3 * P.sample_rate) / blk), Math.trunc((2.0 * P.sample_rate) / blk)];
  const wh = windows(sosfiltfilt(P.gate_highpass_sos, x), P.window, P.hop);
  return windows(sosfiltfilt(P.bandpass_sos, x), P.window, P.hop).map((b, wi) => {
    const h = wh[wi], N = b.length, nb = N / blk;
    let pb = 0, ph = 0, p4 = 0;
    for (let i = 0; i < N; i++) { const q = b[i] * b[i]; pb += q; ph += h[i] * h[i]; p4 += q * q; }
    const p = pb / N + 1e-12, e = new Float64Array(nb);
    for (let t = 0; t < nb; t++) { let s = 0; for (let i = 0; i < blk; i++) s += b[t * blk + i] ** 2; e[t] = s / blk; }
    const em = e.reduce((a, c) => a + c, 0) / nb;
    let ee = 0;
    for (let t = 0; t < nb; t++) { e[t] -= em; ee += e[t] * e[t]; }
    let best = -Infinity;
    for (let k = lags[0]; k <= lags[1]; k++) {
      let s = 0;
      for (let t = 0; t < nb - k; t++) s += e[t] * e[t + k];
      best = Math.max(best, s / (nb - k));
    }
    return [Math.log10(ph / N / p + 1e-12), best / (ee / nb + 1e-12), Math.log10(p4 / N / (p * p))];
  });
}

/** Gate window probabilities and clip decision; offset = the device's calibration (gate.json: CirCor's). */
export function gate(q, G, offset = G.offset) {
  const probs = q.map((f) => 1 / (1 + Math.exp(-(f.reduce((s, v, i) => s + (v - offset[i]) * G.weights[i], 0) + G.bias))));
  const score = probs.reduce((a, b) => a + b, 0) / probs.length;
  return { probs, score, rerecord: score >= G.threshold };
}

/** One clip through the whole pipeline. `ort` is onnxruntime-web, `session` the murmur.onnx session. */
export async function scoreClip(ort, session, wavBuffer, P, G, offset = G.offset) {
  const t0 = performance.now();
  const { sr, x: raw } = decodeWav(wavBuffer);
  const x = resample(raw, sr, P.sample_rate);
  const q = gateFeatures(x, P), g = gate(q, G, offset);
  const L = logmel(prep(x, P), P);
  const t1 = performance.now();
  const out = await session.run({ logmel: new ort.Tensor("float32", L.data, [L.n, 1, P.n_mels, P.frames]) });
  const probs = Array.from(out.prob.data);
  const t2 = performance.now();
  return {
    sr, seconds: raw.length / sr, windows: L.n, gateFeatures: q, gateScore: g.score, rerecord: g.rerecord,
    probs, clipScore: probs.reduce((a, b) => a + b, 0) / probs.length,
    ms: { features: t1 - t0, model: t2 - t1 }, logmel: L, x,
  };
}

/** Patient decision from the kept clips ({site, clipScore, rerecord}): max over the kept clips' scores vs the
 * threshold for that many usable sites (fewer sites need a lower one to keep Se >= 0.90). */
export function decide(clips, P) {
  const kept = clips.filter((c) => c && !c.rerecord);
  if (!kept.length) return null;
  const sites = {};
  for (const c of kept) sites[c.site] = Math.max(sites[c.site] ?? 0, c.clipScore);
  const n = Object.keys(sites).length, threshold = P.thresholds?.[n] ?? P.threshold;
  const score = Math.max(...Object.values(sites));
  const site = Object.keys(sites).find((s) => sites[s] === score); // highest-scoring ("clearest") usable site
  return { score, threshold, flagged: score >= threshold, kept: kept.length, sites: n, site };
}

/** Result text for a decide() result by user role (CLAUDE.md wording rule): "doctor" (default) or "health_worker".
 * names: site code -> name, e.g. {AV: "Aortic"}. */
export function verdict(d, role, names) {
  if (role === "health_worker") return d.flagged ? "Possible murmur: refer to a doctor" : "No murmur detected. This doesn't rule out heart disease.";
  return d.flagged ? `Possible murmur detected, clearest at the ${names[d.site].toLowerCase()} site (${d.site})` : "No murmur detected";
}

// Lung mode (ai/steth/lung.py; constants in model/lung.json): the same audio front end at 4 kHz with a 100 Hz
// high-pass, 15 s windows, and a model with 80 ms frame outputs for P.classes (inhale, exhale, wheeze, crackle).
// The app shows wheeze and breathing rate only (Experimental); crackle scores are computed for the parity test only.

/** Inhalations in one window's P(inhale) frames: runs of p >= rule.threshold lasting at least rule.min_frames. */
export function breaths(p, rule) {
  let n = 0, run = 0;
  for (const v of [...p, 0]) {
    if (v >= rule.threshold) run++;
    else { if (run >= rule.min_frames) n++; run = 0; }
  }
  return n;
}

/** One clip in Lung mode: wheeze and crackle scores (max over windows and frames) and breaths per minute (mean over
 * windows, each window's count over the seconds of audio in it). `session` is the lung.onnx session. */
export async function scoreLung(ort, session, wavBuffer, P) {
  const t0 = performance.now();
  const { sr, x: raw } = decodeWav(wavBuffer);
  const x = resample(raw, sr, P.sample_rate);
  const L = logmel(prep(x, P), P);
  const t1 = performance.now();
  const out = await session.run({ logmel: new ort.Tensor("float32", L.data, [L.n, 1, P.n_mels, P.frames]) });
  const t2 = performance.now(), T = P.out_frames, C = P.classes.length;
  const row = (w, name) => out.prob.data.subarray((w * C + P.classes.indexOf(name)) * T, (w * C + P.classes.indexOf(name) + 1) * T);
  let wheeze = 0, crackle = 0, rate = 0;
  for (let w = 0; w < L.n; w++) {
    wheeze = Math.max(wheeze, ...row(w, "wheeze"));
    crackle = Math.max(crackle, ...row(w, "crackle"));
    rate += (breaths(row(w, "inhale"), P.rate_rule) * 60) / (Math.min(P.window, x.length - w * P.hop) / P.sample_rate) / L.n;
  }
  return {
    sr, seconds: raw.length / sr, windows: L.n, probs: Array.from(out.prob.data), wheeze, crackle, rate,
    ms: { features: t1 - t0, model: t2 - t1 }, logmel: L, x,
  };
}

/** Lung-mode result from the kept clips ({site, wheeze, rate}): possible wheeze if the highest clip score reaches
 * P.thresholds.wheeze (set per 15 s clip); breathing rate = median over the clips. */
export function decideLung(clips, P) {
  const kept = clips.filter((c) => c && !c.rerecord);
  if (!kept.length) return null;
  const r = kept.map((c) => c.rate).sort((a, b) => a - b), m = r.length >> 1;
  const top = kept.reduce((a, c) => (c.wheeze > a.wheeze ? c : a)); // highest-scoring ("clearest") clip
  const t = P.thresholds.wheeze;
  return { kept: kept.length, rate: r.length % 2 ? r[m] : (r[m - 1] + r[m]) / 2,
    wheeze: { score: top.wheeze, threshold: t, flagged: top.wheeze >= t, site: top.site } };
}

/** Lung-mode result text by user role (CLAUDE.md wording rule). names: site code -> name, e.g. {RU: "Right upper"}. */
export function lungVerdict(d, role, names) {
  const w = d.wheeze;
  if (role === "health_worker") return w.flagged ? "Possible wheeze: refer to a doctor" : "No wheeze detected. This doesn't rule out lung disease.";
  return w.flagged ? `Possible wheeze detected, clearest at the ${names[w.site].toLowerCase()} site (${w.site})` : "No wheeze detected";
}
