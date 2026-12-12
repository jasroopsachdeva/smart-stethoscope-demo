// Demo app. Heart mode: up to 4 chest sites -> quality gate -> murmur model -> max over the kept sites -> interim
// threshold. Lung mode (Experimental): up to 4 sites -> lung model -> possible wheeze (highest site) and breathing rate;
// crackles are hidden until the model detects them reliably. ECG mode (Experimental): one lead -> ECG model ->
// possible atrial fibrillation (AF), other rhythm or too noisy; 30 s over Bluetooth (BLE v2), a WAV file or a sample.
// Bluetooth recordings are drawn live (the last 5 s). Wording follows CLAUDE.md: it flags possible findings for a
// clinician to review. Nothing is uploaded.
import { decide, decideEcg, decideLung, ecgVerdict, encodeWav, lungVerdict, scoreClip, scoreEcg, scoreLung, verdict } from "./pipeline.js";

const VERSION = "0.10.2";
// Heart results until the age field exists (docs/ROADMAP.md): the murmur model and thresholds come from CirCor children.
const ADULT_NOTE = "Trained on children's recordings; it may miss valve disease in adults.";
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"; // same version as package.json
const MODES = { // per mode: subtitle, sites, samples, seconds per Bluetooth recording (0: none), model files (P, session once loaded)
  heart: {
    sub: "Flags possible heart murmurs. Not a diagnosis.", record: 20, spec: "model/preprocess.json", onnx: "model/murmur.onnx",
    segOnnx: "model/segmenter.onnx", // S1/S2 segmenter: heart rate
    sites: [["AV", "Aortic"], ["PV", "Pulmonic"], ["TV", "Tricuspid"], ["MV", "Mitral"]],
    samples: [
      ["samples/85036_AV.wav", "CirCor child 85036, aortic (murmur present)"],
      ["samples/85134_TV.wav", "CirCor child 85134, tricuspid (murmur absent)"],
      ["samples/84829_MV.wav", "CirCor child 84829, mitral (murmur absent, noisy)"],
    ],
  },
  lung: {
    sub: "Experimental. Flags possible wheezes. Not a diagnosis.", record: 15, spec: "model/lung.json", onnx: "model/lung.onnx",
    sites: [["RU", "Right upper"], ["LU", "Left upper"], ["RL", "Right lower"], ["LL", "Left lower"]],
    samples: [
      ["samples/lung_wheeze.wav", "HF_Lung_V1 test clip (wheeze labelled)"],
      ["samples/lung_clear.wav", "HF_Lung_V1 test clip (no wheeze labelled)"],
    ],
  },
  ecg: {
    sub: "Experimental. Flags possible atrial fibrillation. Not a diagnosis.", record: 30, spec: "model/ecg.json", onnx: "model/ecg.onnx",
    sites: [["ECG", "Recording"]], labels: { N: "sinus rhythm", A: "AF", O: "other rhythm", "~": "too noisy" },
    samples: [
      ["samples/ecg_af.wav", "PhysioNet/CinC 2017 record A01303 (AF labelled)"],
      ["samples/ecg_sinus.wav", "PhysioNet/CinC 2017 record A02670 (sinus rhythm labelled)"],
    ],
  },
};
const BLE = { // docs/BLE.md
  service: "0f736d74-85e7-4130-9aa2-8e7d0a04bc01", audio: "de27f44f-94f9-4241-a80c-d7d742c5782c",
  control: "7ce74912-57fc-40db-9a15-fe3bcc923801", info: "a7c09eb9-97eb-40e4-bdfd-43a38f67d19e",
  ecg: "f76c5c08-6cd1-4132-bad8-b1ad93b110e5", // v2 firmware
};
const send = (c, b) => (c.writeValueWithResponse ? c.writeValueWithResponse(Uint8Array.of(b)) : c.writeValue(Uint8Array.of(b))); // Control; Bluefy may lack the first
const MAX_LOST = 0.01; // re-record if Bluetooth lost more than this share of the samples, or an ECG pad was loose as long
const PAD_LOOSE = -32768; // ECG sample value from the firmware: the AD8232 says a pad is loose (docs/BLE.md)
const DEVICE_OFFSET = null; // our stethoscope's quality-gate calibration: TBD (docs/PREPROCESSING.md, section 2)

const $ = (s, el = document) => el.querySelector(s);
const clips = {};
let G, mode, M, device = null, recording = false; // M = MODES[mode]
const names = () => Object.fromEntries(M.sites);

function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
const stamp = () => `steth-${new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-")}`;

function buildSites() {
  const tpl = $("#site-template").content.firstElementChild;
  $("#sites").replaceChildren();
  for (const [id, name] of M.sites) {
    const el = tpl.cloneNode(true);
    el.id = `site-${id}`;
    $("h2", el).textContent = `${name} (${id})`;
    $(".record", el).textContent = `Record ${M.record} s`;
    $(".record", el).hidden = !M.record;
    const sel = $(".sample", el);
    for (const [file, label] of M.samples) sel.add(new Option(label, file));
    sel.onchange = async () => {
      const file = sel.value;
      sel.value = "";
      if (file) await load(id, await (await fetch(file)).arrayBuffer(), file.split("/").pop(), "sample");
    };
    $(".file", el).onchange = async (ev) => {
      const f = ev.target.files[0];
      ev.target.value = "";
      if (f) await load(id, await f.arrayBuffer(), f.name, "file");
    };
    $(".record", el).onclick = () => record(id);
    $(".save-wav", el).onclick = () => save(new Blob([clips[id].wav], { type: "audio/wav" }), `${stamp()}-${id}.wav`);
    $(".clear", el).onclick = () => { delete clips[id]; render(id); update(); };
    $("#sites").append(el);
  }
  setDevice($("#device-status").textContent);
}

async function load(id, wav, name, source, dropped = 0, loose = 0, packets = 0) { // dropped, loose: shares of the samples; packets: dropped Bluetooth packets
  const st = $(`#site-${id} .state`), m = M;
  if (!m.session) { st.textContent = "The model is still loading; try again in a moment."; return; }
  st.className = "state";
  st.textContent = "Scoring...";
  let c;
  try {
    const lost = dropped > MAX_LOST;
    if (m === MODES.ecg) {
      const r = await scoreEcg(ort, m.session, wav, m.P);
      c = { seconds: r.seconds, sample_rate: r.sr, windows: r.windows, ms: r.ms, rerecord: lost || loose > MAX_LOST, p: r.p,
            pad_loose: loose };
    } else if (m === MODES.lung) {
      const r = await scoreLung(ort, m.session, wav, m.P);
      c = { seconds: r.seconds, sample_rate: r.sr, windows: r.windows, ms: r.ms, rerecord: lost, wheeze: r.wheeze,
            rate: r.rate }; // rate: breaths per minute
    } else {
      const offset = source === "device" ? DEVICE_OFFSET : G.offset, calibrated = offset !== null;
      const r = await scoreClip(ort, m.session, wav, m.P, G, offset ?? G.offset, m.seg);
      c = {
        seconds: r.seconds, sample_rate: r.sr, windows: r.windows, ms: r.ms,
        gate: { score: r.gateScore, threshold: G.threshold, calibrated, rerecord: calibrated && r.rerecord },
        rerecord: (calibrated && r.rerecord) || lost, clipScore: r.clipScore, windowProbs: r.probs, bpm: r.bpm,
      };
    }
  } catch (err) {
    if (m !== M) return; // the mode changed while scoring
    delete clips[id];
    render(id);
    st.textContent = `Could not use this recording: ${err.message}`;
    return update();
  }
  if (m !== M) return;
  clips[id] = { site: id, name, source, wav, bluetooth_lost: dropped, packets_dropped: packets, ...c };
  render(id);
  update();
}

function render(id) {
  const el = $(`#site-${id}`), c = clips[id], st = $(".state", el), tm = $(".timing", el);
  $(".saves", el).hidden = !c;
  $(".trace", el).hidden = c?.source !== "device";
  st.className = "state";
  tm.textContent = "";
  if (!c) { st.textContent = "No recording yet."; return; }
  if (c.rerecord) {
    st.classList.add("rerecord");
    st.textContent = c.bluetooth_lost > MAX_LOST
      ? `Re-record: Bluetooth lost ${(100 * c.bluetooth_lost).toFixed(1)}% of the recording.`
      : c.pad_loose > MAX_LOST ? `Re-record: pad loose for ${(100 * c.pad_loose).toFixed(0)}% of the recording. Press the pads on firmly.`
      : `Re-record: the recording is too noisy (quality score ${c.gate.score.toFixed(2)}).`;
  } else if (M === MODES.ecg) {
    st.textContent = M.P.classes.map((k, i) => `${M.labels[k]} ${c.p[i].toFixed(3)}`).join(", ") +
      `; ${c.seconds.toFixed(1)} s, ${c.name}.`;
  } else if (M === MODES.lung) {
    st.textContent = `Wheeze score ${c.wheeze.toFixed(3)}, about ${Math.round(c.rate)} breaths/min; ` +
      `${c.seconds.toFixed(1)} s, ${c.name}. No quality check in Lung mode yet.`;
  } else {
    st.textContent = `Clip score ${c.clipScore.toFixed(3)}, ` + (c.bpm ? `heart rate about ${Math.round(c.bpm)} bpm, ` : "") +
      `${c.seconds.toFixed(1)} s, ${c.name}` +
      (c.gate.calibrated ? "" : ". Quality check not calibrated for this stethoscope yet.");
  }
  tm.textContent = `Processed in ${Math.round(c.ms.features + c.ms.model)} ms on this device ` +
    `(features ${Math.round(c.ms.features)} ms, model ${Math.round(c.ms.model)} ms, ${c.windows} window${c.windows > 1 ? "s" : ""} of ` +
    `${M.P.window / M.P.sample_rate} s).` +
    (c.source === "device" ? ` Bluetooth: ${c.packets_dropped} packets dropped (${(100 * c.bluetooth_lost).toFixed(1)}% of samples).` : "");
}

function update() {
  const all = M.sites.map(([id]) => clips[id]).filter(Boolean), v = $("#verdict"), lung = M === MODES.lung, ecg = M === MODES.ecg;
  const d = ecg ? decideEcg(all[0], M.P) : lung ? decideLung(all, M.P) : decide(all, M.P);
  $("#save-json").disabled = !all.length;
  v.className = "verdict";
  $("#detail").textContent = "";
  $("#note").textContent = "";
  if (!d) {
    v.textContent = all.length ? "No usable recording yet: re-record the marked sites."
      : ecg ? "Add an ECG recording." : "Add a recording for at least one site.";
    return;
  }
  if (ecg) {
    v.classList.add(d.finding === "none" ? "clear" : "flag");
    v.textContent = ecgVerdict(d, $("#role").value);
    $("#detail").textContent = `AF score ${d.p.A.toFixed(3)} vs threshold ${d.threshold.toFixed(3)} (per recording); ` +
      `most likely: ${M.labels[d.top]} (${d.p[d.top].toFixed(3)}).`;
    return;
  }
  if (lung) {
    v.classList.add(d.wheeze.flagged ? "flag" : "clear");
    v.textContent = lungVerdict(d, $("#role").value, names());
    $("#detail").textContent = `Breathing rate about ${Math.round(d.rate)} per minute (median). Highest wheeze score ` +
      `${d.wheeze.score.toFixed(3)} vs threshold ${d.wheeze.threshold.toFixed(3)} (per 15 s clip); ` +
      `${d.kept} of ${all.length} recordings used.`;
    return;
  }
  v.classList.add(d.flagged ? "flag" : "clear");
  v.textContent = verdict(d, $("#role").value, names());
  $("#note").textContent = ADULT_NOTE;
  $("#detail").textContent = (d.bpm ? `Heart rate about ${Math.round(d.bpm)} bpm (median). ` : "") +
    `Patient score ${d.score.toFixed(3)} (max over sites) vs threshold ` +
    `${d.threshold.toFixed(3)} for ${d.sites} usable site${d.sites > 1 ? "s" : ""}; ${d.kept} of ${all.length} recordings used.` +
    (d.sites < 3 ? " With fewer than 3 usable sites the result is less specific: re-record the rejected sites if you can." : "");
}

function saveResults() {
  const all = M.sites.map(([id]) => clips[id]).filter(Boolean), role = $("#role").value, sites = all.map(({ wav, ...rest }) => rest);
  const head = { app: `Smart Stethoscope demo ${VERSION}`, saved: new Date().toISOString(), mode, role };
  let out;
  if (M === MODES.ecg) {
    const d = decideEcg(all[0], M.P);
    out = {
      ...head, model: "ecg.onnx (one network; Experimental)", threshold: M.P.thresholds.af,
      threshold_note: "interim: set on PhysioNet/CinC 2017 (AliveCor) recordings; the ECG add-on needs its own",
      result: d ? ecgVerdict(d, role) : "no usable recording", probabilities: d ? d.p : null, sites,
    };
  } else if (M === MODES.lung) {
    const d = decideLung(all, M.P);
    out = {
      ...head, model: "lung.onnx (one network; Experimental: wheeze and breathing rate only)",
      threshold: M.P.thresholds.wheeze, threshold_note: "interim: set per 15 s clip on HF_Lung_V1 data; each stethoscope needs its own",
      result: d ? lungVerdict(d, role, names()) : "no usable recording", wheeze: d ? d.wheeze : null,
      breaths_per_min: d ? d.rate : null, sites,
    };
  } else {
    const d = decide(all, M.P);
    out = {
      ...head, model: "murmur.onnx (mean of 3 networks)", threshold: d ? d.threshold : M.P.threshold, usable_sites: d ? d.sites : 0,
      threshold_note: "interim: set on CirCor data, one per number of usable sites; each stethoscope needs its own",
      result: d ? verdict(d, role, names()) : "no usable recording", note: d ? ADULT_NOTE : null, clearest_site: d ? d.site : null,
      patient_score: d ? d.score : null, heart_rate_bpm: d ? d.bpm : null, sites,
    };
  }
  save(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }), `${stamp()}.json`);
}

function setDevice(text) {
  $("#device-status").textContent = text;
  document.querySelectorAll(".record").forEach((b) => (b.disabled = !device || !M.session || recording || (M === MODES.ecg && !device.ecg)));
  $("#mode").disabled = recording;
}

async function connect() {
  try {
    const dev = await navigator.bluetooth.requestDevice({ filters: [{ services: [BLE.service] }] });
    setDevice(`Connecting to ${dev.name ?? "the stethoscope"}...`);
    const svc = await (await dev.gatt.connect()).getPrimaryService(BLE.service);
    const info = JSON.parse(new TextDecoder().decode(await (await svc.getCharacteristic(BLE.info)).readValue()));
    const audio = await svc.getCharacteristic(BLE.audio);
    await audio.startNotifications();
    const ecg = info.v >= 2 ? await svc.getCharacteristic(BLE.ecg) : null; // v1 firmware: audio only
    if (ecg) await ecg.startNotifications();
    device = { dev, audio, ecg, control: await svc.getCharacteristic(BLE.control), sr: info.sr, ecgSr: info.ecg_sr, test: !!info.test };
    dev.addEventListener("gattserverdisconnected", () => { device = null; setDevice(`Disconnected from ${dev.name ?? "the stethoscope"}.`); });
    setDevice(`Connected: ${dev.name ?? "stethoscope"} (${info.sr} Hz${ecg ? `, ECG ${info.ecg_sr} Hz` : ""}, firmware ${info.fw}).` +
      (device.test ? " TEST MODE: a test tone and a synthetic ECG, not a person. Results mean nothing." : ""));
  } catch (err) {
    if (err.name !== "NotFoundError") setDevice(`Bluetooth: ${err.message}`); // NotFoundError = chooser closed
  }
}

async function record(id) {
  const ecg = M === MODES.ecg, chr = ecg ? device.ecg : device.audio, sr = ecg ? device.ecgSr : device.sr;
  const { control } = device, seconds = M.record, need = sr * seconds, samples = new Int16Array(need);
  const st = $(`#site-${id} .state`), trace = $(`#site-${id} .trace`);
  let n = 0, next = null, lost = 0, drops = 0, frame = 0, done;
  const finished = new Promise((resolve) => (done = resolve));
  const onData = (ev) => {
    const v = ev.target.value, seq = v.getUint16(0, true), count = (v.byteLength - 2) >> 1;
    if (next !== null && seq !== next) { const k = (seq - next + 65536) % 65536; drops += k; lost += k * count; n += k * count; }
    next = (seq + 1) % 65536;
    for (let i = 0; i < count && n < need; i++) samples[n++] = v.getInt16(2 + 2 * i, true);
    const loose = ecg && samples[Math.min(n, need) - 1] === PAD_LOOSE;
    st.textContent = `Recording ${Math.min(seconds, Math.floor(n / sr))} / ${seconds} s. ` +
      (loose ? "Pad loose: press the pads on firmly." : ecg ? "Sit still, arms relaxed." : "Keep the chest piece still.") +
      ` Dropped packets: ${drops}.`;
    frame ||= requestAnimationFrame(() => { frame = 0; draw(trace, samples, Math.min(n, need), 5 * sr, ecg ? PAD_LOOSE : null); });
    if (n >= need) done();
  };
  recording = true;
  trace.hidden = false;
  setDevice($("#device-status").textContent);
  chr.addEventListener("characteristicvaluechanged", onData);
  try {
    await send(control, 1);
    await Promise.race([finished, new Promise((_, fail) => setTimeout(() => fail(new Error(`no ${ecg ? "ECG" : "audio"} from the stethoscope`)), (seconds + 5) * 1000))]);
  } catch (err) {
    st.textContent = `Recording failed: ${err.message}`;
    return;
  } finally {
    chr.removeEventListener("characteristicvaluechanged", onData);
    send(control, 0).catch(() => {});
    recording = false;
    setDevice($("#device-status").textContent);
  }
  let loose = 0;
  if (ecg) for (let i = 0; i < need; i++) if (samples[i] === PAD_LOOSE) { samples[i] = 0; loose++; } // zeros, like Bluetooth gaps
  await load(id, encodeWav(samples, sr), `${ecg ? "ECG" : names()[id]} recording`, "device", Math.min(1, lost / need), loose / need, drops);
}

function draw(cv, x, n, span, gap = null) { // live trace: the last `span` samples of x[0..n), scaled to fit; `gap` values are left out
  const g = cv.getContext("2d"), v = x.subarray(Math.max(0, n - span), n);
  g.clearRect(0, 0, cv.width, cv.height);
  g.fillStyle = g.strokeStyle = getComputedStyle(cv).color;
  if (v.length && v[v.length - 1] === gap) { // ECG: a pad is loose right now
    g.font = "bold 28px system-ui, sans-serif";
    g.textAlign = "center";
    g.fillText("Pad loose", cv.width / 2, cv.height / 2 + 10);
    return;
  }
  let lo = Infinity, hi = -Infinity, pen = false;
  for (const a of v) if (a !== gap) { lo = Math.min(lo, a); hi = Math.max(hi, a); }
  g.beginPath();
  v.forEach((a, i) => {
    if (a === gap) { pen = false; return; }
    const px = (i * cv.width) / span, py = cv.height * (0.95 - (0.9 * (a - lo)) / (hi - lo || 1));
    if (pen) g.lineTo(px, py);
    else g.moveTo(px, py);
    pen = true;
  });
  g.stroke();
}

async function loadModel(m) { // once per mode, on first use
  try {
    m.P = await (await fetch(m.spec)).json();
    m.session = await ort.InferenceSession.create(m.onnx, { executionProviders: ["wasm"] });
    if (m.segOnnx) m.seg = await ort.InferenceSession.create(m.segOnnx, { executionProviders: ["wasm"] });
  } catch (err) {
    m.error = err;
  }
}

async function setMode(name) {
  mode = name;
  M = MODES[name];
  localStorage.setItem("steth-mode", name);
  for (const id of Object.keys(clips)) delete clips[id];
  $(".sub").textContent = M.sub;
  $("#model-status").textContent = "Loading the model...";
  buildSites();
  update();
  M.ready ??= loadModel(M);
  await M.ready;
  if (M !== MODES[name]) return;
  $("#model-status").textContent = M.error ? `Could not load the model: ${M.error.message}` : `Model ready (app ${VERSION}).`;
  if (M.error) return;
  $("#thr-note").textContent = M === MODES.ecg
    ? `AF threshold ${M.P.thresholds.af.toFixed(3)} is interim: it was set on PhysioNet/CinC 2017 (AliveCor) recordings, ` +
      "and the ECG add-on needs its own. Bluetooth ECG needs stethoscope firmware 0.3.0 or later."
    : M === MODES.lung
    ? `Wheeze threshold ${M.P.thresholds.wheeze.toFixed(3)} is interim: it was set on HF_Lung_V1 data, and each ` +
      "stethoscope needs its own. Crackles are not shown: the model does not detect them reliably yet."
    : `Threshold ${M.P.threshold.toFixed(3)} is interim: it was set on CirCor data, and each stethoscope needs its own.`;
  setDevice($("#device-status").textContent);
}

async function init() {
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
  $("#save-json").onclick = saveResults;
  $("#connect").onclick = connect;
  const role = $("#role"); // result wording by user role, remembered on this phone; default Doctor
  role.value = localStorage.getItem("steth-role") ?? "doctor";
  role.onchange = () => { localStorage.setItem("steth-role", role.value); update(); };
  const sel = $("#mode"); // Heart (default), Lung or ECG, remembered on this phone
  sel.value = MODES[localStorage.getItem("steth-mode")] ? localStorage.getItem("steth-mode") : "heart";
  sel.onchange = () => setMode(sel.value);
  if (!navigator.bluetooth) {
    $("#connect").disabled = true;
    $("#device-status").textContent = "Bluetooth needs Chrome (Android or a laptop) or Bluefy (iPhone). Files and samples work here.";
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = ORT_DIST;
  try {
    G = await (await fetch("model/gate.json")).json();
  } catch (err) {
    $("#model-status").textContent = `Could not load the quality gate: ${err.message}`;
  }
  await setMode(sel.value);
}

init();
