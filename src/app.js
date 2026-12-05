// Demo app: up to 4 chest sites -> quality gate -> murmur model -> max over the kept sites -> interim threshold.
// Wording follows CLAUDE.md: it flags a possible abnormality for a clinician to review. Nothing is uploaded.
import { decide, encodeWav, scoreClip, verdict } from "./pipeline.js";

const VERSION = "0.5.0";
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"; // same version as package.json
const SITES = [["AV", "Aortic"], ["PV", "Pulmonic"], ["TV", "Tricuspid"], ["MV", "Mitral"]];
const NAMES = Object.fromEntries(SITES);
const SAMPLES = [
  ["samples/85036_AV.wav", "CirCor child 85036, aortic (murmur present)"],
  ["samples/85134_TV.wav", "CirCor child 85134, tricuspid (murmur absent)"],
  ["samples/84829_MV.wav", "CirCor child 84829, mitral (murmur absent, noisy)"],
];
const BLE = { // docs/BLE.md
  service: "0f736d74-85e7-4130-9aa2-8e7d0a04bc01", audio: "de27f44f-94f9-4241-a80c-d7d742c5782c",
  control: "7ce74912-57fc-40db-9a15-fe3bcc923801", info: "a7c09eb9-97eb-40e4-bdfd-43a38f67d19e",
};
const RECORD_S = 20;
const MAX_LOST = 0.01; // re-record if Bluetooth lost more than this share of the audio
const DEVICE_OFFSET = null; // our stethoscope's quality-gate calibration: TBD (docs/PREPROCESSING.md, section 2)

const $ = (s, el = document) => el.querySelector(s);
const siteName = (id) => SITES.find(([s]) => s === id)[1];
const clips = {};
let P, G, session, device = null, recording = false;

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
  for (const [id, name] of SITES) {
    const el = tpl.cloneNode(true);
    el.id = `site-${id}`;
    $("h2", el).textContent = `${name} (${id})`;
    const sel = $(".sample", el);
    for (const [file, label] of SAMPLES) sel.add(new Option(label, file));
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
}

async function load(id, wav, name, source, dropped = 0) {
  const st = $(`#site-${id} .state`);
  if (!session) { st.textContent = "The model is still loading; try again in a moment."; return; }
  st.className = "state";
  st.textContent = "Scoring...";
  try {
    const offset = source === "device" ? DEVICE_OFFSET : G.offset, calibrated = offset !== null;
    const r = await scoreClip(ort, session, wav, P, G, offset ?? G.offset);
    clips[id] = {
      site: id, name, source, wav, seconds: r.seconds, sample_rate: r.sr, windows: r.windows,
      gate: { score: r.gateScore, threshold: G.threshold, calibrated, rerecord: calibrated && r.rerecord },
      bluetooth_lost: dropped, rerecord: (calibrated && r.rerecord) || dropped > MAX_LOST,
      clipScore: r.clipScore, windowProbs: r.probs, ms: { features: r.ms.features, model: r.ms.model },
    };
  } catch (err) {
    delete clips[id];
    render(id);
    st.textContent = `Could not use this recording: ${err.message}`;
    return update();
  }
  render(id);
  update();
}

function render(id) {
  const el = $(`#site-${id}`), c = clips[id], st = $(".state", el), tm = $(".timing", el);
  $(".saves", el).hidden = !c;
  st.className = "state";
  tm.textContent = "";
  if (!c) { st.textContent = "No recording yet."; return; }
  if (c.rerecord) {
    st.classList.add("rerecord");
    st.textContent = c.bluetooth_lost > MAX_LOST
      ? `Re-record: Bluetooth lost ${(100 * c.bluetooth_lost).toFixed(1)}% of the audio.`
      : `Re-record: the recording is too noisy (quality score ${c.gate.score.toFixed(2)}).`;
  } else {
    st.textContent = `Clip score ${c.clipScore.toFixed(3)}, ${c.seconds.toFixed(1)} s, ${c.name}` +
      (c.gate.calibrated ? "" : ". Quality check not calibrated for this stethoscope yet.");
  }
  tm.textContent = `Processed in ${Math.round(c.ms.features + c.ms.model)} ms on this device ` +
    `(features ${Math.round(c.ms.features)} ms, model ${Math.round(c.ms.model)} ms, ${c.windows} windows of 5 s).`;
}

function update() {
  const all = SITES.map(([id]) => clips[id]).filter(Boolean), d = decide(all, P), v = $("#verdict");
  $("#save-json").disabled = !all.length;
  v.className = "verdict";
  $("#detail").textContent = "";
  if (!d) {
    v.textContent = all.length ? "No usable recording yet: re-record the marked sites." : "Add a recording for at least one site.";
    return;
  }
  v.classList.add(d.flagged ? "flag" : "clear");
  v.textContent = verdict(d, $("#role").value, NAMES);
  $("#detail").textContent = `Patient score ${d.score.toFixed(3)} (max over sites) vs threshold ` +
    `${d.threshold.toFixed(3)} for ${d.sites} usable site${d.sites > 1 ? "s" : ""}; ${d.kept} of ${all.length} recordings used.` +
    (d.sites < 3 ? " With fewer than 3 usable sites the result is less specific: re-record the rejected sites if you can." : "");
}

function saveResults() {
  const all = SITES.map(([id]) => clips[id]).filter(Boolean), d = decide(all, P);
  const out = {
    app: `Smart Stethoscope demo ${VERSION}`, saved: new Date().toISOString(), model: "murmur.onnx (mean of 3 networks)",
    threshold: d ? d.threshold : P.threshold, usable_sites: d ? d.sites : 0,
    threshold_note: "interim: set on CirCor data, one per number of usable sites; each stethoscope needs its own",
    role: $("#role").value, result: d ? verdict(d, $("#role").value, NAMES) : "no usable recording", loudest_site: d ? d.site : null,
    patient_score: d ? d.score : null, sites: all.map(({ wav, ...rest }) => rest),
  };
  save(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }), `${stamp()}.json`);
}

function setDevice(text) {
  $("#device-status").textContent = text;
  document.querySelectorAll(".record").forEach((b) => (b.disabled = !device || !session || recording));
}

async function connect() {
  try {
    const dev = await navigator.bluetooth.requestDevice({ filters: [{ services: [BLE.service] }] });
    setDevice(`Connecting to ${dev.name ?? "the stethoscope"}...`);
    const svc = await (await dev.gatt.connect()).getPrimaryService(BLE.service);
    const info = JSON.parse(new TextDecoder().decode(await (await svc.getCharacteristic(BLE.info)).readValue()));
    const audio = await svc.getCharacteristic(BLE.audio);
    await audio.startNotifications();
    device = { dev, audio, control: await svc.getCharacteristic(BLE.control), sr: info.sr };
    dev.addEventListener("gattserverdisconnected", () => { device = null; setDevice(`Disconnected from ${dev.name ?? "the stethoscope"}.`); });
    setDevice(`Connected: ${dev.name ?? "stethoscope"} (${info.sr} Hz, firmware ${info.fw}).`);
  } catch (err) {
    if (err.name !== "NotFoundError") setDevice(`Bluetooth: ${err.message}`); // NotFoundError = chooser closed
  }
}

async function record(id) {
  const { audio, control, sr } = device, need = sr * RECORD_S, samples = new Int16Array(need);
  const st = $(`#site-${id} .state`);
  let n = 0, next = null, lost = 0, done;
  const finished = new Promise((resolve) => (done = resolve));
  const onData = (ev) => {
    const v = ev.target.value, seq = v.getUint16(0, true), count = (v.byteLength - 2) >> 1;
    if (next !== null && seq !== next) { const gap = ((seq - next + 65536) % 65536) * count; lost += gap; n += gap; }
    next = (seq + 1) % 65536;
    for (let i = 0; i < count && n < need; i++) samples[n++] = v.getInt16(2 + 2 * i, true);
    st.textContent = `Recording ${Math.min(RECORD_S, Math.floor(n / sr))} / ${RECORD_S} s. Keep the chest piece still.`;
    if (n >= need) done();
  };
  recording = true;
  setDevice($("#device-status").textContent);
  audio.addEventListener("characteristicvaluechanged", onData);
  try {
    await control.writeValueWithResponse(Uint8Array.of(1));
    await Promise.race([finished, new Promise((_, fail) => setTimeout(() => fail(new Error("no audio from the stethoscope")), (RECORD_S + 5) * 1000))]);
  } catch (err) {
    st.textContent = `Recording failed: ${err.message}`;
    return;
  } finally {
    audio.removeEventListener("characteristicvaluechanged", onData);
    control.writeValueWithResponse(Uint8Array.of(0)).catch(() => {});
    recording = false;
    setDevice($("#device-status").textContent);
  }
  await load(id, encodeWav(samples, sr), `${siteName(id)} recording`, "device", Math.min(1, lost / need));
}

async function init() {
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
  buildSites();
  $("#save-json").onclick = saveResults;
  $("#connect").onclick = connect;
  const role = $("#role"); // result wording by user role, remembered on this phone; default Doctor
  role.value = localStorage.getItem("steth-role") ?? "doctor";
  role.onchange = () => { localStorage.setItem("steth-role", role.value); update(); };
  if (!navigator.bluetooth) {
    $("#connect").disabled = true;
    $("#device-status").textContent = "Bluetooth needs Chrome on Android. Files and samples work here.";
  }
  try {
    [P, G] = await Promise.all(["model/preprocess.json", "model/gate.json"].map((u) => fetch(u).then((r) => r.json())));
    $("#thr").textContent = P.threshold.toFixed(3);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = ORT_DIST;
    session = await ort.InferenceSession.create("model/murmur.onnx", { executionProviders: ["wasm"] });
    $("#model-status").textContent = `Model ready (app ${VERSION}).`;
  } catch (err) {
    $("#model-status").textContent = `Could not load the model: ${err.message}`;
  }
}

init();
