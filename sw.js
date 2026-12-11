// Offline support. App files: network first, cached copy when offline (so a redeploy shows up at once).
// onnxruntime-web from the CDN: versioned and immutable, so cache first.
const CACHE = "steth-0.10.1";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const FILES = ["./", "index.html", "style.css", "manifest.webmanifest", "src/app.js", "src/pipeline.js",
  "model/murmur.onnx", "model/preprocess.json", "model/gate.json", "model/lung.onnx", "model/lung.json",
  "model/segmenter.onnx", "model/ecg.onnx", "model/ecg.json",
  "icons/icon-192.png", "icons/icon-512.png", "samples/85036_AV.wav", "samples/85134_TV.wav", "samples/84829_MV.wav",
  "samples/lung_wheeze.wav", "samples/lung_clear.wav", "samples/ecg_af.wav", "samples/ecg_sinus.wav"];

self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(caches.keys()
  .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
  .then(() => self.clients.claim())));
const fetchAndCache = (req) => fetch(req).then((res) => {
  if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
  return res;
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  if (req.url.startsWith(ORT)) e.respondWith(caches.match(req).then((hit) => hit || fetchAndCache(req)));
  else if (req.url.startsWith(self.location.origin)) {
    e.respondWith(fetchAndCache(req).catch(() => caches.match(req, { ignoreSearch: true })));
  }
});
