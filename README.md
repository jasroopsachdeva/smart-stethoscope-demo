# Smart Stethoscope demo app

A static PWA for Chrome on Android. Research demo, not a medical device: it **flags possible heart murmurs. Not a diagnosis.**

**Live:** https://jasroopsachdeva.github.io/smart-stethoscope-demo/

## Flow
- Up to 4 chest sites, one clip each. A clip can come from a WAV file, one of the 3 bundled CirCor samples, or the stethoscope over Bluetooth (20 s, `docs/BLE.md`).
- Each clip goes through the quality gate. If the gate rejects it, the app asks for a re-record; otherwise the clip is scored.
- The patient score is the max of the kept clips' scores, compared with the interim threshold for that number of usable sites (0.346 with 4, down to 0.113 with 1; under 3 sites the app suggests re-recording).
- Result wording by user role (setting under Result, remembered on the phone; default Doctor). Doctor: "Possible murmur detected" with the site where it is clearest (the highest score, not measured loudness), or "No murmur detected". Health worker: "Possible murmur: refer to a doctor", or "No murmur detected. This doesn't rule out heart disease."
- The app shows ms per clip and saves the WAV and a results JSON to Downloads. Nothing is uploaded.

## Pipeline
- `src/pipeline.js` ports `ai/steth` (spec: `docs/PREPROCESSING.md`). It includes scipy's `resample_poly` and `sosfiltfilt`.
- The model runs through onnxruntime-web 1.31.1 (WASM, loaded from jsdelivr, about 15 MB on first use and cached offline afterwards).
- `model/` holds copies of `ai/runs/export/`: `murmur.onnx`, `gate.json` and `preprocess.json`.
- Gate offsets:
  - Files and samples use CirCor's offset.
  - Our stethoscope's offset is still TBD (`DEVICE_OFFSET` in `src/app.js`). Until it is set, the gate only reports for device recordings and rejects nothing.

## Run, test, deploy
- **Local:** serve this folder over HTTP, e.g. `python -m http.server 8765` here, then open http://localhost:8765.
- **Test:** `npm install`, then `npm test`. This runs the 20 golden clips from `ai/runs/export/golden` (build them with `python -m steth.export circor_ema@0,1,2 circor_final_ema` in `ai/`), and the probabilities must match Python within 1e-4.
- **Deploy:** copy `index.html style.css manifest.webmanifest sw.js README.md src model samples icons` plus an empty `.nojekyll` into the repo `jasroopsachdeva/smart-stethoscope-demo` and push to `main`; GitHub Pages serves it. When files change, bump `CACHE` in `sw.js` so offline copies refresh.

## Credits
The sample recordings come from the [CirCor DigiScope Phonocardiogram Dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (Oliveira et al., "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification", IEEE JBHI 2022), distributed by PhysioNet under the Open Data Commons Attribution License v1.0.
