# Smart Stethoscope demo app

A static PWA for Chrome on Android. Research demo, not a medical device: it **flags possible heart murmurs. Not a diagnosis.** Lung mode is labelled **Experimental** and **flags possible wheezes. Not a diagnosis.** It also shows the breathing rate; crackles are hidden until the model detects them reliably. Heart mode also shows the heart rate. ECG mode is labelled **Experimental** and **flags possible atrial fibrillation. Not a diagnosis.**

**Live:** https://jasroopsachdeva.github.io/smart-stethoscope-demo/

## Flow
- Up to 4 chest sites, one clip each. A clip can come from a WAV file, one of the 3 bundled CirCor samples, or the stethoscope over Bluetooth (20 s, `docs/BLE.md`).
- Each clip goes through the quality gate. If the gate rejects it, the app asks for a re-record; otherwise the clip is scored.
- The patient score is the max of the kept clips' scores, compared with the interim threshold for that number of usable sites (0.346 with 4, down to 0.113 with 1; under 3 sites the app suggests re-recording).
- Result wording by user role (setting under Result, remembered on the phone; default Doctor). Doctor: "Possible murmur detected" with the site where it is clearest (the highest score, not measured loudness), or "No murmur detected". Health worker: "Possible murmur: refer to a doctor", or "No murmur detected. This doesn't rule out heart disease."
- Heart rate: the S1/S2 segmenter (`model/segmenter.onnx`) gives P(S1) per 20 ms frame, and the autocorrelation peak of that track gives the beat period (spec: `docs/PREPROCESSING.md`, section 4). The app shows each kept clip's rate and the median over them. On CirCor it is within 2.6 bpm of the annotated beats on average.
- The app shows ms per clip and saves the WAV and a results JSON to Downloads. Nothing is uploaded.
- **Lung mode (Experimental)** (setting under the title, remembered; default Heart). Up to 4 sites (right/left, upper/lower), 15 s clips, no quality gate yet. Each clip gets a wheeze score (max over 80 ms frames) and a breathing rate (inhalations per minute; the counting rule was picked on validation patients so that it does not over-count there). Possible wheeze is flagged if the highest clip score reaches the interim threshold in `model/lung.json`; the breathing rate shown is the median over clips. Doctor: "Possible wheeze detected" with the site where it is clearest, or "No wheeze detected". Health worker: "Possible wheeze: refer to a doctor", or "No wheeze detected. This doesn't rule out lung disease." The model also outputs crackles, but the app hides them (AUC 0.68 on HF_Lung_V1 test, 0.58 on KAUH).
- **ECG mode (Experimental)**, for the planned AD8232 add-on: one recording from a WAV file (resampled to 300 Hz) or one of 2 bundled PhysioNet/CinC 2017 samples. Bluetooth ECG is not available yet. The model gives probabilities for sinus rhythm, AF, other rhythm and too noisy (mean over 15 s windows). AF is flagged if P(AF) reaches the interim threshold in `model/ecg.json` (AF Se >= 0.90 on validation records); otherwise the most likely class decides. Doctor: "Possible atrial fibrillation (AF) detected", "Possible other rhythm (not AF) detected" or "No AF detected". Health worker: "Possible AF: refer to a doctor", "Possible other rhythm problem: refer to a doctor" or "No AF detected. This doesn't rule out heart disease." Too noisy: "Too noisy to read: record again". Test results: AF Sp 0.945 at Se 0.94 (`docs/PREPROCESSING.md`, section 7).

## Pipeline
- `src/pipeline.js` ports `ai/steth` (spec: `docs/PREPROCESSING.md`). It includes scipy's `resample_poly` and `sosfiltfilt`.
- The model runs through onnxruntime-web 1.31.1 (WASM, loaded from jsdelivr, about 15 MB on first use and cached offline afterwards).
- `model/` holds copies of `ai/runs/export/`: `murmur.onnx`, `gate.json` and `preprocess.json`; and of `ai/runs/lung_export/`: `lung.onnx` and `lung.json` (`python -m steth.lung export` in `ai/`). `segmenter.onnx` comes from `python -m steth.hr export`; `ecg.onnx` and `ecg.json` from `python -m steth.ecg export`.
- Gate offsets:
  - Files and samples use CirCor's offset.
  - Our stethoscope's offset is still TBD (`DEVICE_OFFSET` in `src/app.js`). Until it is set, the gate only reports for device recordings and rejects nothing.

## Run, test, deploy
- **Local:** serve this folder over HTTP, e.g. `python -m http.server 8765` here, then open http://localhost:8765.
- **Test:** `npm install`, then `npm test`. This runs the 20 golden clips from `ai/runs/export/golden` (build them with `python -m steth.export circor_ema@0,1,2 circor_final_ema` in `ai/`) and the 8 lung clips from `ai/runs/lung_export/golden` (`python -m steth.lung export`) and the 11 ECG records from `ai/runs/ecg_export/golden` (`python -m steth.ecg export`); the probabilities must match Python within 1e-4, and the heart rates within 1e-3 bpm. It also checks the result wording of each mode.
- **Deploy:** copy `index.html style.css manifest.webmanifest sw.js README.md src model samples icons` plus an empty `.nojekyll` into the repo `jasroopsachdeva/smart-stethoscope-demo` and push to `main`; GitHub Pages serves it. When files change, bump `CACHE` in `sw.js` so offline copies refresh.

## Credits
The heart samples come from the [CirCor DigiScope Phonocardiogram Dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (Oliveira et al., "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification", IEEE JBHI 2022), distributed by PhysioNet under the Open Data Commons Attribution License v1.0.

The Lung mode samples (`samples/lung_*.wav`) are clips from the test set of [HF_Lung_V1](https://gitlab.com/techsupportHF/HF_Lung_V1) (Hsu et al., "Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database: HF_Lung_V1", PLoS ONE 2021), by Heroic-Faith Medical Science Co. Ltd., licensed under CC BY 4.0, renamed: `lung_wheeze.wav` = `trunc_2019-08-08-10-37-20-L1_7.wav` (the test clip with the longest labelled continuous sounds and no crackles), `lung_clear.wav` = `steth_20190902_08_57_37.wav` (neither labelled; random).

The ECG mode samples (`samples/ecg_*.wav`) are records from the training set of the [PhysioNet/Computing in Cardiology Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) (Clifford et al., "AF Classification from a Short Single Lead ECG Recording: the PhysioNet/Computing in Cardiology Challenge 2017", CinC 2017), AliveCor recordings distributed by PhysioNet under the Open Data Commons Attribution License v1.0, written as 300 Hz WAV: `ecg_af.wav` = A01303 (labelled AF), `ecg_sinus.wav` = A02670 (labelled sinus rhythm); both from our test split, drawn at random among 30 s records.
