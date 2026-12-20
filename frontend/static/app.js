/**
 * SignSpeak AI - browser client.
 *
 * MediaPipe Tasks Vision (Google) finds 21 hand landmarks in the webcam feed.
 * The landmarks are posted to the Flask API, which normalises them exactly the
 * way the training data was normalised and runs the trained Random Forest.
 * A stability buffer turns a stream of predictions into committed letters.
 */

import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const WASM_PATH =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_ASSET =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const PREDICT_EVERY_MS = 120; // throttle API calls; detection still runs at full rate

const $ = (id) => document.getElementById(id);
const els = {
  video: $("video"), overlay: $("overlay"), stageMsg: $("stageMsg"),
  predLabel: $("predLabel"), predMeaning: $("predMeaning"),
  predConf: $("predConf"), predBar: $("predBar"), predSource: $("predSource"),
  modelBadge: $("modelBadge"), fpsBadge: $("fpsBadge"),
  sentence: $("sentence"), player: $("player"),
  btnStart: $("btnStart"), btnStop: $("btnStop"),
  btnSpeak: $("btnSpeak"), btnSpace: $("btnSpace"), btnBack: $("btnBack"),
  btnClear: $("btnClear"), btnCopy: $("btnCopy"),
  confThreshold: $("confThreshold"), confOut: $("confOut"),
  stability: $("stability"), stabOut: $("stabOut"),
  collectLabel: $("collectLabel"), collectCount: $("collectCount"),
  btnCollect: $("btnCollect"), btnSuggest: $("btnSuggest"), btnTrain: $("btnTrain"),
  collectBar: $("collectBar"), collectFill: $("collectFill"),
  collectMsg: $("collectMsg"), datasetTable: $("datasetTable"),
  guide: $("guide"), guideNote: $("guideNote"),
};

const state = {
  landmarker: null,
  running: false,
  lastVideoTime: -1,
  lastPredictAt: 0,
  inFlight: false,
  recent: [],            // stability buffer of committed-candidate labels
  lastCommitted: null,
  sentence: "",
  landmarks: null,       // most recent raw landmarks
  handedness: "Right",
  collecting: null,      // {label, target, got:[]}
  frames: 0,
  fpsAt: performance.now(),
};

/* ------------------------------------------------------------------ api */
async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).error ?? detail; } catch { /* non-JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

async function refreshStatus() {
  try {
    const health = await api("/api/health");
    if (health.model_trained) {
      els.modelBadge.textContent =
        `model: ${health.model_classes.length} classes`;
      els.modelBadge.className = "badge badge-ok";
    } else {
      els.modelBadge.textContent = "no model — using rules";
      els.modelBadge.className = "badge badge-warn";
    }
    renderDataset(health.dataset);
  } catch (err) {
    els.modelBadge.textContent = "API offline";
    els.modelBadge.className = "badge badge-err";
  }
}

function renderDataset(summary) {
  const counts = summary?.counts ?? {};
  const keys = Object.keys(counts);
  if (!keys.length) {
    els.datasetTable.innerHTML =
      `<div class="chip">dataset empty — record some samples</div>`;
    return;
  }
  els.datasetTable.innerHTML =
    `<div class="chip">total <b>${summary.total}</b></div>` +
    keys.map((k) => `<div class="chip">${k} <b>${counts[k]}</b></div>`).join("");
}

async function loadGuide() {
  try {
    const { sign_guide, trained } = await api("/api/labels");
    if (!sign_guide?.length) {
      els.guide.innerHTML = "";
      return;
    }

    const card = (s) =>
      `<div class="guide-item"><strong>${s.label}</strong><span>${s.meaning}</span></div>`;

    const groups = [
      ["Letters", sign_guide.filter((s) => s.kind === "letter")],
      ["Words", sign_guide.filter((s) => s.kind === "word")],
      ["Other", sign_guide.filter((s) => s.kind === "other")],
    ].filter(([, items]) => items.length);

    els.guide.innerHTML = groups
      .map(([name, items]) =>
        `<h3 class="guide-group">${name} <span>${items.length}</span></h3>` +
        `<div class="guide-grid">${items.map(card).join("")}</div>`)
      .join("");

    const total = sign_guide.length;
    els.guideNote.textContent = trained
      ? `All ${total} classes the trained model can recognise.`
      : `${total} signs the geometric fallback can recognise. Train a model to see its own classes here.`;
  } catch { /* the guide is cosmetic; a failure here must not stop the app */ }
}

/* ------------------------------------------------------------- detection */
async function initLandmarker() {
  els.stageMsg.textContent = "Loading the MediaPipe hand model…";
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  state.landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_ASSET, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.7,
    minTrackingConfidence: 0.5,
  });
}

async function start() {
  try {
    els.btnStart.disabled = true;
    if (!state.landmarker) await initLandmarker();

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();

    els.overlay.width = els.video.videoWidth || 640;
    els.overlay.height = els.video.videoHeight || 480;

    state.running = true;
    els.btnStop.disabled = false;
    els.stageMsg.hidden = true;
    requestAnimationFrame(loop);
  } catch (err) {
    els.stageMsg.hidden = false;
    els.stageMsg.innerHTML =
      `Could not start the camera.<br><small>${err.message}</small>`;
    els.btnStart.disabled = false;
  }
}

function stop() {
  state.running = false;
  const stream = els.video.srcObject;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  els.video.srcObject = null;
  els.btnStart.disabled = false;
  els.btnStop.disabled = true;
  els.stageMsg.hidden = false;
  els.stageMsg.textContent = "Camera stopped";
  setPrediction(null);
}

function loop() {
  if (!state.running) return;

  const now = performance.now();
  if (els.video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = els.video.currentTime;
    const result = state.landmarker.detectForVideo(els.video, now);
    draw(result);

    const hand = result.landmarks?.[0] ?? null;
    state.landmarks = hand;
    state.handedness = result.handedness?.[0]?.[0]?.categoryName ?? "Right";

    if (hand) {
      if (state.collecting) collectFrame(hand);
      if (now - state.lastPredictAt > PREDICT_EVERY_MS && !state.inFlight) {
        state.lastPredictAt = now;
        sendForPrediction(hand, state.handedness);
      }
    } else {
      state.recent = [];
      state.lastCommitted = null;   // hand removed -> same letter may repeat
      setPrediction(null);
    }
  }

  state.frames += 1;
  if (now - state.fpsAt > 1000) {
    els.fpsBadge.textContent = `${state.frames} FPS`;
    state.frames = 0;
    state.fpsAt = now;
  }
  requestAnimationFrame(loop);
}

function draw(result) {
  const ctx = els.overlay.getContext("2d");
  ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
  if (!result.landmarks?.length) return;

  const utils = new DrawingUtils(ctx);
  for (const landmarks of result.landmarks) {
    utils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
      color: "#38bdf8", lineWidth: 3,
    });
    utils.drawLandmarks(landmarks, { color: "#4ade80", radius: 4 });
  }
}

/* ------------------------------------------------------------ prediction */
async function sendForPrediction(landmarks, handedness) {
  state.inFlight = true;
  try {
    const result = await api("/api/predict", {
      method: "POST",
      body: JSON.stringify({ landmarks, handedness }),
    });
    setPrediction(result);
    considerCommit(result);
  } catch (err) {
    els.modelBadge.textContent = "API offline";
    els.modelBadge.className = "badge badge-err";
  } finally {
    state.inFlight = false;
  }
}

function setPrediction(result) {
  if (!result || !result.label) {
    els.predLabel.textContent = "—";
    els.predMeaning.textContent = "";
    els.predConf.textContent = "0%";
    els.predBar.style.width = "0%";
    els.predSource.textContent = result?.source ?? "—";
    return;
  }
  els.predLabel.textContent = result.display || result.label;
  els.predMeaning.textContent = result.meaning || "";
  els.predConf.textContent = `${Math.round(result.confidence * 100)}%`;
  els.predBar.style.width = `${result.confidence * 100}%`;
  els.predSource.textContent = result.source;
}

/**
 * Commit a letter only once it has been predicted consistently for N frames.
 * This is what stops a single noisy frame from writing a wrong character.
 */
function considerCommit(result) {
  const threshold = parseFloat(els.confThreshold.value);
  const needed = parseInt(els.stability.value, 10);

  if (!result.label || result.confidence < threshold) {
    state.recent = [];
    return;
  }

  state.recent.push(result.label);
  if (state.recent.length > needed) state.recent.shift();
  if (state.recent.length < needed) return;
  if (new Set(state.recent).size !== 1) return;

  const stable = state.recent[0];
  if (stable === state.lastCommitted) return;

  commit(stable, result.display);
  state.lastCommitted = stable;
  state.recent = [];
}

function commit(label, display) {
  if (label === "space") {
    state.sentence += " ";
  } else if (label === "del") {
    state.sentence = state.sentence.slice(0, -1);
  } else if (label.length === 1) {
    state.sentence += label.toUpperCase();     // alphabet signs
  } else {
    state.sentence += (state.sentence.endsWith(" ") || !state.sentence ? "" : " ")
      + (display || label) + " ";              // word signs
  }
  els.sentence.textContent = state.sentence;
}

/* ------------------------------------------------------------ collection */
function collectFrame(landmarks) {
  const job = state.collecting;
  job.got.push({ landmarks, handedness: state.handedness });
  const pct = (job.got.length / job.target) * 100;
  els.collectFill.style.width = `${pct}%`;
  els.collectMsg.textContent =
    `Recording "${job.label}" — ${job.got.length}/${job.target}`;

  if (job.got.length >= job.target) finishCollection();
}

async function finishCollection() {
  const job = state.collecting;
  state.collecting = null;
  els.btnCollect.disabled = false;
  els.collectMsg.textContent = `Saving ${job.got.length} samples…`;

  try {
    const result = await api("/api/dataset", {
      method: "POST",
      body: JSON.stringify({ label: job.label, samples: job.got }),
    });
    els.collectMsg.textContent =
      `Saved ${result.saved} samples for "${job.label}". Retrain to use them.`;
    els.collectMsg.className = "msg ok";
    renderDataset(result.dataset);
  } catch (err) {
    els.collectMsg.textContent = `Save failed: ${err.message}`;
    els.collectMsg.className = "msg err";
  } finally {
    els.collectBar.hidden = true;
    els.collectFill.style.width = "0%";
  }
}

/* ---------------------------------------------------------------- events */
els.btnStart.addEventListener("click", start);
els.btnStop.addEventListener("click", stop);

els.confThreshold.addEventListener("input", () => {
  els.confOut.value = parseFloat(els.confThreshold.value).toFixed(2);
});
els.stability.addEventListener("input", () => {
  els.stabOut.value = els.stability.value;
});

els.btnSpace.addEventListener("click", () => { state.sentence += " "; els.sentence.textContent = state.sentence; });
els.btnBack.addEventListener("click", () => {
  state.sentence = state.sentence.slice(0, -1);
  els.sentence.textContent = state.sentence;
});
els.btnClear.addEventListener("click", () => {
  state.sentence = "";
  state.lastCommitted = null;
  els.sentence.textContent = "";
});
els.btnCopy.addEventListener("click", async () => {
  if (!state.sentence) return;
  await navigator.clipboard.writeText(state.sentence.trim());
  els.btnCopy.textContent = "Copied";
  setTimeout(() => (els.btnCopy.textContent = "Copy"), 1200);
});

els.btnSpeak.addEventListener("click", async () => {
  const text = state.sentence.trim();
  if (!text) return;
  els.btnSpeak.disabled = true;
  try {
    const res = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error((await res.json()).error ?? res.statusText);
    els.player.src = URL.createObjectURL(await res.blob());
    await els.player.play();
  } catch (err) {
    // Fall back to the browser's own speech synthesis if gTTS is unavailable.
    if ("speechSynthesis" in window) {
      speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    } else {
      els.collectMsg.textContent = `Speech failed: ${err.message}`;
      els.collectMsg.className = "msg err";
    }
  } finally {
    els.btnSpeak.disabled = false;
  }
});

els.btnSuggest.addEventListener("click", async () => {
  if (!state.landmarks) {
    els.collectMsg.textContent = "Show a hand to the camera first.";
    els.collectMsg.className = "msg err";
    return;
  }
  try {
    const result = await api("/api/predict", {
      method: "POST",
      body: JSON.stringify({ landmarks: state.landmarks, handedness: state.handedness }),
    });
    if (result.label) {
      els.collectLabel.value = result.label;
      els.collectMsg.textContent = `Suggested "${result.label}" (${result.source}). Edit it if that is wrong.`;
      els.collectMsg.className = "msg";
    }
  } catch { /* ignore */ }
});

els.btnCollect.addEventListener("click", () => {
  const label = els.collectLabel.value.trim();
  const target = parseInt(els.collectCount.value, 10);

  if (!label) {
    els.collectMsg.textContent = "Enter a label first.";
    els.collectMsg.className = "msg err";
    return;
  }
  if (!state.running) {
    els.collectMsg.textContent = "Start the camera first.";
    els.collectMsg.className = "msg err";
    return;
  }

  els.collectMsg.textContent = "Hold the sign steady — starting in 3 seconds…";
  els.collectMsg.className = "msg";
  els.btnCollect.disabled = true;

  setTimeout(() => {
    state.collecting = { label, target, got: [] };
    els.collectBar.hidden = false;
  }, 3000);
});

els.btnTrain.addEventListener("click", async () => {
  els.btnTrain.disabled = true;
  els.collectMsg.textContent = "Training…";
  els.collectMsg.className = "msg";
  try {
    const metrics = await api("/api/train", { method: "POST", body: "{}" });
    const cv = metrics.cv_mean_accuracy
      ? `, ${(metrics.cv_mean_accuracy * 100).toFixed(1)}% cross-validated`
      : "";
    els.collectMsg.textContent =
      `Trained on ${metrics.samples} samples across ${metrics.classes.length} signs — `
      + `${(metrics.test_accuracy * 100).toFixed(1)}% test accuracy${cv}.`;
    els.collectMsg.className = "msg ok";
    await refreshStatus();
  } catch (err) {
    els.collectMsg.textContent = `Training failed: ${err.message}`;
    els.collectMsg.className = "msg err";
  } finally {
    els.btnTrain.disabled = false;
  }
});

/* ------------------------------------------------------------------ boot */
refreshStatus();
loadGuide();
