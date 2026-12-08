/**
 * TeachLens – train an image classifier in the browser.
 *
 * How it works (transfer learning):
 *   1. A pre-trained MobileNet turns every webcam frame into a feature tensor
 *      (an "embedding" that already describes shapes, edges and textures).
 *   2. You record example frames for each class; we store their embeddings.
 *   3. A small neural network (the "head") is trained on those embeddings
 *      to tell your classes apart. This takes seconds instead of hours.
 *   4. For live prediction, each frame goes MobileNet -> head -> probabilities.
 */

// ---------------------------------------------------------------- config
const BASE_MODEL_URL =
  "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json";
const FEATURE_LAYER = "conv_pw_13_relu"; // last conv layer of MobileNet
const IMG_SIZE = 224;
const MIN_SAMPLES = 10;          // per class, before training is allowed
const RECORD_INTERVAL_MS = 90;   // ~11 frames per second while holding "record"
const MAX_CLASSES = 8;
const COLORS = ["#e8710a", "#1a73e8", "#188038", "#d93025", "#9334e6", "#00897b", "#c48a00", "#e52592"];

// ---------------------------------------------------------------- state
const state = {
  featureExtractor: null, // truncated MobileNet
  head: null,             // trained classifier
  classes: [],            // {id, name, color, embeddings: tf.Tensor[], el}
  nextId: 1,
  camOn: false,
  testImageMode: false,
  training: false,
  trainedClassCount: 0,   // classes the current head was trained on
  dirty: true,            // data changed since last training
};

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), statusText: $("statusText"),
  classList: $("classList"), addClassBtn: $("addClassBtn"), template: $("classTemplate"),
  trainBtn: $("trainBtn"), progressBar: $("progressBar"), trainInfo: $("trainInfo"),
  epochs: $("epochs"), batchSize: $("batchSize"), learningRate: $("learningRate"),
  statSamples: $("statSamples"), statAcc: $("statAcc"), statTime: $("statTime"),
  video: $("webcam"), camBtn: $("camBtn"), camPlaceholder: $("camPlaceholder"),
  testImage: $("testImage"), testUpload: $("testUpload"), backToCamBtn: $("backToCamBtn"),
  topLabel: $("topLabel"), outputBars: $("outputBars"), exportBtn: $("exportBtn"),
};

// ---------------------------------------------------------------- status bar
function setStatus(text, kind = "loading") {
  els.statusText.textContent = text;
  els.status.className = `status ${kind}`;
}

// ---------------------------------------------------------------- model loading
async function loadFeatureExtractor() {
  const mobilenet = await tf.loadLayersModel(BASE_MODEL_URL);
  const layer = mobilenet.getLayer(FEATURE_LAYER);
  state.featureExtractor = tf.model({ inputs: mobilenet.inputs, outputs: layer.output });
  // Warm-up run so the first real prediction is fast
  tf.tidy(() => state.featureExtractor.predict(tf.zeros([1, IMG_SIZE, IMG_SIZE, 3])));
}

// ---------------------------------------------------------------- image -> tensor
/**
 * Convert a video/img element into a normalised 1x224x224x3 tensor.
 * Takes the centre square (like the preview) and scales pixels to [-1, 1].
 */
function toInputTensor(source) {
  return tf.tidy(() => {
    const img = tf.browser.fromPixels(source);
    const [h, w] = img.shape;
    const size = Math.min(h, w);
    const top = Math.floor((h - size) / 2), left = Math.floor((w - size) / 2);
    const square = img.slice([top, left, 0], [size, size, 3]);
    const resized = tf.image.resizeBilinear(square, [IMG_SIZE, IMG_SIZE]);
    return resized.toFloat().div(127.5).sub(1).expandDims(0);
  });
}

/** MobileNet embedding for one frame (caller owns the returned tensor). */
function embed(source) {
  return tf.tidy(() => state.featureExtractor.predict(toInputTensor(source)));
}

/** Small square thumbnail (data URL) for the class card. */
function thumbnail(source, mirror) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const w = source.videoWidth || source.naturalWidth, h = source.videoHeight || source.naturalHeight;
  const s = Math.min(w, h);
  if (mirror) { g.translate(64, 0); g.scale(-1, 1); }
  g.drawImage(source, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 64, 64);
  return c.toDataURL("image/jpeg", 0.7);
}

// ---------------------------------------------------------------- classes UI
function addClass(name) {
  if (state.classes.length >= MAX_CLASSES) return;
  const id = state.nextId++;
  const color = COLORS[(id - 1) % COLORS.length];
  const el = els.template.content.firstElementChild.cloneNode(true);
  el.style.setProperty("--color", color);
  const cls = { id, name: name || `Class ${id}`, color, embeddings: [], el };

  const nameInput = el.querySelector(".class-name");
  nameInput.value = cls.name;
  nameInput.addEventListener("input", () => { cls.name = nameInput.value.trim() || `Class ${id}`; renderBars(); });

  el.querySelector(".remove").addEventListener("click", () => removeClass(cls));
  el.querySelector(".clear").addEventListener("click", () => clearSamples(cls));
  el.querySelector(".upload").addEventListener("change", (e) => uploadSamples(cls, e.target.files));
  setupRecordButton(cls, el.querySelector(".record-btn"));

  state.classes.push(cls);
  els.classList.appendChild(el);
  markDirty();
}

function removeClass(cls) {
  if (state.classes.length <= 2) {
    alertInline(cls, "You need at least 2 classes.");
    return;
  }
  cls.embeddings.forEach((t) => t.dispose());
  cls.el.remove();
  state.classes = state.classes.filter((c) => c !== cls);
  // The old model's outputs no longer match the classes, so drop it
  if (state.head) {
    state.head.dispose();
    state.head = null;
    els.outputBars.innerHTML = '<p class="muted small">Classes changed – train again.</p>';
    els.topLabel.hidden = true;
    els.exportBtn.disabled = true;
  }
  markDirty();
}

function clearSamples(cls) {
  cls.embeddings.forEach((t) => t.dispose());
  cls.embeddings = [];
  cls.el.querySelector(".thumbs").innerHTML = "";
  markDirty();
}

function alertInline(cls, msg) {
  const p = cls.el.querySelector(".count");
  p.textContent = msg;
  clearTimeout(cls.alertTimer);
  cls.alertTimer = setTimeout(() => {
    p.innerHTML = "<b>0</b> image samples";
    updateCounts();
  }, 1800);
}

function addSample(cls, source, mirror) {
  if (!state.featureExtractor) {
    alertInline(cls, "AI model still loading – wait for \"AI ready\".");
    return;
  }
  cls.embeddings.push(embed(source));
  const img = document.createElement("img");
  img.src = thumbnail(source, mirror);
  const thumbs = cls.el.querySelector(".thumbs");
  thumbs.prepend(img);
  markDirty();
}

/** Hold the button to capture frames continuously (mouse, touch or keyboard). */
function setupRecordButton(cls, btn) {
  let timer = null;
  const start = (e) => {
    e.preventDefault();
    if (btn.disabled || timer) return;
    btn.classList.add("recording");
    btn.textContent = "● Recording…";
    addSample(cls, els.video, true);
    timer = setInterval(() => addSample(cls, els.video, true), RECORD_INTERVAL_MS);
  };
  const stop = () => {
    if (!timer) return;
    clearInterval(timer); timer = null;
    btn.classList.remove("recording");
    btn.textContent = "● Hold to record";
  };
  btn.addEventListener("contextmenu", (e) => e.preventDefault()); // no long-press menu on phones
  btn.addEventListener("pointerdown", start);
  btn.addEventListener("pointerup", stop);
  btn.addEventListener("pointerleave", stop);
  btn.addEventListener("keydown", (e) => (e.key === " " || e.key === "Enter") && start(e));
  btn.addEventListener("keyup", stop);
}

async function uploadSamples(cls, files) {
  for (const file of files) {
    const img = await loadImage(URL.createObjectURL(file));
    addSample(cls, img, false);
    URL.revokeObjectURL(img.src);
    await tf.nextFrame();
  }
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

// ---------------------------------------------------------------- bookkeeping
function totalSamples() {
  return state.classes.reduce((n, c) => n + c.embeddings.length, 0);
}

function updateCounts() {
  for (const c of state.classes) c.el.querySelector(".count b").textContent = c.embeddings.length;
  els.statSamples.textContent = totalSamples();
}

function markDirty() {
  state.dirty = true;
  updateCounts();
  updateTrainButton();
}

/** Returns why training can't start yet, or "" if it can. */
function trainBlocker() {
  if (state.loadFailed) return "The AI model could not load. Check your internet connection and reload the page.";
  if (!state.featureExtractor) return "Wait for the green \"AI ready\" badge at the top first.";
  const short = state.classes.filter((c) => c.embeddings.length < MIN_SAMPLES);
  if (short.length) {
    const list = short.map((c) => `${c.name} (${c.embeddings.length}/${MIN_SAMPLES})`).join(", ");
    const tip = state.camOn ? "Hold the record button longer." : "Turn on the webcam first, then hold the record button.";
    return `Add at least ${MIN_SAMPLES} samples to: ${list}. ${tip}`;
  }
  return "";
}

function updateTrainButton() {
  // The button stays clickable so a tap always explains what is missing
  els.trainBtn.disabled = state.training;
  if (state.training) return;
  const blocker = trainBlocker();
  els.trainBtn.classList.toggle("not-ready", !!blocker);
  els.trainInfo.classList.remove("warn");
  if (blocker) {
    els.trainInfo.textContent = blocker;
  } else if (state.head && state.dirty) {
    els.trainInfo.textContent = "Data changed – train again to update the model.";
  } else if (state.head) {
    els.trainInfo.textContent = "Model trained ✓  Try it in the preview.";
  } else {
    els.trainInfo.textContent = "Ready to train!";
  }
}

function onTrainClick() {
  const blocker = trainBlocker();
  if (blocker) {
    els.trainInfo.textContent = blocker;
    els.trainInfo.classList.remove("warn");
    void els.trainInfo.offsetWidth; // restart the shake animation
    els.trainInfo.classList.add("warn");
    return;
  }
  train().catch((err) => {
    console.error(err);
    state.training = false;
    els.trainBtn.textContent = "Train model";
    updateTrainButton();
    els.trainInfo.textContent = `Training failed: ${err.message}. Try fewer epochs or reload the page.`;
    els.trainInfo.classList.add("warn");
  });
}

// ---------------------------------------------------------------- training
async function train() {
  state.training = true;
  els.trainBtn.disabled = true;
  els.trainBtn.textContent = "Training…";
  els.progressBar.classList.remove("done");

  const epochs = Math.max(5, Math.min(300, parseInt(els.epochs.value, 10) || 50));
  const batchSize = parseInt(els.batchSize.value, 10);
  const learningRate = parseFloat(els.learningRate.value);
  const numClasses = state.classes.length;
  TrainingChart.reset(epochs);

  // Build the dataset: X = embeddings, y = one-hot class labels, shuffled
  const samples = [];
  state.classes.forEach((c, label) => c.embeddings.forEach((t) => samples.push([t, label])));
  tf.util.shuffle(samples);
  const xs = tf.concat(samples.map((s) => s[0]));
  const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(samples.map((s) => s[1]), "int32"), numClasses));
  const useValidation = samples.length >= 40;

  // The trainable "head": flatten -> dense(100, relu) -> dense(numClasses, softmax)
  if (state.head) state.head.dispose();
  const head = tf.sequential({
    layers: [
      tf.layers.flatten({ inputShape: state.featureExtractor.outputs[0].shape.slice(1) }),
      tf.layers.dense({ units: 100, activation: "relu", kernelInitializer: "varianceScaling" }),
      tf.layers.dropout({ rate: 0.2 }),
      tf.layers.dense({ units: numClasses, activation: "softmax" }),
    ],
  });
  head.compile({ optimizer: tf.train.adam(learningRate), loss: "categoricalCrossentropy", metrics: ["accuracy"] });

  const t0 = performance.now();
  let last = {};
  await head.fit(xs, ys, {
    epochs, batchSize, shuffle: true,
    validationSplit: useValidation ? 0.15 : 0,
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        last = logs;
        TrainingChart.push(logs);
        els.progressBar.style.width = `${((epoch + 1) / epochs) * 100}%`;
        els.trainInfo.textContent = `Epoch ${epoch + 1}/${epochs} · loss ${logs.loss.toFixed(3)}`;
        await tf.nextFrame(); // keep the page (and the animation) responsive
      },
    },
  });
  xs.dispose(); ys.dispose();

  const acc = last.val_acc ?? last.val_accuracy ?? last.acc ?? last.accuracy;
  els.statAcc.textContent = acc !== undefined ? `${Math.round(acc * 100)}%` : "–";
  els.statTime.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
  els.progressBar.classList.add("done");

  state.head = head;
  state.trainedClassCount = numClasses;
  state.dirty = false;
  state.training = false;
  els.trainBtn.textContent = "Train model";
  els.exportBtn.disabled = false;
  updateTrainButton();
  renderBars();
}

// ---------------------------------------------------------------- prediction
function renderBars() {
  if (!state.head) return;
  els.outputBars.innerHTML = "";
  state.classes.slice(0, state.trainedClassCount).forEach((c) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.style.setProperty("--color", c.color);
    row.innerHTML = `<div class="name"></div>
      <div class="bar-track"><div class="bar-fill"></div><span>0%</span></div>`;
    row.querySelector(".name").textContent = c.name;
    els.outputBars.appendChild(row);
  });
}

async function predict(source) {
  const probs = tf.tidy(() => state.head.predict(state.featureExtractor.predict(toInputTensor(source))));
  const data = await probs.data();
  probs.dispose();
  return Array.from(data);
}

function showProbabilities(p) {
  const rows = els.outputBars.querySelectorAll(".bar-row");
  let best = 0;
  p.forEach((v, i) => {
    if (v > p[best]) best = i;
    if (!rows[i]) return;
    rows[i].querySelector(".bar-fill").style.width = `${(v * 100).toFixed(1)}%`;
    rows[i].querySelector("span").textContent = `${Math.round(v * 100)}%`;
  });
  const cls = state.classes[best];
  if (cls) {
    els.topLabel.hidden = false;
    els.topLabel.textContent = `${cls.name} · ${Math.round(p[best] * 100)}%`;
    els.topLabel.style.setProperty("--color", cls.color);
  }
}

/** Runs every animation frame: webcam -> MobileNet -> head -> bars. */
async function loop() {
  if (state.head && state.camOn && !state.testImageMode && !state.training && els.video.readyState >= 2) {
    showProbabilities(await predict(els.video));
  }
  requestAnimationFrame(loop);
}

async function testWithImage(file) {
  if (!file) return;
  els.testImage.src = URL.createObjectURL(file);
  await els.testImage.decode();
  state.testImageMode = true;
  els.testImage.hidden = false;
  els.video.hidden = true;
  els.camPlaceholder.hidden = true;
  els.backToCamBtn.hidden = false;
  if (state.head) showProbabilities(await predict(els.testImage));
}

function backToWebcam() {
  state.testImageMode = false;
  els.testImage.hidden = true;
  els.video.hidden = false;
  els.camPlaceholder.hidden = state.camOn;
  els.backToCamBtn.hidden = true;
  els.testUpload.value = "";
}

// ---------------------------------------------------------------- webcam
/** Explain a camera error in plain words, with how to fix it. */
function cameraErrorText(err) {
  const inApp = !location.protocol.startsWith("http") || /wv|TeachLens/i.test(navigator.userAgent);
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return inApp
        ? "Camera permission is off. Open phone Settings → Apps → TeachLens → Permissions → Camera → Allow, then reopen the app."
        : "Camera permission is blocked. Tap the lock icon next to the web address → Permissions/Site settings → Camera → Allow, then reload the page.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found on this device. You can still use Upload to add images.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is being used by another app (Zoom, WhatsApp, Camera…). Close that app and try again.";
    default:
      return `Could not start the camera (${(err && (err.name || err.message)) || "unknown error"}). Reload the page and try again.`;
  }
}

async function startWebcam() {
  const msg = els.camPlaceholder.querySelector("p");

  // Browsers only allow the camera on secure pages (https:// or localhost)
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    msg.textContent = "The camera only works on a secure page. Open the https:// link (or http://localhost), " +
      "not the index.html file directly or inside a file preview.";
    return;
  }

  els.camBtn.disabled = true;
  msg.textContent = "Starting camera… allow access if asked.";

  // Try the preferred settings first, then the simplest request as a fallback
  const attempts = [
    { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false },
  ];
  let stream = null, lastErr = null;
  for (const constraints of attempts) {
    try {
      stream = await navigator.mediaDevices.getUserMedia(constraints);
      break;
    } catch (err) {
      lastErr = err;
      console.error("getUserMedia failed:", err);
      if (err.name === "NotAllowedError" || err.name === "SecurityError") break; // retrying won't help
    }
  }

  if (!stream) {
    msg.textContent = cameraErrorText(lastErr);
    els.camBtn.disabled = false;
    els.camBtn.textContent = "Try again";
    return;
  }

  els.video.srcObject = stream;
  try {
    await els.video.play();
  } catch (err) {
    console.warn("video.play() was blocked, waiting for metadata", err);
    await new Promise((r) => (els.video.onloadedmetadata = r));
    await els.video.play().catch(() => {});
  }

  state.camOn = true;
  els.camPlaceholder.hidden = true;
  els.camBtn.disabled = false;
  enableRecordButtons();
  // Class cards added later also need enabled buttons
  new MutationObserver(enableRecordButtons).observe(els.classList, { childList: true });

  // If the camera is unplugged or taken by another app, say so
  stream.getVideoTracks()[0].addEventListener("ended", () => {
    state.camOn = false;
    els.camPlaceholder.hidden = false;
    msg.textContent = "The camera stopped. Tap the button to turn it on again.";
    els.camBtn.textContent = "Turn on webcam";
    document.querySelectorAll(".record-btn").forEach((b) => (b.disabled = true));
  });
}

function enableRecordButtons() {
  if (state.camOn) document.querySelectorAll(".record-btn").forEach((b) => (b.disabled = false));
}

// ---------------------------------------------------------------- export
async function exportModel() {
  await state.head.save("downloads://teachlens-model");
  const meta = {
    labels: state.classes.slice(0, state.trainedClassCount).map((c) => c.name),
    baseModel: BASE_MODEL_URL,
    featureLayer: FEATURE_LAYER,
    imageSize: IMG_SIZE,
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(meta, null, 2)], { type: "application/json" }));
  a.download = "teachlens-metadata.json";
  a.click();
}

// ---------------------------------------------------------------- start up
async function main() {
  TrainingChart.init($("chart"));
  addClass("Class 1");
  addClass("Class 2");

  els.addClassBtn.addEventListener("click", () => addClass());
  els.trainBtn.addEventListener("click", onTrainClick);
  els.camBtn.addEventListener("click", startWebcam);
  els.testUpload.addEventListener("change", (e) => testWithImage(e.target.files[0]));
  els.backToCamBtn.addEventListener("click", backToWebcam);
  els.exportBtn.addEventListener("click", exportModel);

  try {
    await tf.ready();
    await loadFeatureExtractor();
    setStatus(`AI ready · ${tf.getBackend().toUpperCase()} backend`, "ready");
  } catch (err) {
    console.error(err);
    state.loadFailed = true;
    setStatus("Could not load the AI model – check your internet connection", "error");
  }
  updateTrainButton();
  loop();
}

main();

// Installable app (PWA): register the service worker when served over http(s)
if ("serviceWorker" in navigator && location.protocol.startsWith("http")) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
