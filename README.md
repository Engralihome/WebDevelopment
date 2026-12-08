# TeachLens – Train an AI in Your Browser

TeachLens is a web-based simulation of **Google's Teachable Machine**, built from scratch.
You teach an image classifier with your webcam, watch the neural network train live,
and see real-time predictions — all inside the browser, with no server and no installation.

![TeachLens screenshot](docs/screenshot.png)

> **Live demo:** `https://<your-username>.github.io/teachlens/` (see [Deploy](#deploy-to-github-pages))
> **Android app:** download `TeachLens.apk` from this repo's **Releases** page (see [Android app](#android-app-apk))

---

## Features

| Step | Feature |
|------|---------|
| **1. Collect data** | Add up to 8 classes, rename them, **hold to record** webcam frames (~11 per second), upload images, clear samples, live thumbnail grid and sample counts |
| **2. Train** | One-click training, adjustable **epochs, batch size and learning rate**, animated progress bar, **live loss / accuracy / validation-accuracy chart**, final accuracy and training time |
| **3. Preview** | **Real-time webcam prediction** with animated confidence bars and a top-label badge, test with an uploaded image, **export the trained model** (TensorFlow.js format + labels) |

Privacy: images are processed locally in the browser and are never uploaded.

---

## How it works (transfer learning)

```
webcam frame ──► MobileNet (pre-trained, frozen) ──► 7×7×256 features ──► small neural network ──► class probabilities
   224×224×3        "what shapes/edges are here?"                         (trained by you, in seconds)
```

1. **Feature extraction** – A pre-trained **MobileNet v1** (trained on ImageNet) is cut at its
   last convolution layer (`conv_pw_13_relu`). Every frame becomes a 7×7×256 feature tensor.
2. **Data collection** – When you hold *record*, each frame's features are stored with its class label.
3. **Training** – A small "head" network learns to separate your classes:
   `Flatten → Dense(100, ReLU) → Dropout(0.2) → Dense(N, Softmax)`,
   trained with the **Adam** optimizer and **categorical cross-entropy** loss.
   15% of the data is held out for validation when there are 40+ samples.
4. **Inference** – Every animation frame: webcam → MobileNet → head → probabilities → bars.

Because only the small head is trained, training takes seconds instead of hours, and works
with as few as 10 images per class.

---

## Tech stack

- **HTML, CSS, JavaScript** (no framework, no build step)
- **[TensorFlow.js](https://www.tensorflow.org/js)** 4.22 – neural networks in the browser (WebGL accelerated)
- **MobileNet v1 0.25** – pre-trained image model (loaded from Google's public TF.js model storage)
- **Canvas API** – custom live training chart
- **MediaDevices API** – webcam access
- **Capacitor 7** – packages the web app as an Android APK
- **GitHub Actions** – builds the APK automatically

---

## Project structure

```
teachlens/
├── index.html          # Page layout: Collect data → Train → Preview
├── css/
│   └── style.css       # Styles and animations
├── js/
│   ├── app.js          # Webcam, data collection, model, training, prediction, export
│   └── chart.js        # Live loss/accuracy chart (Canvas, no library)
├── icons/              # App icons (PWA + Android)
├── assets/             # Source images for Android icon and splash screen
├── scripts/
│   ├── copy-web.js     # Copies web files into www/ for the Android build
│   └── patch-android.js# Adds camera permission to the Android project
├── .github/workflows/
│   └── build-apk.yml   # GitHub Actions: builds the APK automatically
├── manifest.webmanifest# Makes the site installable (PWA)
├── sw.js               # Service worker (offline cache, installable)
├── capacitor.config.json
├── package.json
├── docs/               # Screenshots
├── .nojekyll           # Tells GitHub Pages to serve files as-is
├── LICENSE
└── README.md
```

---

## Setup and run locally

You need a modern browser (Chrome, Edge or Firefox) and an internet connection
(to load TensorFlow.js and MobileNet the first time).

The webcam only works on `https://` or `http://localhost`, so serve the folder with a local server
instead of double-clicking `index.html`:

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/teachlens.git
cd teachlens

# 2. Start a local server (pick one)
python -m http.server 8000        # Python 3
# or
npx serve .                       # Node.js

# 3. Open in your browser
http://localhost:8000
```

In VS Code you can also use the **Live Server** extension → *Open with Live Server*.

---

## How to use

1. Wait for the green **"AI ready"** badge (top right).
2. Click **Turn on webcam** and allow camera access.
3. Rename **Class 1** and **Class 2** (e.g. *Thumbs up* / *Thumbs down*).
4. For each class, **hold "Hold to record"** while showing that object or gesture (aim for 30–100 samples).
5. Click **Train model** and watch the loss fall and accuracy rise.
6. Show different gestures to the camera – the confidence bars update live.
7. Optional: **Test with an image**, add more classes, change settings under **Advanced**, or **Export model**.

**Tips:** record each class from several angles and distances, and keep the background similar
across classes so the model learns the object rather than the room.

---

## Deploy to GitHub Pages

1. Push this folder to a **public** GitHub repository.
2. Go to **Settings → Pages**.
3. Under *Build and deployment*, choose **Deploy from a branch**, branch **main**, folder **/ (root)**, then **Save**.
4. After about a minute the site is live at `https://<your-username>.github.io/<repo-name>/`.

---

## Android app (APK)

TeachLens also runs as an Android app, using [Capacitor](https://capacitorjs.com/) to wrap the
same web code in a native app with camera permission.

### Option A – automatic build on GitHub (no Android Studio needed)

The workflow in `.github/workflows/build-apk.yml` builds the APK on GitHub's servers every
time you push to `main`:

1. Push the repo to GitHub.
2. Open the **Actions** tab and wait for **Build Android APK** to turn green (about 5 minutes).
3. Open **Releases** (right side of the repo page) and download **TeachLens.apk**.
4. On your phone, open the APK and allow *Install unknown apps* when asked.
5. Open TeachLens and allow camera access.

### Option B – build on your own computer

Requires Node.js 20+, JDK 21 and Android Studio (Android SDK 35).

```bash
npm install
npm run android:add        # creates android/ and adds camera permission
npx cap open android       # opens Android Studio → Build → Build APK(s)
```

After changing the web code, run `npm run android:sync`.

### Option C – install from the browser (PWA)

Open the GitHub Pages site in Chrome on Android → menu ⋮ → **Add to Home screen / Install app**.
It opens full-screen like a native app.

| Desktop | Phone |
|---|---|
| ![desktop](docs/screenshot.png) | ![mobile](docs/screenshot-mobile.png) |

The app needs an internet connection on first launch to download the AI model.

---

## Using an exported model

**Export model** downloads `teachlens-model.json`, `teachlens-model.weights.bin` and
`teachlens-metadata.json`. To use them in another web page:

```js
const base = await tf.loadLayersModel(META.baseModel);
const extractor = tf.model({ inputs: base.inputs, outputs: base.getLayer(META.featureLayer).output });
const head = await tf.loadLayersModel("teachlens-model.json");
const probs = head.predict(extractor.predict(imageTensor)); // imageTensor: 1×224×224×3 scaled to [-1, 1]
```

---

## Limitations and future work

- The webcam feed is classified as a whole image (no object localisation).
- The data lives in memory only, so it is lost on refresh. Saving or loading datasets is planned.
- Possible extensions: audio and pose classes, a confusion matrix, and data augmentation.

---

## Credits

- Inspired by [Teachable Machine](https://teachablemachine.withgoogle.com/) by Google Creative Lab.
  This project is an independent educational re-implementation and shares no code with it.
- MobileNet: Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*, 2017.
- Built with [TensorFlow.js](https://www.tensorflow.org/js).

**Author:** Ali Afzal (MSCS26005) · License: MIT
