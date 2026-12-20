# SignSpeak AI — Sign Language Recognition

Real-time recognition of hand signs from a webcam, built as a single project
from two earlier prototypes:

- a **Python/MediaPipe/Random Forest** pipeline that trained a real model but
  only ran in a desktop OpenCV window, and
- a **React web app** that had a good browser UI but classified signs with
  hand-written `if/else` geometry rules and no model at all.

SignSpeak AI keeps the trained model from the first and the browser experience
of the second, and connects them with a REST API. The browser finds the hand
landmarks, the server runs the machine learning, and a Streamlit dashboard
manages the dataset and training.

---

## Architecture

```
         ┌──────────────────────────────┐
         │  Browser (frontend/)         │
         │  MediaPipe Tasks Vision      │  ← Google library, runs on-device
         │  21 hand landmarks @ ~30 FPS │
         └───────────────┬──────────────┘
                         │  POST /api/predict   {landmarks, handedness}
                         ▼
         ┌──────────────────────────────┐
         │  Flask REST API (backend/)   │
         │  normalise → 42 features     │
         │  Random Forest .predict_proba│
         │  rule classifier as fallback │
         └──────┬────────────────┬──────┘
                │                │
       model/sign_model.pkl   data/landmarks.csv
                │                │
         ┌──────┴────────────────┴──────┐
         │  Streamlit dashboard         │   ml/collect_data.py
         │  explore · train · evaluate  │   ml/train_model.py
         └──────────────────────────────┘
```

Every component normalises landmarks through the same `landmark_utils.py`, so
samples collected in the browser, from the desktop collector or inspected in the
dashboard are interchangeable.

## Screenshots
<img width="1365" height="631" alt="image" src="https://github.com/user-attachments/assets/6ed071b3-b05c-48c0-bd08-c2c0303a1722" />
<img width="1357" height="632" alt="image" src="https://github.com/user-attachments/assets/519f9fc1-8346-4dfc-aff5-73ee6a580cda" />
<img width="788" height="582" alt="image" src="https://github.com/user-attachments/assets/e2ad527e-fa75-4450-b16d-78cf2fdece11" />
<img width="1038" height="543" alt="image" src="https://github.com/user-attachments/assets/cb9e7fd6-b3f1-466d-b3ef-dc260e9bf447" />

### Why landmarks instead of images

The model classifies hand *geometry*, not pixels. MediaPipe supplies 21 joint
coordinates; normalising them removes position, scale and handedness:

1. take the 21 `(x, y)` positions,
2. mirror left hands into the same feature space,
3. translate so the wrist is the origin — position in frame stops mattering,
4. divide by the largest joint distance — camera distance stops mattering.

That yields a 42-number vector. A Random Forest on those features trains in
seconds from a few hundred samples per sign and predicts in under a millisecond
on CPU, which is what makes real-time recognition work without a GPU.

---

## Technologies

| Area | What is used |
|---|---|
| AI / ML | scikit-learn Random Forest, stratified split, 5-fold cross-validation, confusion matrix, feature importances |
| Dataset | `data/landmarks.csv`, built by the browser, the desktop collector, or both |
| Backend / API | Flask REST API — 10 endpoints, JSON in and out |
| Frontend | HTML/CSS/JS single page, webcam capture, canvas skeleton overlay, no build step |
| Dashboard | Streamlit — dataset explorer, one-click training, evaluation, single-sample tester |
| Google libraries | MediaPipe Tasks Vision (browser), MediaPipe Hands (desktop), gTTS for speech |

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

Use **Python 3.9–3.11**. MediaPipe wheels are often unavailable on 3.12+, which
is the most common install failure. The Flask API, the dashboard and the browser
UI work on any version — only the desktop collector needs MediaPipe for Python.

## Running

```bash
python backend/app.py                       # API + web UI  → http://127.0.0.1:5000
streamlit run dashboard/dashboard.py        # dashboard     → http://localhost:8501
./run.sh                                    # both at once
```

Open `http://127.0.0.1:5000`, click **Start camera** and allow webcam access.

## Building a dataset

The repository ships with 300 real samples of the letter **A** plus synthetic
demo samples for eight word signs, so the pipeline runs on a fresh clone. The
synthetic ones are geometrically constructed, not recorded — **delete them and
collect real samples before quoting any accuracy figure**:

```bash
python ml/make_demo_data.py --clear
```

Then collect, either in the browser (label → count → **Record samples**) or from
the terminal:

```bash
python ml/collect_data.py --label A --samples 300
python ml/collect_data.py --label hello --samples 300
python ml/collect_data.py --label space --samples 300
python ml/collect_data.py --label del --samples 300
python ml/train_model.py
```

While recording, slowly rotate and shift your hand and move nearer and farther.
Varied samples generalise; 300 identical frames overfit. Start with 5–8 signs,
confirm the chain works end to end, then add more.

`space` and `del` are treated specially when the sentence is built, and
single-character labels are appended as letters while longer labels are appended
as whole words.

---

## API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | the web UI |
| `GET` | `/api/health` | model and dataset status |
| `GET` | `/api/labels` | known classes + the 20-sign guide |
| `POST` | `/api/predict` | `{landmarks, handedness}` → label, confidence, per-class probabilities |
| `POST` | `/api/predict/batch` | several frames in one request |
| `GET` | `/api/dataset` | sample counts per class |
| `POST` | `/api/dataset` | append samples for a label |
| `DELETE` | `/api/dataset/<label>` | drop one class |
| `POST` | `/api/train` | retrain and return metrics |
| `GET` | `/api/metrics` | metrics from the last run |
| `POST` | `/api/speak` | `{text}` → MP3 via Google TTS |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"landmarks":[{"x":0.5,"y":0.5,"z":0}, ... 21 points ...],"handedness":"Right"}'
```

```json
{"source":"model","label":"hello","display":"Hello",
 "meaning":"Open palm raised - a greeting","confidence":0.9967,
 "probabilities":{"hello":0.9967,"peace":0.0033}}
```

Every prediction reports its `source`: `model` when the Random Forest answered,
`rules` when it fell back to geometry because no model has been trained yet.

---

## How a letter gets committed

A single frame is never trusted. Predictions below the confidence threshold are
discarded, and a letter is written only after the same label has been predicted
for *N* consecutive frames (the **Stability** slider). Removing your hand from
frame resets the buffer, which is what lets you sign the same letter twice in a
row. Both thresholds are adjustable live in the UI.

---

## Results

With the shipped demo dataset (1,500 samples, 9 classes — one real, eight
synthetic):

- **99.3%** held-out test accuracy
- **98.9% ± 1.7%** over 5-fold cross-validation
- confusion matrix in `docs/confusion_matrix.png`

Those numbers measure the pipeline, not real-world signing, because most of that
dataset is synthetic. On real recordings this approach typically reaches 94–99%
test accuracy across 8–10 static signs with ~300 samples each.

## Limitations

- **J and Z are not supported.** Both involve motion and this model classifies
  one frame at a time. Handling them needs a sequence model (LSTM or GRU over a
  window of frames).
- **One hand at a time.** Two-handed signs are out of scope.
- **The rule fallback is a stopgap**, not a classifier — it covers 20 word signs
  with hand-tuned thresholds and is there so a fresh clone still responds. It
  was written against real MediaPipe output and does not match every synthetic
  demo pose.
- **gTTS needs internet.** Without it the UI falls back to the browser's own
  speech synthesis.
- Accuracy depends on lighting and on the hand being fully in frame.

## Project layout

```
backend/
  app.py              Flask API + static file serving
  model_store.py      dataset I/O, training, inference, metrics
  landmark_utils.py   the shared normalisation — one source of truth
  rules.py            geometric fallback / bootstrap labeller (20 word signs)
frontend/
  index.html          webcam UI
  static/app.js       MediaPipe loop, stability buffer, sentence building
  static/style.css
ml/
  collect_data.py     desktop OpenCV collector
  train_model.py      CLI trainer, writes metrics + confusion matrix plot
  make_demo_data.py   synthetic bootstrap data (delete before real evaluation)
dashboard/
  dashboard.py        Streamlit dataset & model dashboard
data/landmarks.csv    the dataset
model/                sign_model.pkl + metrics.json (generated)
docs/                 confusion_matrix.png (generated)
