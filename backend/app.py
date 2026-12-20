"""SignSpeak AI - Flask REST API.

Serves the browser UI and exposes the model over HTTP so the webcam frontend,
the Streamlit dashboard and any other client all talk to one trained model.

Endpoints
---------
GET  /                      the web UI
GET  /api/health            service status, model and dataset state
GET  /api/labels            classes the model knows + the sign guide
POST /api/predict           {landmarks, handedness} -> label + confidence
POST /api/predict/batch     [{landmarks, handedness}, ...] -> list of results
GET  /api/dataset           sample counts per class
POST /api/dataset           {label, landmarks|samples} -> append training data
DELETE /api/dataset/<label> remove every sample of one class
POST /api/train             retrain the RandomForest, return metrics
GET  /api/metrics           metrics from the last training run
POST /api/speak             {text} -> MP3 of the sentence (Google TTS)
"""

from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, request, send_file, send_from_directory

import model_store
import rules
from landmark_utils import NUM_FEATURES, features_from_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(ROOT, "frontend")

app = Flask(__name__, static_folder=None)


# --------------------------------------------------------------------------- #
# frontend
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/static/<path:filename>")
def static_files(filename: str):
    return send_from_directory(os.path.join(FRONTEND_DIR, "static"), filename)


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    model = model_store.get_model()
    return jsonify({
        "status": "ok",
        "model_trained": model is not None,
        "model_classes": list(map(str, model.classes_)) if model is not None else [],
        "dataset": model_store.dataset_summary(),
        "fallback": "rules",
    })


@app.get("/api/labels")
def labels():
    """The classes the model knows, and a guide card for every one of them."""
    model = model_store.get_model()
    classes = list(map(str, model.classes_)) if model is not None else []
    # With a model, describe exactly what it can recognise. Without one, fall
    # back to the geometric classifier's own vocabulary, which is what would be
    # answering predictions at that point.
    guide = (rules.build_guide(classes) if classes
             else [{"label": s["label"], "meaning": s["meaning"], "kind": "word"}
                   for s in rules.SIGN_GUIDE])
    return jsonify({
        "model_classes": classes,
        "sign_guide": guide,
        "trained": bool(classes),
    })


@app.get("/api/metrics")
def metrics():
    data = model_store.load_metrics()
    if data is None:
        return jsonify({"error": "No model has been trained yet."}), 404
    return jsonify(data)


# --------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------- #
def _predict_one(payload: dict) -> dict:
    landmarks = payload.get("landmarks")
    handedness = payload.get("handedness", "Right")

    if not landmarks or len(landmarks) < 21:
        return {"error": "21 landmarks required", "label": None}

    result = None
    try:
        features = features_from_json(landmarks, handedness)
        if len(features) == NUM_FEATURES:
            result = model_store.predict(features)
    except ValueError as exc:
        return {"error": str(exc), "label": None}

    if result is not None:
        guide = rules.SIGNS.get(result["label"], {})
        return {
            "source": "model",
            "label": result["label"],
            "display": guide.get("label", result["label"]),
            "meaning": guide.get("meaning", ""),
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
        }

    # No trained model -> geometric fallback so the demo still responds.
    guess = rules.classify(landmarks)
    if guess is None:
        return {"source": "rules", "label": None, "display": "-",
                "meaning": "", "confidence": 0.0}
    return {
        "source": "rules",
        "label": guess["key"],
        "display": guess["label"],
        "meaning": guess["meaning"],
        "confidence": guess["confidence"],
    }


@app.post("/api/predict")
def predict():
    return jsonify(_predict_one(request.get_json(silent=True) or {}))


@app.post("/api/predict/batch")
def predict_batch():
    payload = request.get_json(silent=True) or {}
    items = payload if isinstance(payload, list) else payload.get("frames", [])
    return jsonify({"results": [_predict_one(item) for item in items]})


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
@app.get("/api/dataset")
def dataset_get():
    return jsonify(model_store.dataset_summary())


@app.post("/api/dataset")
def dataset_post():
    """Append samples. Either one {label, landmarks} or {label, samples:[[...]]}."""
    payload = request.get_json(silent=True) or {}
    label = str(payload.get("label", "")).strip()
    if not label:
        return jsonify({"error": "label is required"}), 400

    handedness = payload.get("handedness", "Right")
    rows = []

    try:
        if payload.get("landmarks"):
            rows.append(features_from_json(payload["landmarks"], handedness).tolist())
        for sample in payload.get("samples", []):
            lm = sample.get("landmarks") if isinstance(sample, dict) else sample
            hd = sample.get("handedness", handedness) if isinstance(sample, dict) else handedness
            rows.append(features_from_json(lm, hd).tolist())
    except (ValueError, TypeError) as exc:
        return jsonify({"error": f"bad landmarks: {exc}"}), 400

    if not rows:
        return jsonify({"error": "no landmarks or samples supplied"}), 400

    written = model_store.append_samples(label, rows)
    return jsonify({"saved": written, "label": label,
                    "dataset": model_store.dataset_summary()})


@app.delete("/api/dataset/<label>")
def dataset_delete(label: str):
    removed = model_store.delete_label(label)
    return jsonify({"removed": removed, "label": label,
                    "dataset": model_store.dataset_summary()})


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@app.post("/api/train")
def train():
    payload = request.get_json(silent=True) or {}
    try:
        result = model_store.train(
            n_estimators=int(payload.get("n_estimators", 300)),
            test_size=float(payload.get("test_size", 0.2)),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


# --------------------------------------------------------------------------- #
# speech (Google Text-to-Speech)
# --------------------------------------------------------------------------- #
@app.post("/api/speak")
def speak():
    """Turn the built-up sentence into speech with gTTS (Google Translate TTS)."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    try:
        from gtts import gTTS
    except ImportError:
        return jsonify({"error": "gTTS is not installed. pip install gTTS"}), 501

    try:
        buffer = io.BytesIO()
        gTTS(text=text, lang=payload.get("lang", "en")).write_to_fp(buffer)
        buffer.seek(0)
    except Exception as exc:  # network failure, unsupported language, ...
        return jsonify({"error": f"speech synthesis failed: {exc}"}), 502

    return send_file(buffer, mimetype="audio/mpeg", download_name="sentence.mp3")


if __name__ == "__main__":
    model_store.ensure_dataset_file()
    port = int(os.environ.get("PORT", 5000))
    print(f"SignSpeak AI running at http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
