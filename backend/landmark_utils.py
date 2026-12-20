"""Shared feature extraction for SignSpeak AI.

This is the single source of truth for turning 21 MediaPipe hand landmarks
into the 42-number feature vector used by the dataset, the trained model and
the Flask API. The browser, the desktop collector and the Streamlit dashboard
all normalise exactly the same way, so a model trained on data collected by
one of them works in all of them.

Normalisation steps (position-, scale- and handedness-invariant):
  1. Take the 21 (x, y) landmark positions.
  2. Mirror left hands so both hands map into one feature space.
  3. Translate so the wrist (landmark 0) sits at the origin.
  4. Divide by the largest joint distance so camera distance stops mattering.
"""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 2  # x and y for each landmark


def normalise_points(points: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Normalise a (21, 2) array of raw landmark coordinates -> length-42 vector."""
    points = np.asarray(points, dtype=np.float32).copy()
    if points.shape != (NUM_LANDMARKS, 2):
        raise ValueError(
            f"expected {NUM_LANDMARKS} (x, y) landmarks, got shape {points.shape}"
        )

    if str(handedness).lower().startswith("l"):
        points[:, 0] = -points[:, 0]

    points = points - points[0]

    max_distance = float(np.max(np.linalg.norm(points, axis=1)))
    if max_distance > 0:
        points = points / max_distance

    return points.flatten()


def extract_features(hand_landmarks, handedness_label: str = "Right") -> np.ndarray:
    """Normalise a MediaPipe `hand_landmarks` object (desktop / Python pipeline)."""
    points = np.array(
        [[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32
    )
    return normalise_points(points, handedness_label)


def features_from_json(landmarks, handedness: str = "Right") -> np.ndarray:
    """Normalise landmarks that arrived from the browser as JSON.

    Accepts either [{"x":..,"y":..,"z":..}, ...] or [[x, y], ...].
    """
    if not landmarks:
        raise ValueError("no landmarks supplied")

    if isinstance(landmarks[0], dict):
        points = np.array(
            [[float(p.get("x", 0.0)), float(p.get("y", 0.0))] for p in landmarks],
            dtype=np.float32,
        )
    else:
        points = np.array([[float(p[0]), float(p[1])] for p in landmarks],
                          dtype=np.float32)

    return normalise_points(points, handedness)


def feature_column_names() -> list[str]:
    """Column headers used in data/landmarks.csv."""
    names: list[str] = []
    for i in range(NUM_LANDMARKS):
        names.extend([f"x{i}", f"y{i}"])
    return names
