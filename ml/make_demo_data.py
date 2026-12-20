"""Generate SYNTHETIC landmark samples so the pipeline can be demonstrated
before any real data has been collected.

These are geometrically constructed hand skeletons with random jitter and
rotation - not recordings of a real hand. They exist to prove the
collect -> train -> serve -> predict chain works end to end, and to give the
dashboard something to display on a fresh clone. **Replace them with real
samples before reporting any accuracy figure**: a model trained on synthetic
poses will not generalise to a webcam.

    python ml/make_demo_data.py --per-class 150
    python ml/make_demo_data.py --clear        # remove them again
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backend"))

import model_store  # noqa: E402
from landmark_utils import normalise_points  # noqa: E402

# Finger chains in MediaPipe landmark order.
CHAINS = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}
# Knuckle positions relative to the wrist at (0, 0); y grows upward here.
KNUCKLES = {
    "thumb":  (-0.26, 0.16),
    "index":  (-0.12, 0.46),
    "middle": (0.01, 0.50),
    "ring":   (0.13, 0.46),
    "pinky":  (0.24, 0.40),
}
SEGMENT = {"thumb": 0.16, "index": 0.17, "middle": 0.19,
           "ring": 0.17, "pinky": 0.14}

# Per sign: how far each finger is extended, 1.0 straight up, ~0.25 curled in.
POSES: dict[str, dict[str, float]] = {
    "hello":    {"thumb": 0.95, "index": 1.00, "middle": 1.00, "ring": 0.95, "pinky": 0.90},
    "yes":      {"thumb": 0.30, "index": 0.28, "middle": 0.28, "ring": 0.28, "pinky": 0.28},
    "you":      {"thumb": 0.32, "index": 1.00, "middle": 0.28, "ring": 0.28, "pinky": 0.28},
    "peace":    {"thumb": 0.32, "index": 1.00, "middle": 1.00, "ring": 0.28, "pinky": 0.28},
    "good":     {"thumb": 1.00, "index": 0.28, "middle": 0.28, "ring": 0.28, "pinky": 0.28},
    "iloveyou": {"thumb": 1.00, "index": 1.00, "middle": 0.28, "ring": 0.28, "pinky": 0.95},
    "please":   {"thumb": 0.32, "index": 1.00, "middle": 1.00, "ring": 0.95, "pinky": 0.28},
    "rock":     {"thumb": 0.30, "index": 1.00, "middle": 0.28, "ring": 0.28, "pinky": 0.95},
}


def build_hand(pose: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """Construct one (21, 2) hand skeleton for a pose, with natural variation."""
    points = np.zeros((21, 2), dtype=np.float32)

    spread = rng.normal(1.0, 0.05)       # hand width varies between people
    curl_noise = rng.normal(0.0, 0.05)   # how tightly the signer curls fingers

    for finger, chain in CHAINS.items():
        kx, ky = KNUCKLES[finger]
        kx *= spread
        extension = float(np.clip(pose[finger] + curl_noise, 0.2, 1.1))
        seg = SEGMENT[finger] * extension

        # Curled fingers fold toward the palm instead of pointing up.
        curl = 1.0 - extension
        lean = rng.normal(0.0, 0.05) + (0.35 * curl if finger != "thumb" else 0.0)
        if finger == "thumb":
            lean -= 0.55 * (1.0 - extension) + 0.25  # thumb sits across the palm

        x, y = kx, ky
        points[chain[0]] = (x, y)
        for joint in chain[1:]:
            x += seg * lean
            y += seg * (1.0 - 0.55 * curl)
            points[joint] = (x, y)

    points[0] = (0.0, 0.0)  # wrist

    # Whole-hand rotation and per-joint sensor noise.
    angle = rng.normal(0.0, 0.16)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle),  np.cos(angle)]], dtype=np.float32)
    points = points @ rotation.T
    points += rng.normal(0.0, 0.012, points.shape).astype(np.float32)
    points[1] = 0.5 * (points[0] + points[2])  # keep the thumb base plausible

    points[:, 1] *= -1.0  # MediaPipe y grows downward
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--clear", action="store_true",
                        help="Delete the synthetic classes from the dataset")
    args = parser.parse_args()

    if args.clear:
        for label in POSES:
            removed = model_store.delete_label(label)
            if removed:
                print(f"removed {removed} synthetic samples for '{label}'")
        print("Dataset now:", model_store.dataset_summary()["counts"])
        return

    rng = np.random.default_rng(args.seed)
    print("Generating SYNTHETIC demo data - replace with real recordings "
          "before quoting accuracy.\n")

    for label, pose in POSES.items():
        rows = []
        for _ in range(args.per_class):
            hand = build_hand(pose, rng)
            handedness = "Left" if rng.random() < 0.3 else "Right"
            if handedness == "Left":
                hand[:, 0] *= -1.0  # a real left hand is mirrored in the frame
            rows.append(normalise_points(hand, handedness).tolist())
        written = model_store.append_samples(label, rows)
        print(f"  {label:>10}  {written} samples")

    print("\nDataset now:", model_store.dataset_summary()["counts"])
    print("Next: python ml/train_model.py")


if __name__ == "__main__":
    main()
