"""Desktop data collector (OpenCV window) - the offline route into the dataset.

The browser can collect samples too; this script is the faster option when you
are recording hundreds of samples for many signs in one sitting, and it is the
one to use if the machine has no modern browser.

Usage:
    python ml/collect_data.py --label A --samples 300
    python ml/collect_data.py --label hello --samples 300 --camera 1

Keys: S start recording, Q stop early.
While recording, slowly rotate and shift your hand and move nearer and farther.
Varied samples generalise; 300 identical frames overfit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import mediapipe as mp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backend"))

import model_store  # noqa: E402
import rules  # noqa: E402
from landmark_utils import extract_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True,
                        help="Sign to record, e.g. A, hello, space, del")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model_store.ensure_dataset_file()

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    drawer = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1")

    collecting = False
    rows: list[list[float]] = []

    print(f"Recording '{args.label}'. Press S to start, Q to quit early.")

    while len(rows) < args.samples:
        ok, frame = cap.read()
        if not ok:
            continue

        # IMPORTANT: MediaPipe sees the RAW frame, exactly as it does in the
        # browser, which passes the unmirrored video and mirrors only in CSS.
        # Flipping before inference would mirror the landmarks and flip the
        # reported handedness, so data collected here would come out
        # horizontally mirrored relative to data collected in the web UI.
        # The mirror is applied to the display copy only, at the bottom of the
        # loop, so the preview still feels natural to the signer.
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        hand_found = False
        suggestion = ""
        if result.multi_hand_landmarks:
            hand_found = True
            landmarks = result.multi_hand_landmarks[0]
            handedness = result.multi_handedness[0].classification[0].label
            drawer.draw_landmarks(frame, landmarks,
                                  mp.solutions.hands.HAND_CONNECTIONS)

            guess = rules.classify([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
            if guess:
                suggestion = f"rules see: {guess['label']}"

            if collecting:
                rows.append(extract_features(landmarks, handedness).tolist())

        # Mirror for the preview only. The landmarks and the saved features
        # above all came from the raw frame; the text is drawn after the flip
        # so it does not come out backwards.
        display = cv2.flip(frame, 1)

        status = (f"RECORDING {len(rows)}/{args.samples}" if collecting
                  else "Press S to start")
        colour = (0, 0, 255) if collecting else (0, 200, 0)
        cv2.putText(display, f"Label: {args.label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(display, status, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        if suggestion:
            cv2.putText(display, suggestion, (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        if not hand_found:
            cv2.putText(display, "No hand detected", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("SignSpeak AI - data collection", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and not collecting:
            print("Starting in 3 seconds - hold the sign steady...")
            time.sleep(3)
            collecting = True
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    if rows:
        written = model_store.append_samples(args.label, rows)
        print(f"Saved {written} samples for '{args.label}' to {model_store.DATA_FILE}")
        print("Dataset now:", model_store.dataset_summary()["counts"])
    else:
        print("Nothing saved.")


if __name__ == "__main__":
    main()
