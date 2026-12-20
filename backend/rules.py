"""Geometric rule classifier for 20 word-level signs.

Ported from the TypeScript classifier in the web prototype. In SignSpeak AI it
has two jobs:

  1. **Fallback** - if no trained model exists yet (fresh clone, empty dataset)
     the API still returns something, so the demo never shows a dead screen.
  2. **Bootstrap labeller** - during data collection it proposes a label for the
     current hand shape, so building a dataset for the word signs is a matter of
     confirming suggestions rather than typing a label for every class.

The rules are deliberate heuristics, not learning. The trained RandomForest is
what the project actually evaluates; `/api/predict` prefers it whenever it is
available and reports `source: "rules"` when it had to fall back.
"""

from __future__ import annotations

import math
from typing import Sequence

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]

SIGNS: dict[str, dict[str, str]] = {
    "hello":    {"label": "Hello",     "meaning": "Open palm raised - a greeting"},
    "thankyou": {"label": "Thank you", "meaning": "Flat hand, thumb tucked in"},
    "yes":      {"label": "Yes",       "meaning": "Closed fist"},
    "no":       {"label": "No",        "meaning": "Pinky out"},
    "please":   {"label": "Please",    "meaning": "Three fingers up"},
    "iloveyou": {"label": "I love you","meaning": "Thumb, index and pinky extended"},
    "peace":    {"label": "Peace",     "meaning": "Index and middle up, spread apart"},
    "more":     {"label": "More",      "meaning": "Index and middle held together"},
    "you":      {"label": "You",       "meaning": "Pointing index finger"},
    "good":     {"label": "Good",      "meaning": "Thumb up"},
    "ok":       {"label": "Okay",      "meaning": "Thumb and index forming a circle"},
    "rock":     {"label": "Rock on",   "meaning": "Index and pinky raised - the horns"},
    "callme":   {"label": "Call me",   "meaning": "Thumb and pinky out - the shaka"},
    "livelong": {"label": "Live long", "meaning": "Four fingers split down the middle"},
    "friend":   {"label": "Friend",    "meaning": "Index and middle crossed together"},
    "me":       {"label": "I / Me",    "meaning": "Thumb and index out in an L shape"},
    "want":     {"label": "Want",      "meaning": "Thumb, index and middle up together"},
    "eat":      {"label": "Eat",       "meaning": "Middle, ring and pinky up, index down"},
    "go":       {"label": "Go",        "meaning": "Index, ring and pinky up, middle down"},
    "help":     {"label": "Help",      "meaning": "Four fingers up with index tucked down"},
}


def _pt(lm: Sequence, i: int) -> tuple[float, float, float]:
    try:
        p = lm[i]
    except (IndexError, TypeError):
        return (0.0, 0.0, 0.0)
    if isinstance(p, dict):
        return (float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("z", 0.0)))
    z = float(p[2]) if len(p) > 2 else 0.0
    return (float(p[0]), float(p[1]), z)


def _dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def fingers_extended(lm: Sequence) -> list[bool]:
    """True for each of thumb, index, middle, ring, pinky that looks extended."""
    wrist = _pt(lm, 0)
    return [
        _dist(_pt(lm, tip), wrist) > _dist(_pt(lm, pip), wrist) * 1.12
        for tip, pip in zip(TIPS, PIPS)
    ]


def classify(lm: Sequence) -> dict | None:
    """Return {key, label, meaning, confidence} or None if nothing matches."""
    if not lm or len(lm) < 21:
        return None

    thumb, index, middle, ring, pinky = fingers_extended(lm)
    count = sum([thumb, index, middle, ring, pinky])
    scale = _dist(_pt(lm, 0), _pt(lm, 9)) or 1.0
    pinch = _dist(_pt(lm, 4), _pt(lm, 8)) / scale

    key: str | None = None
    confidence = 0.80

    if pinch < 0.35 and middle and ring and pinky:
        key, confidence = "ok", 0.90
    elif count == 5:
        key, confidence = "hello", 0.92
    elif not thumb and index and middle and ring and pinky:
        mid_gap = _dist(_pt(lm, 12), _pt(lm, 16)) / scale
        index_gap = _dist(_pt(lm, 8), _pt(lm, 12)) / scale
        if mid_gap > 0.45 and index_gap < 0.40:
            key, confidence = "livelong", 0.88
        else:
            key, confidence = "thankyou", 0.86
    elif count == 0:
        key, confidence = "yes", 0.90
    elif thumb and index and not middle and not ring and pinky:
        key, confidence = "iloveyou", 0.95
    elif index and not middle and not ring and pinky:
        key, confidence = "rock", 0.90
    elif thumb and not index and not middle and not ring and pinky:
        key, confidence = "callme", 0.87
    elif index and middle and not ring and not pinky:
        crossed = (_pt(lm, 8)[0] - _pt(lm, 12)[0]) * (_pt(lm, 6)[0] - _pt(lm, 10)[0]) < 0
        spread = _dist(_pt(lm, 8), _pt(lm, 12)) / scale
        if crossed:
            key, confidence = "friend", 0.82
        else:
            key, confidence = ("peace" if spread > 0.45 else "more"), 0.84
    elif index and middle and ring and not pinky:
        key, confidence = "please", 0.80
    elif index and not middle and not ring and not pinky:
        key, confidence = "you", 0.85
    elif not index and not middle and not ring and pinky:
        key, confidence = "no", 0.82
    elif thumb and not index and not middle and not ring and not pinky:
        key, confidence = "good", 0.88
    elif thumb and index and not middle and not ring and not pinky:
        key, confidence = "me", 0.84
    elif thumb and index and middle and not ring and not pinky:
        key, confidence = "want", 0.82
    elif not thumb and not index and middle and ring and pinky:
        key, confidence = "eat", 0.82
    elif not thumb and index and not middle and ring and pinky:
        key, confidence = "go", 0.80
    elif thumb and not index and middle and ring and pinky:
        key, confidence = "help", 0.83

    if key is None or key not in SIGNS:
        return None

    return {"key": key, **SIGNS[key], "confidence": confidence}


SIGN_GUIDE = [{"key": k, **v} for k, v in SIGNS.items()]


# --------------------------------------------------------------------------- #
# The on-screen sign guide
# --------------------------------------------------------------------------- #
# The dictionary above drives the geometric fallback, and its keys are the
# fallback's own names. The guide shown in the page is a different thing: it
# must describe the classes the TRAINED MODEL actually knows, whose labels come
# from the dataset. Those two name sets are not the same ("ok" vs "okay"), so
# the guide is built from the model's class list against the descriptions below.
# A class with no description still appears, with an empty description, so the
# guide can never silently omit one.

LETTER_DESCRIPTIONS = {
    "A": "Fist with the thumb alongside, not tucked in",
    "B": "Flat hand, fingers together, thumb folded across the palm",
    "C": "Fingers and thumb curved into the shape of a C",
    "D": "Index finger up, the other fingertips meeting the thumb",
    "E": "Fingers curled down so the tips rest on the thumb",
    "F": "Thumb and index touching, the other three fingers up",
    "G": "Index and thumb extended, pointing sideways",
    "H": "Index and middle extended together, pointing sideways",
    "I": "Pinky up, the rest of the hand closed",
    "J": "Pinky up and traced through a J. Only the handshape is recognised here",
    "K": "Index and middle up in a V with the thumb between them",
    "L": "Thumb and index out at a right angle, an L shape",
    "M": "Thumb tucked under three fingers",
    "N": "Thumb tucked under two fingers",
    "O": "Fingers and thumb meeting to form an O",
    "P": "The K handshape turned to point downwards",
    "Q": "The G handshape turned to point downwards",
    "R": "Index and middle crossed over each other",
    "S": "Fist with the thumb across the front of the fingers",
    "T": "Thumb tucked between the index and middle fingers",
    "U": "Index and middle up, held together",
    "V": "Index and middle up, spread apart",
    "W": "Index, middle and ring fingers up",
    "X": "Index finger bent into a hook",
    "Y": "Thumb and pinky out, the three middle fingers down",
}

# Keys here are dataset labels, exactly as they appear in landmarks.csv.
WORD_DESCRIPTIONS = {
    "Hello": "Open palm raised - a greeting",
    "Help": "Four fingers up with the index tucked down",
    "Peace": "Index and middle up, spread apart",
    "Please": "Three fingers up",
    "You": "Pointing index finger",
    "Call me": "Thumb and pinky out - the shaka",
    "good": "Thumb up",
    "i love you": "Thumb, index and pinky extended",
    "okay": "Thumb and index forming a circle",
    "rock on": "Index and pinky raised - the horns",
    "none": "No sign. Train this class on a relaxed or moving hand so the model has somewhere to put frames that are not a sign",
}


def build_guide(model_classes) -> list[dict]:
    """Describe every class the trained model knows, letters first.

    Returns a list of {label, meaning, kind}. `kind` is "letter", "word" or
    "other", which the page uses to group the cards.
    """
    letters, words, other = [], [], []
    for label in model_classes:
        name = str(label)
        if name in LETTER_DESCRIPTIONS:
            letters.append({"label": name,
                            "meaning": LETTER_DESCRIPTIONS[name],
                            "kind": "letter"})
        elif name in WORD_DESCRIPTIONS:
            words.append({"label": name,
                          "meaning": WORD_DESCRIPTIONS[name],
                          "kind": "word"})
        else:
            other.append({"label": name, "meaning": "", "kind": "other"})

    letters.sort(key=lambda e: e["label"])
    words.sort(key=lambda e: e["label"].lower())
    other.sort(key=lambda e: e["label"].lower())
    return letters + words + other
