"""SignSpeak AI - Streamlit dashboard.

The analyst's view of the same dataset and model the Flask API serves:
inspect class balance, retrain, read accuracy and the confusion matrix, test a
single sample, and clean up classes that were collected badly.

    streamlit run dashboard/dashboard.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backend"))

import model_store  # noqa: E402
import rules  # noqa: E402
from landmark_utils import NUM_FEATURES, feature_column_names  # noqa: E402

st.set_page_config(page_title="SignSpeak AI — dashboard",
                   page_icon="🤟", layout="wide")

# Streamlit renamed `use_container_width` to `width="stretch"` in 1.49. This shim
# keeps the dashboard working on both older and newer versions.
_WIDE = (
    {"width": "stretch"}
    if tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 49)
    else {"use_container_width": True}
)

st.title("🤟 SignSpeak AI — dataset & model dashboard")
st.caption(
    "MediaPipe hand landmarks → 42-feature vector → Random Forest. "
    "This dashboard, the Flask API and the webcam UI all share one dataset "
    "and one model file."
)

summary = model_store.dataset_summary()
metrics = model_store.load_metrics()
model = model_store.get_model()

# --------------------------------------------------------------------------- #
# headline numbers
# --------------------------------------------------------------------------- #
c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{summary['total']:,}")
c2.metric("Signs", summary["classes"])
c3.metric("Model", "trained" if model is not None else "not trained")
c4.metric(
    "Test accuracy",
    f"{metrics['test_accuracy'] * 100:.1f}%" if metrics else "—",
)

tab_data, tab_train, tab_eval, tab_test = st.tabs(
    ["Dataset", "Train", "Evaluation", "Test a sample"]
)

# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
with tab_data:
    if not summary["total"]:
        st.info(
            "The dataset is empty. Collect samples with `python ml/collect_data.py "
            "--label A --samples 300` or through the web UI, then come back."
        )
    else:
        counts = pd.Series(summary["counts"], name="samples").sort_index()
        left, right = st.columns([2, 1])

        with left:
            st.subheader("Samples per sign")
            st.bar_chart(counts)

            smallest, largest = int(counts.min()), int(counts.max())
            if smallest < 50:
                st.warning(
                    f"The smallest class has only {smallest} samples. "
                    "Aim for 200–300 per sign; thin classes are the usual cause "
                    "of confident wrong predictions."
                )
            if largest > 2 * smallest:
                st.warning(
                    f"Class balance is uneven ({smallest} vs {largest}). "
                    "The forest will favour the larger classes."
                )

        with right:
            st.subheader("Counts")
            st.dataframe(counts, **_WIDE)

            st.subheader("Remove a sign")
            victim = st.selectbox("Sign", sorted(summary["counts"]),
                                  key="delete_label")
            if st.button("Delete all its samples", type="secondary"):
                removed = model_store.delete_label(victim)
                st.success(f"Removed {removed} samples for '{victim}'. Retrain to apply.")
                st.rerun()

        with st.expander("Raw dataset preview"):
            st.dataframe(model_store.load_dataset().head(200),
                         **_WIDE)

# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
with tab_train:
    st.subheader("Train the Random Forest")
    col1, col2 = st.columns(2)
    trees = col1.slider("Trees", 50, 800, 300, step=50)
    test_size = col2.slider("Test split", 0.1, 0.4, 0.2, step=0.05)

    st.caption(
        "Training splits the data with stratification, fits the forest, reports "
        "held-out accuracy and a cross-validated score, then writes "
        "`model/sign_model.pkl`. The Flask API picks the new file up on its next "
        "prediction — no restart needed."
    )

    if st.button("Train now", type="primary"):
        with st.spinner("Training…"):
            try:
                result = model_store.train(n_estimators=trees, test_size=test_size)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"Trained on {result['samples']} samples across "
                    f"{len(result['classes'])} signs — "
                    f"{result['test_accuracy'] * 100:.2f}% test accuracy."
                )
                if "cv_mean_accuracy" in result:
                    st.info(
                        f"{result['cv_folds']}-fold cross-validation: "
                        f"{result['cv_mean_accuracy'] * 100:.2f}% "
                        f"(± {result['cv_std'] * 100:.2f}%)"
                    )
                st.rerun()

# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
with tab_eval:
    if not metrics:
        st.info("No model has been trained yet.")
    else:
        st.subheader("Last training run")
        st.caption(f"Trained at {metrics['trained_at']} · "
                   f"{metrics['n_estimators']} trees · {metrics['samples']} samples")

        labels = metrics["classes"]
        report = metrics["report"]
        table = pd.DataFrame(
            [
                {
                    "sign": label,
                    "precision": report.get(label, {}).get("precision", 0.0),
                    "recall": report.get(label, {}).get("recall", 0.0),
                    "f1": report.get(label, {}).get("f1-score", 0.0),
                    "support": int(report.get(label, {}).get("support", 0)),
                }
                for label in labels
            ]
        ).set_index("sign")
        st.dataframe(table.style.format({
            "precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}",
        }), **_WIDE)

        st.subheader("Confusion matrix")
        matrix = pd.DataFrame(metrics["confusion_matrix"],
                              index=labels, columns=labels)
        st.dataframe(
            matrix.style.background_gradient(cmap="Blues", axis=None),
            **_WIDE,
        )
        st.caption("Rows are the true sign, columns the prediction. "
                   "Off-diagonal cells are the pairs worth collecting more data for.")

        if model is not None:
            st.subheader("Most informative landmark coordinates")
            importances = pd.Series(
                model.feature_importances_, index=feature_column_names()
            ).sort_values(ascending=False).head(15)
            st.bar_chart(importances)
            st.caption("Which of the 42 normalised coordinates the forest relies on.")

# --------------------------------------------------------------------------- #
# single-sample test
# --------------------------------------------------------------------------- #
with tab_test:
    st.subheader("Test one sample from the dataset")
    st.caption(
        "Pull a stored sample, run it through the current model and compare the "
        "prediction with its recorded label. A quick sanity check that the saved "
        "`.pkl` and the saved features still agree."
    )

    if model is None:
        st.info("Train a model first.")
    elif not summary["total"]:
        st.info("The dataset is empty.")
    else:
        df = model_store.load_dataset()
        pick_label = st.selectbox("Sign", sorted(summary["counts"]), key="test_label")
        subset = df[df["label"] == pick_label]
        row_index = st.slider("Sample", 0, max(0, len(subset) - 1), 0)

        features = subset.drop(columns=["label"]).values[row_index]
        if len(features) == NUM_FEATURES:
            result = model_store.predict(np.asarray(features, dtype=np.float32))
            guide = rules.SIGNS.get(result["label"], {})
            ok = result["label"] == pick_label

            cols = st.columns(3)
            cols[0].metric("True", pick_label)
            cols[1].metric("Predicted", result["label"],
                           delta="correct" if ok else "wrong",
                           delta_color="normal" if ok else "inverse")
            cols[2].metric("Confidence", f"{result['confidence'] * 100:.1f}%")

            if guide.get("meaning"):
                st.caption(f"**{guide['label']}** — {guide['meaning']}")

            probabilities = pd.Series(result["probabilities"]).sort_values(
                ascending=False).head(10)
            st.bar_chart(probabilities)
        else:
            st.error(f"Expected {NUM_FEATURES} features, found {len(features)}.")

st.divider()
st.caption(
    "Rule fallback covers "
    f"{len(rules.SIGN_GUIDE)} word signs so the API answers before any model "
    "exists; every prediction reports whether it came from the model or the rules."
)
