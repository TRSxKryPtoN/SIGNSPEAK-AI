"""Train the sign classifier from the command line.

    python ml/train_model.py
    python ml/train_model.py --trees 500 --no-plot

Writes model/sign_model.pkl, model/metrics.json and (unless --no-plot)
docs/confusion_matrix.png for the project report.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backend"))

import model_store  # noqa: E402


def plot_confusion(metrics: dict, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.array(metrics["confusion_matrix"])
    labels = metrics["classes"]

    size = max(4.0, 0.55 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {metrics['test_accuracy'] * 100:.2f}% test accuracy")

    limit = matrix.max() / 2 if matrix.max() else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center",
                        color="white" if matrix[i, j] > limit else "black",
                        fontsize=9)

    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=300,
                        help="Number of trees in the Random Forest")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    summary = model_store.dataset_summary()
    if not summary["total"]:
        raise SystemExit("No dataset found. Collect samples first "
                         "(ml/collect_data.py or the web UI).")

    print("Samples per sign:")
    for label, count in sorted(summary["counts"].items()):
        print(f"  {label:>10}  {count}")
    print()

    try:
        metrics = model_store.train(n_estimators=args.trees,
                                    test_size=args.test_size)
    except ValueError as exc:
        raise SystemExit(str(exc))

    print(f"Test accuracy: {metrics['test_accuracy'] * 100:.2f}%")
    if "cv_mean_accuracy" in metrics:
        print(f"{metrics['cv_folds']}-fold CV: {metrics['cv_mean_accuracy'] * 100:.2f}% "
              f"(+/- {metrics['cv_std'] * 100:.2f}%)")
    print()

    report = metrics["report"]
    print(f"{'sign':>12} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>8}")
    for label in metrics["classes"]:
        row = report.get(label, {})
        print(f"{label:>12} {row.get('precision', 0):>10.2f} "
              f"{row.get('recall', 0):>8.2f} {row.get('f1-score', 0):>8.2f} "
              f"{int(row.get('support', 0)):>8}")

    print(f"\nModel saved to {model_store.MODEL_FILE}")
    print(f"Metrics saved to {model_store.METRICS_FILE}")

    if not args.no_plot:
        docs = os.path.join(model_store.ROOT, "docs", "confusion_matrix.png")
        try:
            plot_confusion(metrics, docs)
        except ImportError:
            print("matplotlib not installed - skipping the confusion matrix plot")


if __name__ == "__main__":
    main()
