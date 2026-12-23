"""Evaluate the final model on the held-out test split."""
from pathlib import Path
import json
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/split")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    art = Path(args.artifacts)
    model = tf.keras.models.load_model(art / "plantguard_model.keras")
    with open(art / "class_names.json") as f:
        class_names = json.load(f)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        Path(args.data) / "test",
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        label_mode="int"
    )
    if test_ds.class_names != class_names:
        raise ValueError("Test class order differs from training class order.")

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    print(f"\nTest accuracy: {accuracy_score(y_true, y_pred):.4f}")
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print("\nClassification report:\n", report)
    (art / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(10, len(class_names)*0.55),
                                    max(8, len(class_names)*0.45)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("PlantGuard — Test Confusion Matrix")
    fig.colorbar(im, ax=ax)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(art / "confusion_matrix.png", dpi=180)
    print(f"\nSaved evaluation outputs in {art.resolve()}")

if __name__ == "__main__":
    main()
