"""
Phases 3 & 4: Deep Learning Model Training and Held-Out Evaluation.

Trains and compares Custom CNN and MobileNetV2 transfer learning models for two
strictly separate handwriting screening tasks:
1. Binary Dyslexia Screening Classifier (Multilingual Dyslexia dataset only)
   -> saved to models/handwriting_dyslexia_model.keras
2. 3-Class Letter-Pattern Classifier (Gambo Normal / Reversal / Corrected)
   -> saved to models/letter_pattern_model.keras

Evaluates on held-out test sets (never used during training or model selection),
saves accuracy/loss curves and confusion matrix plots, and writes full metrics
and limitations to models/training_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

from prepare_datasets import (
    DYSLEXIA_IMG_SIZE,
    GAMBO_CLASSES,
    GAMBO_IMG_SIZE,
    PREPARED_DIR,
    preprocess_dyslexia_character,
    preprocess_gambo_character,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"


def _set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _load_split_arrays(csv_path: Path, mode: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load preprocessed numpy arrays for train, val, and test splits."""
    df = pd.read_csv(csv_path)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for _, row in sub.iterrows():
            img = cv2.imread(str(row["path"]))
            if img is None:
                continue
            if mode == "dyslexia":
                arr = preprocess_dyslexia_character(img, target_size=DYSLEXIA_IMG_SIZE)
            else:
                arr = preprocess_gambo_character(img, target_size=GAMBO_IMG_SIZE, invert_dark_ink=False)
            xs.append(arr)
            ys.append(int(row["label"]))
        out[split] = (np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32))
    return out


def _augmentation_layer() -> tf.keras.Sequential:
    """
    Training-only augmentation preserving letter orientation:
    small rotations, small translations, and mild contrast/brightness shifts.
    Horizontal/vertical flips are intentionally excluded so b/d/p/q strokes are never inverted.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=0.04, fill_mode="nearest"),
            tf.keras.layers.RandomTranslation(height_factor=0.06, width_factor=0.06, fill_mode="nearest"),
            tf.keras.layers.RandomContrast(factor=0.12),
        ],
        name="handwriting_augmentation",
    )


def _build_custom_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape)
    x = _augmentation_layer()(inputs)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    if num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="CustomCNN")


def _build_mobilenetv2(input_shape: tuple[int, int, int], num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=input_shape)
    x = _augmentation_layer()(inputs)
    if input_shape[0] < 96:
        x = tf.keras.layers.Resizing(96, 96)(x)
        mobilenet_shape = (96, 96, 3)
    else:
        mobilenet_shape = input_shape

    # Convert [0, 1] -> [-1, 1] expected by MobileNetV2
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=mobilenet_shape,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    if num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2Transfer")
    return model, base_model


def _plot_training_curves(history_dict: dict[str, list[float]], title: str, out_path: Path) -> None:
    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history_dict["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.RdPu)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def _merge_histories(h1: dict[str, list[float]], h2: dict[str, list[float]] | None = None) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {k: [float(v) for v in vals] for k, vals in h1.items()}
    if h2:
        for k, vals in h2.items():
            merged.setdefault(k, []).extend(float(v) for v in vals)
    return merged


def _evaluate_binary(model: tf.keras.Model, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    probs = model.predict(x_test, batch_size=32, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(int)
    acc = float(accuracy_score(y_test, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else None
    report = classification_report(
        y_test,
        preds,
        labels=[0, 1],
        target_names=["Non-Dyslexia", "Dyslexia"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "class_names": ["Non-Dyslexia", "Dyslexia"],
        "class_report": report,
    }


def _evaluate_multiclass(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    probs = model.predict(x_test, batch_size=64, verbose=0)
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_test, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=list(range(len(class_names))))
    try:
        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = None

    report = classification_report(
        y_test,
        preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1_score": round(float(f1), 4),
        "macro_roc_auc_ovr": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "class_report": report,
    }


def train_dyslexia_binary_classifier() -> dict[str, Any]:
    """Train & compare Custom CNN vs MobileNetV2 on Multilingual Dyslexia dataset."""
    print("\n=== Training Binary Handwriting Dyslexia Classifier ===")
    splits = _load_split_arrays(PREPARED_DIR / "multilingual_dyslexia" / "splits.csv", mode="dyslexia")
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]
    class_weights = _compute_class_weights(y_train)
    print(f"Dyslexia splits -> train: {len(x_train)}, val: {len(x_val)}, test: {len(x_test)}, weights: {class_weights}")

    # 1. Custom CNN
    cnn = _build_custom_cnn((DYSLEXIA_IMG_SIZE, DYSLEXIA_IMG_SIZE, 3), num_classes=2)
    cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    cnn_ckpt = MODELS_DIR / "_tmp_dyslexia_cnn.keras"
    cnn_hist = cnn.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=28,
        batch_size=24,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
            tf.keras.callbacks.ModelCheckpoint(str(cnn_ckpt), monitor="val_loss", save_best_only=True),
        ],
        verbose=2,
    )
    cnn_val_loss, cnn_val_acc, cnn_val_auc = cnn.evaluate(x_val, y_val, verbose=0)

    # 2. MobileNetV2 Transfer Learning (warmup head + short fine-tune)
    mb, mb_base = _build_mobilenetv2((DYSLEXIA_IMG_SIZE, DYSLEXIA_IMG_SIZE, 3), num_classes=2)
    mb.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    mb_h1 = mb.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=14,
        batch_size=24,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ],
        verbose=2,
    )
    mb_base.trainable = True
    for layer in mb_base.layers[:-30]:
        layer.trainable = False
    mb.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    mb_ckpt = MODELS_DIR / "_tmp_dyslexia_mb.keras"
    mb_h2 = mb.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=16,
        batch_size=24,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(mb_ckpt), monitor="val_loss", save_best_only=True),
        ],
        verbose=2,
    )
    mb_val_loss, mb_val_acc, mb_val_auc = mb.evaluate(x_val, y_val, verbose=0)

    # Select best model strictly on validation metrics (higher AUC, tie-break lower val_loss)
    mb_score = float(mb_val_auc) - 0.1 * float(mb_val_loss)
    cnn_score = float(cnn_val_auc) - 0.1 * float(cnn_val_loss)
    if mb_score >= cnn_score:
        selected_name = "MobileNetV2 Transfer Learning"
        best_model = mb
        best_history = _merge_histories(mb_h1.history, mb_h2.history)
    else:
        selected_name = "Custom CNN"
        best_model = cnn
        best_history = _merge_histories(cnn_hist.history)

    final_path = MODELS_DIR / "handwriting_dyslexia_model.keras"
    best_model.save(final_path)
    for tmp in (cnn_ckpt, mb_ckpt):
        if tmp.exists():
            tmp.unlink()

    test_metrics = _evaluate_binary(best_model, x_test, y_test)
    _plot_training_curves(
        best_history,
        f"Dyslexia Classifier ({selected_name})",
        PLOTS_DIR / "dyslexia_training_curves.png",
    )
    _plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        test_metrics["class_names"],
        "Dyslexia Classifier — Test Confusion Matrix",
        PLOTS_DIR / "dyslexia_confusion_matrix.png",
    )

    return {
        "model_path": str(final_path.relative_to(REPO_ROOT)),
        "selected_architecture": selected_name,
        "input_shape": [DYSLEXIA_IMG_SIZE, DYSLEXIA_IMG_SIZE, 3],
        "dataset": "Multilingual AI-Based Dyslexia Detection (Mendeley b37s8b94nv v1)",
        "split_sizes": {"train": int(len(x_train)), "val": int(len(x_val)), "test": int(len(x_test))},
        "class_weights": class_weights,
        "validation_comparison": {
            "CustomCNN": {"val_loss": round(float(cnn_val_loss), 4), "val_accuracy": round(float(cnn_val_acc), 4), "val_auc": round(float(cnn_val_auc), 4)},
            "MobileNetV2": {"val_loss": round(float(mb_val_loss), 4), "val_accuracy": round(float(mb_val_acc), 4), "val_auc": round(float(mb_val_auc), 4)},
        },
        "test_metrics": test_metrics,
        "plots": {
            "training_curves": "models/plots/dyslexia_training_curves.png",
            "confusion_matrix": "models/plots/dyslexia_confusion_matrix.png",
        },
        "limitation_note": (
            "Public repository metadata does not provide child-level participant IDs (marked TO_BE_COMPLETED_FROM_SOURCE_MAPPING). "
            "Exact SHA256 duplicates, cross-class duplicates, and perceptual near-duplicates were separated before splitting, "
            "but unseen-child generalization cannot be guaranteed without original participant identifiers."
        ),
    }


def train_gambo_letter_pattern_classifier() -> dict[str, Any]:
    """Train & compare Custom CNN vs MobileNetV2 on Gambo (Normal / Reversal / Corrected)."""
    print("\n=== Training 3-Class Gambo Letter-Pattern Classifier ===")
    splits = _load_split_arrays(PREPARED_DIR / "gambo_handwriting" / "splits.csv", mode="gambo")
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]
    class_weights = _compute_class_weights(y_train)
    print(f"Gambo splits -> train: {len(x_train)}, val: {len(x_val)}, test: {len(x_test)}, weights: {class_weights}")

    # 1. Custom CNN
    cnn = _build_custom_cnn((GAMBO_IMG_SIZE, GAMBO_IMG_SIZE, 3), num_classes=3)
    cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cnn_hist = cnn.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=16,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ],
        verbose=2,
    )
    cnn_val_loss, cnn_val_acc = cnn.evaluate(x_val, y_val, verbose=0)

    # 2. MobileNetV2 Transfer Learning
    mb, mb_base = _build_mobilenetv2((GAMBO_IMG_SIZE, GAMBO_IMG_SIZE, 3), num_classes=3)
    mb.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    mb_h1 = mb.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=8,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ],
        verbose=2,
    )
    mb_base.trainable = True
    for layer in mb_base.layers[:-25]:
        layer.trainable = False
    mb.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    mb_h2 = mb.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=8,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ],
        verbose=2,
    )
    mb_val_loss, mb_val_acc = mb.evaluate(x_val, y_val, verbose=0)

    if float(mb_val_acc) > float(cnn_val_acc) + 0.005:
        selected_name = "MobileNetV2 Transfer Learning"
        best_model = mb
        best_history = _merge_histories(mb_h1.history, mb_h2.history)
    else:
        selected_name = "Custom CNN"
        best_model = cnn
        best_history = _merge_histories(cnn_hist.history)

    final_path = MODELS_DIR / "letter_pattern_model.keras"
    best_model.save(final_path)

    test_metrics = _evaluate_multiclass(best_model, x_test, y_test, GAMBO_CLASSES)
    _plot_training_curves(
        best_history,
        f"Letter-Pattern Classifier ({selected_name})",
        PLOTS_DIR / "letter_pattern_training_curves.png",
    )
    _plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        GAMBO_CLASSES,
        "Letter-Pattern Classifier — Test Confusion Matrix",
        PLOTS_DIR / "letter_pattern_confusion_matrix.png",
    )

    return {
        "model_path": str(final_path.relative_to(REPO_ROOT)),
        "selected_architecture": selected_name,
        "input_shape": [GAMBO_IMG_SIZE, GAMBO_IMG_SIZE, 3],
        "classes": GAMBO_CLASSES,
        "dataset": "Gambo Dyslexia Handwriting Dataset (Kaggle drizasazanitaisa/dyslexia-handwriting-dataset)",
        "split_sizes": {"train": int(len(x_train)), "val": int(len(x_val)), "test": int(len(x_test))},
        "class_weights": class_weights,
        "validation_comparison": {
            "CustomCNN": {"val_loss": round(float(cnn_val_loss), 4), "val_accuracy": round(float(cnn_val_acc), 4)},
            "MobileNetV2": {"val_loss": round(float(mb_val_loss), 4), "val_accuracy": round(float(mb_val_acc), 4)},
        },
        "test_metrics": test_metrics,
        "plots": {
            "training_curves": "models/plots/letter_pattern_training_curves.png",
            "confusion_matrix": "models/plots/letter_pattern_confusion_matrix.png",
        },
        "limitation_note": (
            "Evaluated on a deduplicated, Train-disjoint subset of the Gambo Test folder. "
            "Gambo classifies character stroke patterns (Normal, Reversal, Corrected) and does NOT diagnose dyslexia."
        ),
    }


def run_training() -> dict[str, Any]:
    _set_seeds(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    dyslexia_report = train_dyslexia_binary_classifier()
    pattern_report = train_gambo_letter_pattern_classifier()

    summary = {
        "dyslexia_classifier": dyslexia_report,
        "letter_pattern_classifier": pattern_report,
        "educational_notice": (
            "Both models are trained for educational handwriting pattern screening only. "
            "Dataset domain biases (camera lighting, bilingual scripts, isolated character crops) and lack of "
            "participant-level IDs in public archives mean model outputs cannot diagnose dyslexia."
        ),
    }
    metrics_path = MODELS_DIR / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining & evaluation complete! Metrics saved to {metrics_path}")
    return summary


if __name__ == "__main__":
    run_training()
