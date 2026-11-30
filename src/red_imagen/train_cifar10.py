"""Entrena y evalúa la CNN con el dataset CIFAR-10 de Keras."""

from __future__ import annotations

import argparse
import json

import numpy as np
import tensorflow as tf

from red_imagen.config import load_config
from red_imagen.data import load_cifar10
from red_imagen.model import build_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Ruta a la configuración JSON")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Épocas para este entrenamiento (por defecto usa config.json)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    epochs = args.epochs or config.epochs
    if epochs < 1:
        parser.error("--epochs debe ser mayor que cero")

    tf.keras.utils.set_random_seed(config.seed)
    train_images, train_labels, test_images, test_labels, class_names = load_cifar10()
    rng = np.random.default_rng(config.seed)
    indices = rng.permutation(len(train_labels))
    validation_count = max(1, int(len(indices) * config.validation_split))
    if validation_count >= len(indices):
        raise ValueError("validation_split debe dejar imágenes para entrenamiento")
    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]

    train_ds = tf.data.Dataset.from_tensor_slices(
        (train_images[training_indices], train_labels[training_indices])
    )
    train_ds = train_ds.shuffle(
        len(training_indices), seed=config.seed, reshuffle_each_iteration=True
    ).batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    validation_ds = tf.data.Dataset.from_tensor_slices(
        (train_images[validation_indices], train_labels[validation_indices])
    ).batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels))
    test_ds = test_ds.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)

    # CIFAR-10 contiene imágenes RGB de 32 por 32 píxeles.
    model = build_cnn(
        len(class_names), image_height=32, image_width=32,
        learning_rate=config.learning_rate,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for true_label, predicted_label in zip(test_labels, predictions):
        confusion[int(true_label), int(predicted_label)] += 1

    precisions = []
    recalls = []
    f1_scores = []
    per_class = {}
    for index, name in enumerate(class_names):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[name] = {"precision": precision, "recall": recall, "f1_score": f1}

    config.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = config.model_dir / "cnn.keras"
    model.save(model_path)
    metadata = {
        "algorithm": "CNN",
        "dataset_source": "cifar10",
        "class_names": class_names,
        "image_width": 32,
        "image_height": 32,
        "training_image_count": int(len(training_indices)),
        "validation_image_count": int(len(validation_indices)),
        "test_image_count": int(len(test_labels)),
        "validation_split": config.validation_split,
        "epochs_requested": epochs,
        "epochs_completed": len(history.epoch),
        "seed": config.seed,
    }
    metrics = {
        "algorithm": "CNN",
        "dataset": "CIFAR-10",
        "test_image_count": int(len(test_labels)),
        "test_loss": float(test_loss),
        "accuracy": float(test_accuracy),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1_score": float(np.mean(f1_scores)),
        "class_names": class_names,
        "per_class": per_class,
        "confusion_matrix_rows_and_columns": class_names,
        "confusion_matrix": confusion.tolist(),
    }
    (config.model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (config.model_dir / "training_history.json").write_text(
        json.dumps(history.history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_path = config.model_dir / "test_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Entrenamiento CNN con CIFAR-10 completado.")
    print(f"Épocas completadas: {len(history.epoch)} / {epochs}")
    print(f"Imágenes: train={len(training_indices)}, validation={len(validation_indices)}, test={len(test_labels)}")
    print(f"Exactitud en test: {test_accuracy:.4f}")
    print(f"Precisión macro: {metrics['macro_precision']:.4f}")
    print(f"Recall macro: {metrics['macro_recall']:.4f}")
    print(f"F1 macro: {metrics['macro_f1_score']:.4f}")
    print("Matriz de confusión (filas=real, columnas=predicción):")
    print(confusion)
    print(f"Modelo: {model_path}")
    print(f"Métricas: {metrics_path}")


if __name__ == "__main__":
    main()
