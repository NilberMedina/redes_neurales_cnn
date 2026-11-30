"""Evalúa la CNN en imágenes etiquetadas que no se usaron para entrenar."""

from __future__ import annotations

import argparse
import json

import numpy as np
import tensorflow as tf

from red_imagen.config import load_config
from red_imagen.data import load_cifar10_test_dataset, load_test_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Ruta a la configuración JSON")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = config.model_dir / "cnn.keras"
    metadata_path = config.model_dir / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Primero entrena el modelo con cnn-entrenar")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    class_names = metadata["class_names"]
    if metadata.get("dataset_source") == "cifar10":
        test_ds, cifar_classes = load_cifar10_test_dataset(config)
        if cifar_classes != class_names:
            raise ValueError("Las clases guardadas no coinciden con CIFAR-10")
    else:
        test_ds = load_test_dataset(config, class_names)
    model = tf.keras.models.load_model(model_path)

    class_count = len(class_names)
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    total = 0
    correct = 0
    for images, true_labels in test_ds:
        probabilities = model(images, training=False).numpy()
        predicted_labels = np.argmax(probabilities, axis=1)
        true_values = true_labels.numpy().astype(int)
        for true_label, predicted_label in zip(true_values, predicted_labels):
            confusion[true_label, predicted_label] += 1
        correct += int(np.sum(true_values == predicted_labels))
        total += len(true_values)

    if total == 0:
        raise ValueError("El conjunto de prueba no contiene imágenes")

    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []
    for index, name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[name] = {"precision": precision, "recall": recall, "f1_score": f1}

    metrics = {
        "algorithm": "CNN",
        "test_image_count": total,
        "accuracy": correct / total,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1_score": float(np.mean(f1_scores)),
        "class_names": class_names,
        "per_class": per_class,
        "confusion_matrix_rows_and_columns": class_names,
        "confusion_matrix": confusion.tolist(),
    }
    output_path = config.model_dir / "test_metrics.json"
    output_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Imágenes de prueba: {total}")
    print(f"Exactitud: {correct / total:.4f}")
    print(f"F1 macro: {metrics['macro_f1_score']:.4f}")
    print("Matriz de confusión (filas=clase real, columnas=predicción):")
    print(confusion)
    print(f"Resultados guardados en: {output_path}")


if __name__ == "__main__":
    main()
