"""Predice la categoría de una imagen usando el modelo CNN entrenado."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from red_imagen.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Ruta de la imagen por clasificar")
    parser.add_argument("--config", default=None, help="Ruta a la configuración JSON")
    parser.add_argument("--top", type=int, default=3, help="Número de categorías a mostrar")
    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top debe ser mayor que cero")
    config = load_config(args.config)
    model_path = config.model_dir / "cnn.keras"
    metadata_path = config.model_dir / "metadata.json"
    if not args.image.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {args.image}")
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Primero entrena el modelo con cnn-entrenar")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    image = tf.keras.utils.load_img(
        args.image,
        target_size=(int(metadata["image_height"]), int(metadata["image_width"])),
        color_mode="rgb",
    )
    image_array = tf.keras.utils.img_to_array(image)[None, ...]
    model = tf.keras.models.load_model(model_path)
    probabilities = model(image_array, training=False).numpy()[0]
    class_names = metadata["class_names"]
    top_indices = np.argsort(probabilities)[::-1][: min(args.top, len(class_names))]

    print(f"Imagen: {args.image}")
    print(f"Categoría predicha: {class_names[int(top_indices[0])]}")
    print("Predicciones principales:")
    for index in top_indices:
        print(f"  {class_names[int(index)]}: {probabilities[index] * 100:.2f}%")
    print("Los porcentajes son puntuaciones softmax, no una garantía de acierto.")


if __name__ == "__main__":
    main()
