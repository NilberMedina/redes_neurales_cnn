"""Entrena una red convolucional con imágenes organizadas por categoría."""

from __future__ import annotations

import argparse
import json

import tensorflow as tf

from red_imagen.config import load_config
from red_imagen.data import load_training_datasets
from red_imagen.model import build_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Ruta a la configuración JSON")
    args = parser.parse_args()

    config = load_config(args.config)
    tf.keras.utils.set_random_seed(config.seed)
    train_ds, validation_ds, class_names = load_training_datasets(config)
    model = build_cnn(
        len(class_names),
        config.image_height,
        config.image_width,
        config.learning_rate,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if validation_ds is not None else "loss",
            patience=4,
            restore_best_weights=True,
        ),
    ]
    if validation_ds is not None:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
            )
        )

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=config.epochs,
        callbacks=callbacks,
    )

    config.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = config.model_dir / "cnn.keras"
    metadata_path = config.model_dir / "metadata.json"
    history_path = config.model_dir / "training_history.json"
    model.save(model_path)
    metadata = {
        "algorithm": "CNN",
        "dataset_source": "directory",
        "class_names": class_names,
        "image_width": config.image_width,
        "image_height": config.image_height,
        "training_directory": str(config.train_dir),
        "validation_split": config.validation_split,
        "epochs_requested": config.epochs,
        "epochs_completed": len(history.epoch),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    history_path.write_text(
        json.dumps(history.history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    accuracy = history.history["accuracy"][-1]
    print("Entrenamiento CNN completado.")
    print(f"Categorías: {', '.join(class_names)}")
    print(f"Épocas completadas: {len(history.epoch)}")
    print(f"Exactitud final de entrenamiento: {accuracy:.4f}")
    if validation_ds is not None:
        print(f"Exactitud final de validación: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Modelo guardado en: {model_path}")
    print(f"Metadatos guardados en: {metadata_path}")


if __name__ == "__main__":
    main()
