"""Arquitectura convolucional para clasificación de imágenes."""

from __future__ import annotations

import tensorflow as tf


def build_cnn(
    num_classes: int,
    image_height: int,
    image_width: int,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """Crea una CNN compacta con aumento de datos y salida softmax."""
    if num_classes < 2:
        raise ValueError("La CNN necesita al menos dos categorías")

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(image_height, image_width, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="clasificador_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
