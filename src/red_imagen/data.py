"""Carga imágenes clasificadas en carpetas con tf.keras."""

from __future__ import annotations

import pickle
import tarfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from red_imagen.config import Config


AUTOTUNE = tf.data.AUTOTUNE


def load_directory(
    root: Path,
    config: Config,
    *,
    class_names: list[str] | None = None,
    subset: str | None = None,
    validation_split: float | None = None,
    shuffle: bool = False,
):
    """Carga una carpeta cuyo subdirectorio inmediato identifica cada clase."""
    if not root.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de imágenes: {root}")
    if not any(path.is_dir() for path in root.iterdir()):
        raise ValueError(f"{root} debe contener una subcarpeta por categoría")

    dataset = tf.keras.utils.image_dataset_from_directory(
        root,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(config.image_height, config.image_width),
        batch_size=config.batch_size,
        shuffle=shuffle,
        seed=config.seed,
        validation_split=validation_split,
        subset=subset,
    )
    return dataset.prefetch(AUTOTUNE), list(dataset.class_names)


def load_training_datasets(config: Config):
    """Devuelve entrenamiento, validación y nombres ordenados de las clases."""
    if config.validation_split:
        train_ds, class_names = load_directory(
            config.train_dir,
            config,
            subset="training",
            validation_split=config.validation_split,
            shuffle=True,
        )
        validation_ds, validation_classes = load_directory(
            config.train_dir,
            config,
            class_names=class_names,
            subset="validation",
            validation_split=config.validation_split,
            shuffle=False,
        )
        if validation_classes != class_names:
            raise ValueError("Las categorías de entrenamiento y validación no coinciden")
    else:
        train_ds, class_names = load_directory(
            config.train_dir, config, shuffle=True
        )
        validation_ds = None

    if len(class_names) < 2:
        raise ValueError("Se requieren al menos dos categorías de imágenes")
    return train_ds, validation_ds, class_names


def load_test_dataset(config: Config, class_names: list[str]):
    """Carga prueba respetando el mismo orden de etiquetas usado al entrenar."""
    dataset, _ = load_directory(
        config.test_dir,
        config,
        class_names=class_names,
        shuffle=False,
    )
    return dataset


def load_cifar10():
    """Carga CIFAR-10 con el orden oficial de clases y etiquetas enteras."""
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    # Leer el archivo ya almacenado evita que Keras intente volver a extraerlo
    # en una caché de usuario que puede ser de solo lectura.
    cache_dir = Path.home() / ".keras" / "datasets"
    archives = sorted(
        path for path in cache_dir.glob("cifar-10-batches-py*")
        if path.is_file() and tarfile.is_tarfile(path)
    )
    if archives:
        with tarfile.open(archives[0], "r:*") as archive:
            def read_batch(name: str):
                member = archive.extractfile(f"cifar-10-batches-py/{name}")
                if member is None:
                    raise FileNotFoundError(f"Falta {name} dentro de CIFAR-10")
                batch = pickle.loads(member.read(), encoding="bytes")
                images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                labels = np.asarray(batch[b"labels"], dtype=np.int32)
                return images, labels

            training_batches = [read_batch(f"data_batch_{index}") for index in range(1, 6)]
            train_images = np.concatenate([batch[0] for batch in training_batches])
            train_labels = np.concatenate([batch[1] for batch in training_batches])
            test_images, test_labels = read_batch("test_batch")
    else:
        (train_images, train_labels), (test_images, test_labels) = (
            tf.keras.datasets.cifar10.load_data()
        )
        train_labels = train_labels.reshape(-1).astype("int32")
        test_labels = test_labels.reshape(-1).astype("int32")

    return (
        train_images,
        train_labels,
        test_images,
        test_labels,
        class_names,
    )


def load_cifar10_test_dataset(config: Config):
    """Crea lotes del conjunto oficial de prueba de CIFAR-10."""
    _, _, test_images, test_labels, class_names = load_cifar10()
    dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels))
    dataset = dataset.batch(config.batch_size).prefetch(AUTOTUNE)
    return dataset, class_names
