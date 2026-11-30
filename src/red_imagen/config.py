"""Configuración del clasificador CNN."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.json"


@dataclass(frozen=True)
class Config:
    train_dir: Path
    test_dir: Path
    image_width: int = 128
    image_height: int = 128
    batch_size: int = 32
    epochs: int = 20
    validation_split: float = 0.2
    seed: int = 42
    learning_rate: float = 0.001
    model_dir: Path = PROJECT_ROOT / "artifacts"


def load_config(path: str | Path | None = None) -> Config:
    """Lee JSON y resuelve sus rutas relativas desde la raíz del proyecto."""
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {config_path}")

    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))

    def resolve(key: str) -> Path:
        value = Path(raw[key])
        return value if value.is_absolute() else PROJECT_ROOT / value

    config = Config(
        train_dir=resolve("train_dir"),
        test_dir=resolve("test_dir"),
        image_width=int(raw.get("image_width", 128)),
        image_height=int(raw.get("image_height", 128)),
        batch_size=int(raw.get("batch_size", 32)),
        epochs=int(raw.get("epochs", 20)),
        validation_split=float(raw.get("validation_split", 0.2)),
        seed=int(raw.get("seed", 42)),
        learning_rate=float(raw.get("learning_rate", 0.001)),
        model_dir=resolve("model_dir"),
    )
    if config.image_width < 8 or config.image_height < 8:
        raise ValueError("image_width e image_height deben ser al menos 8 para las capas de pooling")
    if config.batch_size < 1 or config.epochs < 1:
        raise ValueError("batch_size y epochs deben ser mayores que cero")
    if not 0 <= config.validation_split < 1:
        raise ValueError("validation_split debe estar entre 0 (incluido) y 1 (excluido)")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate debe ser mayor que cero")
    return config
