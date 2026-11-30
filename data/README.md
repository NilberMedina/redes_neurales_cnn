# Dataset de imágenes

El programa usa una carpeta por categoría y crea etiquetas a partir de sus nombres:

```text
data/
  train/
    categoria_a/imagen_01.jpg
    categoria_b/imagen_02.jpg
  test/
    categoria_a/imagen_03.jpg
    categoria_b/imagen_04.jpg
```

`train` debe tener al menos dos categorías. `test` debe repetir exactamente los nombres de las categorías de entrenamiento y contener ejemplos separados. Para obtener una validación útil, agrega suficientes imágenes por categoría en `train`; la fracción se define en `config.json`.

El cargador lee formatos de imagen admitidos por Keras, convierte el contenido a RGB, redimensiona a las dimensiones configuradas y lo agrupa en lotes. No requiere recortar rostros: las etiquetas representan categorías generales. Para una evaluación honesta, no reutilices en `test` las mismas imágenes de entrenamiento.

Los datos se excluyen de Git mediante `.gitignore`. Incluye solo imágenes que tengas autorización para usar.
