# Clasificación de imágenes con una CNN

Programa académico de reconocimiento de imágenes con una red neuronal convolucional (CNN), TensorFlow y Keras. Aprende características visuales directamente de imágenes etiquetadas y predice una categoría, por ejemplo, animales, frutas, vehículos u objetos.

## Qué hace

- Lee imágenes desde carpetas organizadas por categoría.
- Redimensiona las imágenes y las prepara como RGB.
- Entrena una CNN con capas convolucionales, ReLU, MaxPooling y una salida Softmax.
- Separa una parte del conjunto de entrenamiento para validación y puede detenerse temprano si la pérdida deja de mejorar.
- Evalúa datos reservados y guarda exactitud, precisión, recall, F1 y matriz de confusión.
- Predice una imagen nueva y muestra las categorías más probables.

Esta versión clasifica categorías de imágenes en general, como animales u objetos. Los porcentajes Softmax son puntuaciones del modelo y no garantizan que una predicción sea correcta.

## Requisitos

Python 3.10 o superior. En Windows, usa un entorno virtual:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

TensorFlow puede requerir bastante espacio en disco. No instales OpenCV para este flujo.

## Preparar las imágenes

Cada subcarpeta inmediata es una clase. `train` y `test` deben tener las mismas carpetas con los mismos nombres:

```text
data/
  train/
    gato/
      gato_01.jpg
      gato_02.jpg
    perro/
      perro_01.jpg
      perro_02.jpg
  test/
    gato/
      gato_prueba.jpg
    perro/
      perro_prueba.jpg
```

Usa al menos dos categorías. Guarda ejemplos distintos en `test`: no copies allí imágenes usadas para entrenar. El conjunto `train` necesita varias imágenes de cada categoría para que la partición de validación tenga ejemplos útiles. Se aceptan formatos compatibles con Keras, como JPEG, PNG, BMP y GIF. Más detalles: [`data/README.md`](data/README.md).

## Entrenar, evaluar y predecir

Para entrenar con tu propio dataset, desde la carpeta del proyecto:

```powershell
cnn-entrenar
cnn-evaluar
cnn-predecir "ruta\a\imagen.jpg"
```

El PDF de clase usa CIFAR-10 como ejemplo. También puedes entrenar directamente con ese conjunto estándar (se descargará la primera vez si no está en la caché):

```powershell
cnn-entrenar-cifar10
cnn-evaluar
cnn-predecir "ruta\a\imagen.jpg"
```

También se pueden ejecutar como módulos si no se instalaron los comandos:

```powershell
python -m red_imagen.train
python -m red_imagen.evaluate
python -m red_imagen.predict "ruta\a\imagen.jpg"
```

Para mostrar las cinco mejores categorías:

```powershell
cnn-predecir "ruta\a\imagen.jpg" --top 5
```

El entrenamiento guarda `artifacts/cnn.keras`, `artifacts/metadata.json` y `artifacts/training_history.json`. La evaluación escribe `artifacts/test_metrics.json`. Los archivos generados y el dataset están excluidos de Git.

Se dejó entrenado un ejemplo con CIFAR-10: 8 épocas, 40 000 imágenes de entrenamiento, 10 000 de validación y 10 000 de prueba. La exactitud medida en test fue 64.64% y el F1 macro 63.37%. Las métricas completas están en `artifacts/test_metrics.json`; el modelo está en `artifacts/cnn.keras`.

## Configuración

Edita `config.json` para ajustar:

- `image_width`, `image_height`: resolución a la que se redimensionan las imágenes.
- `batch_size`: ejemplos procesados por lote.
- `epochs`: máximo de épocas de entrenamiento.
- `validation_split`: proporción de `train` reservada para validación; usa `0` para desactivarla.
- `learning_rate`: tasa inicial de aprendizaje de Adam.
- `seed`: semilla para reproducir la división y el orden de carga.
- `train_dir`, `test_dir`, `model_dir`: rutas, relativas a la carpeta del proyecto o absolutas.

## Cómo funciona la CNN

Las convoluciones aprenden filtros para detectar patrones locales, como bordes y texturas. ReLU agrega no linealidad; MaxPooling reduce las dimensiones de los mapas de características; capas más profundas combinan patrones en rasgos de nivel superior. El promedio global y la capa Softmax producen una puntuación para cada categoría. Durante el entrenamiento, backpropagation y descenso del gradiente ajustan los filtros y pesos para reducir la pérdida.

## Alcance y limitaciones

Este proyecto clasifica una imagen según categorías definidas durante el entrenamiento. No localiza objetos dentro de una fotografía ni detecta automáticamente un rostro. Una imagen puede contener varios objetos, pero la red entrega una sola clase principal. El resultado depende de que el dataset represente las imágenes reales que se quieren reconocer.

El PDF de clase presenta convoluciones, filtros, pooling, activaciones y ejemplos didácticos con CIFAR-10. Este programa aplica esos conceptos a un clasificador entrenable con un dataset propio organizado en carpetas.
