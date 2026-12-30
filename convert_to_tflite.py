"""Shrink the Keras model to a quantized TensorFlow Lite file.

Usage: python convert_to_tflite.py
"""

from classify import MODEL_DIR  # noqa: I001 - sets the Keras version first

import tensorflow as tf

SOURCE = MODEL_DIR / "keras_model.h5"
TARGET = MODEL_DIR / "model_quantized.tflite"


def main():
    model = tf.keras.models.load_model(SOURCE, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Stores the weights as 8-bit integers instead of 32-bit floats.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    TARGET.write_bytes(converter.convert())

    before, after = SOURCE.stat().st_size, TARGET.stat().st_size
    print(f"{SOURCE.name}: {before:,} bytes")
    print(f"{TARGET.name}: {after:,} bytes ({after / before - 1:.0%})")


if __name__ == "__main__":
    main()
