"""Classify an image as cat or dog with a Teachable Machine Keras model.

Usage: python classify.py photo.jpg

The preprocessing follows the snippet that Teachable Machine exports with the
model: center crop to 224x224, then scale pixel values to the range [-1, 1].
"""

import argparse
import os
from pathlib import Path

# The model was exported by Keras 2, so TensorFlow must load it with tf-keras.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

MODEL_DIR = Path(__file__).parent / "model"
IMAGE_SIZE = (224, 224)


def load_labels(path=MODEL_DIR / "labels.txt"):
    """Read lines such as "0 DOG" and return the names in index order."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.split(" ", 1)[1].strip() for line in lines if line.strip()]


def preprocess(image):
    """Turn a PIL image into the batch of one that the model expects."""
    image = ImageOps.fit(
        image.convert("RGB"), IMAGE_SIZE, Image.Resampling.LANCZOS
    )
    pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1
    return pixels[np.newaxis, ...]


def classify(path):
    """Return a list of (label, probability), most likely first."""
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_DIR / "keras_model.h5", compile=False)
    with Image.open(path) as image:
        scores = model.predict(preprocess(image), verbose=0)[0]
    ranked = sorted(zip(load_labels(), scores), key=lambda pair: -pair[1])
    return [(label, float(score)) for label, score in ranked]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="path to a JPG or PNG file")
    args = parser.parse_args()

    for label, score in classify(args.image):
        print(f"{label}: {score:.1%}")


if __name__ == "__main__":
    main()
