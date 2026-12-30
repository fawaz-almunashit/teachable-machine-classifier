"""Measure the accuracy of both models on a folder of labeled photos.

Usage: python evaluate.py photos

The folder needs two subfolders, `cats` and `dogs`.
"""

import argparse
from pathlib import Path

from classify import MODEL_DIR, load_labels, preprocess  # noqa: I001 - sets the Keras version first

import numpy as np
import tensorflow as tf
from PIL import Image

FOLDERS = {"cats": "CAT", "dogs": "DOG"}


def load_photos(root):
    """Return (pixels, true class index) for every photo."""
    labels = load_labels()
    pixels, truth = [], []
    for folder, label in FOLDERS.items():
        for path in sorted((Path(root) / folder).iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                with Image.open(path) as image:
                    pixels.append(preprocess(image))
                truth.append(labels.index(label))
    return np.concatenate(pixels), np.array(truth)


def predict_keras(pixels):
    model = tf.keras.models.load_model(MODEL_DIR / "keras_model.h5", compile=False)
    return model.predict(pixels, verbose=0).argmax(axis=1)


def predict_lite(pixels):
    model = tf.lite.Interpreter(str(MODEL_DIR / "model_quantized.tflite"))
    model.allocate_tensors()
    source = model.get_input_details()[0]["index"]
    target = model.get_output_details()[0]["index"]
    answers = []
    for photo in pixels:
        model.set_tensor(source, photo[np.newaxis])
        model.invoke()
        answers.append(model.get_tensor(target)[0].argmax())
    return np.array(answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", help="folder with the subfolders cats and dogs")
    pixels, truth = load_photos(parser.parse_args().photos)

    print(f"{len(truth):,} photos")
    for name, predict in (("Keras", predict_keras), ("TFLite", predict_lite)):
        correct = predict(pixels) == truth
        parts = [
            f"{label} {correct[truth == index].mean():.1%}"
            for index, label in enumerate(load_labels())
        ]
        print(f"{name}: {correct.mean():.1%} correct ({', '.join(parts)})")


if __name__ == "__main__":
    main()
