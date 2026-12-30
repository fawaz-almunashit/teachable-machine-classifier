# Cat and Dog Classifier: from Teachable Machine to Python

A small image classifier taken through the whole workflow: collect samples, train in the browser with Google Teachable Machine, export to Keras and run predictions from Python.

![Prediction in Google Colab](docs/colab-prediction.png)

*First prediction in Google Colab: a cat photo, classified with 99.9% confidence.*

## The model

| | |
| --- | --- |
| Training | Google Teachable Machine, image project |
| Classes | `DOG`, `CAT` |
| Samples | 4 images for each class |
| Input | 224 × 224 RGB, pixel values scaled to −1 to 1 |
| Parameters | 538,508 |
| File | `model/keras_model.h5`, 2.4 MB |

Transfer learning is what makes eight images enough: the MobileNetV2 layers already know how to describe an image, and training only fits the small layers on top.

## From photo to answer

| Step | Output | Parameters |
| --- | --- | --- |
| Crop the center and resize | 224 × 224 × 3 | |
| Scale each pixel: $`x' = x/127.5 - 1`$ | values from −1 to 1 | |
| MobileNetV2 (width 0.35), trained before on ImageNet | 7 × 7 × 1,280 features | 410,208, fixed |
| Average over the 7 × 7 positions | 1,280 numbers | |
| Dense layer with ReLU | 100 numbers | 128,100, trained |
| Dense layer with softmax: $`p_i = e^{z_i} / \sum_j e^{z_j}`$ | 2 probabilities | 200, trained |

In [`classify.py`](classify.py), the preparation is three lines:

```python
image = ImageOps.fit(image.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1
return pixels[np.newaxis, ...]
```

**Smaller file.** [`convert_to_tflite.py`](convert_to_tflite.py) stores each weight $`w`$ as an 8-bit integer $`q = \text{round}(w/s)`$, with one scale $`s`$ for each output channel. The model computes with $`w \approx s\,q`$.

## Result

Both versions of the model were tested on 1,000 photos that were not used in training, 500 cats and 500 dogs from a [public dataset](https://github.com/laxmimerit/dog-cat-full-dataset).

| | Keras model | Quantized TFLite model |
| --- | --- | --- |
| Correct answers | **94.2%** | 93.9% |
| Cats | 92.4% | 91.6% |
| Dogs | 96.0% | 96.2% |
| File size | 2,453 KB | **684 KB** |

Where the Keras model goes wrong:

| | Answer: cat | Answer: dog |
| --- | --- | --- |
| 500 cat photos | **462** | 38 |
| 500 dog photos | 20 | **480** |

It misses a cat almost twice as often as a dog. With only four training images for each class, a few more photos of different cats would help most.

Quantization cuts the file by 72% and costs 0.3 points of accuracy, which makes the model a better fit for a phone or a small robot computer.

## Run it

You need Python 3.10 to 3.13.

```bash
git clone https://github.com/fawaz-almunashit/teachable-machine-classifier.git
cd teachable-machine-classifier
pip install -r requirements.txt
python classify.py photo.jpg
```

The program prints both classes with their probabilities, most likely first.

To repeat the test, put your photos in two folders named `cats` and `dogs`:

```bash
python evaluate.py photos
```

`python convert_to_tflite.py` creates the TFLite file again from the Keras model.

Teachable Machine exports the model in the Keras 2 format, which Keras 3 cannot open. `classify.py` therefore tells TensorFlow to use the `tf-keras` package, so the file loads on current TensorFlow versions.

## Limits

An image that shows neither animal still gets one of the two labels. A production version needs an "other" class and more varied training images for each class.

## Files

- `classify.py`: loads the model and classifies one image
- `evaluate.py`: measures the accuracy of both models on a folder of photos
- `convert_to_tflite.py`: creates the quantized model
- `model/`: the exported model, its labels and the quantized model
- `docs/training-report.pdf`: screenshots of the training, export and first prediction

---

Built by [Fawaz Saeed Al Munashit](https://github.com/fawaz-almunashit) during the Robotics and AI internship at Smart Methods Est., 2026.
