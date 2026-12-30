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
| Network | MobileNetV2 feature extractor (width 0.35), then a 100-unit dense layer and a softmax over 2 classes |
| Parameters | 538,508 |
| File | `model/keras_model.h5`, 2.4 MB |

Transfer learning is what makes eight images enough for a demo: the MobileNetV2 layers already know how to describe an image, and training only fits the small layers on top.

## Run it

You need Python 3.10 to 3.13.

```bash
git clone https://github.com/fawaz-almunashit/teachable-machine-classifier.git
cd teachable-machine-classifier
pip install -r requirements.txt
python classify.py photo.jpg
```

The program prints both classes with their probabilities, most likely first.

Teachable Machine exports the model in the Keras 2 format, which Keras 3 cannot open. `classify.py` therefore tells TensorFlow to use the `tf-keras` package, so the file loads on current TensorFlow versions.

## Limits

This project shows the workflow and is not a production classifier. With 4 images for each class there is no meaningful accuracy figure, and an image that shows neither animal still gets one of the two labels. A useful version needs hundreds of varied images for each class, a separate test set and an "other" class.

## Files

- `classify.py`: loads the model and classifies one image
- `model/`: the exported model and its labels
- `docs/training-report.pdf`: screenshots of the training, export and first prediction

---

Built by [Fawaz Saeed Al Munashit](https://github.com/fawaz-almunashit) during the Robotics and AI internship at Smart Methods Est., 2026.
