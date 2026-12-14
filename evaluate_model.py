
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Project paths
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset" / "DeepWeeds" / "labels" / "test_subset0.csv"
IMAGE_DIR = BASE_DIR / "dataset" / "DeepWeeds" / "images"
MODEL_PATH = BASE_DIR / "model" / "v2_best.keras"# Load trained model and test labels
print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

df = pd.read_csv(CSV_PATH)

y_true = []
y_pred = []
missing = 0

batch_size = 32
images = []
labels = []

print("Starting test evaluation...")

def predict_batch(batch_images, batch_labels):
    batch_images = np.array(batch_images, dtype=np.float32)
    predictions = model.predict(batch_images, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(batch_labels)
    y_pred.extend(predicted_labels.tolist())

for _, row in df.iterrows():
    image_path = IMAGE_DIR / row["Filename"]

    if not image_path.exists():
        missing += 1
        continue

    try:
        img = tf.io.read_file(str(image_path))
        img_array = tf.image.decode_jpeg(img, channels=3)
        img_array = tf.image.resize(img_array, (224, 224))
        img_array = preprocess_input(img_array.numpy())
        images.append(img_array)
        labels.append(int(row["Label"]))

        if len(images) == batch_size:
            predict_batch(images, labels)
            images = []
            labels = []

    except Exception as error:
        print("Skipped:", row["Filename"], error)
        missing += 1

# Process remaining images
if images:
    predict_batch(images, labels)

# Evaluation results
print("\n========== TEST RESULTS ==========")
print("Total test images:", len(df))
print("Successfully evaluated:", len(y_true))
print("Missing or unreadable images:", missing)

print("\nTest Accuracy: {:.2f}%".format(
    accuracy_score(y_true, y_pred) * 100
))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(9)),
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(9))
))

print("\nTest evaluation completed!")

