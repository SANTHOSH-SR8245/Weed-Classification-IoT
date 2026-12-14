
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input, GlobalAveragePooling2D, Dense, Dropout,
    RandomFlip, RandomRotation, RandomZoom, RandomContrast
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "DeepWeeds" / "images"
LABEL_DIR = BASE_DIR / "dataset" / "DeepWeeds" / "labels"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(exist_ok=True)

TRAIN_CSV = LABEL_DIR / "train_subset0.csv"
VAL_CSV = LABEL_DIR / "val_subset0.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 9

STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 15

tf.keras.utils.set_random_seed(42)

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))

# ==========================================
# 2. LOAD DATASET
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

print("\nTraining class distribution:")
print(train_df["Label"].value_counts().sort_index())

# Check image paths
for df in [train_df, val_df]:
    missing = [
        name for name in df["Filename"]
        if not (IMAGE_DIR / name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images are missing. "
            f"Example: {missing[:3]}"
        )

# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def load_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)

    return image, label


def create_dataset(dataframe, training=False):

    paths = [
        str(IMAGE_DIR / filename)
        for filename in dataframe["Filename"]
    ]

    labels = dataframe["Label"].to_numpy(dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(
            buffer_size=len(dataframe),
            seed=42,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)

# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

classes = np.unique(train_df["Label"])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["Label"].to_numpy()
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

print("\nClass weights:", class_weights)

# ==========================================
# 5. BUILD IMPROVED MOBILENETV2
# ==========================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

inputs = Input(shape=(224, 224, 3))

# Data augmentation
x = RandomFlip("horizontal")(inputs)
x = RandomRotation(0.08)(x)
x = RandomZoom(0.10)(x)
x = RandomContrast(0.10)(x)

x = base_model(x, training=False)

x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.35)(x)

outputs = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(inputs, outputs)

# ==========================================
# 6. CALLBACKS
# ==========================================

def get_callbacks(filepath):

    return [
        ModelCheckpoint(
            filepath=str(filepath),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]


stage1_path = MODEL_DIR / "stage1_best.keras"
stage2_path = MODEL_DIR / "stage2_best.keras"

# ==========================================
# 7. STAGE 1 - TRAIN CLASSIFICATION HEAD
# ==========================================

print("\n========== STAGE 1 ==========")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=get_callbacks(stage1_path)
)

# ==========================================
# 8. STAGE 2 - FINE TUNE MOBILENETV2
# ==========================================

print("\n========== STAGE 2 ==========")

base_model.trainable = True

# Freeze early layers and BatchNormalization layers.
for layer in base_model.layers:
    layer.trainable = False

for layer in base_model.layers[-40:]:
    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

print(
    "Trainable MobileNetV2 layers:",
    sum(layer.trainable for layer in base_model.layers)
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=get_callbacks(stage2_path)
)

# ==========================================
# 9. SELECT BEST VALIDATION MODEL
# ==========================================

print("\nComparing validation losses...")

stage1_model = tf.keras.models.load_model(stage1_path)
stage2_model = tf.keras.models.load_model(stage2_path)

_, stage1_loss = stage1_model.evaluate(
    val_ds, verbose=0
)

_, stage2_loss = stage2_model.evaluate(
    val_ds, verbose=0
)

print("Stage 1 validation loss:", stage1_loss)
print("Stage 2 validation loss:", stage2_loss)

if stage2_loss < stage1_loss:
    best_model = stage2_model
    print("Stage 2 selected.")
else:
    best_model = stage1_model
    print("Stage 1 selected.")

final_path = MODEL_DIR / "improved_model.keras"

best_model.save(final_path)

print("\n========== TRAINING COMPLETED ==========")
print("Best validation loss:", min(stage1_loss, stage2_loss))
print("Improved model saved:", final_path)
print("Original trained_model.keras was not modified.")
