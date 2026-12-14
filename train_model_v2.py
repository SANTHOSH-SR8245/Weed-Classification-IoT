
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input, GlobalAveragePooling2D, Dropout, Dense
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "dataset" / "DeepWeeds" / "images"
LABEL_DIR = BASE_DIR / "dataset" / "DeepWeeds" / "labels"
MODEL_DIR = BASE_DIR / "model"

TRAIN_CSV = LABEL_DIR / "train_subset0.csv"
VAL_CSV = LABEL_DIR / "val_subset0.csv"

MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

tf.keras.utils.set_random_seed(42)

# 2. Load CSV files
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("Training:", len(train_df))
print("Validation:", len(val_df))

# 3. Image preprocessing
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    return image, label

def create_dataset(df, training=False):
    paths = [
        str(IMAGE_DIR / name)
        for name in df["Filename"]
    ]

    labels = df["Label"].to_numpy(dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(
            len(df),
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

# 4. Build original architecture
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

inputs = Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.2)(x)
x = Dense(128, activation="relu")(x)
outputs = Dense(9, activation="softmax")(x)

model = Model(inputs, outputs)

# 5. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 6. Callbacks
checkpoint_path = MODEL_DIR / "v2_best.keras"

callbacks = [
    ModelCheckpoint(
        str(checkpoint_path),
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

# 7. Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 8. Save final experiment
best_model = tf.keras.models.load_model(checkpoint_path)

final_path = MODEL_DIR / "v2_final.keras"
best_model.save(final_path)

print("\nTRAINING COMPLETED")
print("Best checkpoint:", checkpoint_path)
print("Final model:", final_path)
print("Original model remains unchanged.")
