
import os
import uuid
import sqlite3
import numpy as np
import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    send_from_directory
)

from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from auth import auth, init_auth_db, login_required
from mqtt_publisher import publish_prediction


# -----------------------------------------
# FLASK CONFIGURATION
# -----------------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "change-this-to-a-long-random-secret"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "v2_best.keras"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "uploads"
)

DB_PATH = os.path.join(
    BASE_DIR, "database", "weed_predictions.db"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# Register authentication blueprint
app.register_blueprint(auth)

# Initialize authentication database
init_auth_db()


# -----------------------------------------
# DATABASE FUNCTION
# -----------------------------------------

def save_prediction(image_filename, predicted_class, confidence):

    connection = sqlite3.connect(DB_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO predictions
            (image_filename, predicted_class, confidence)
            VALUES (?, ?, ?)
        """, (
            image_filename,
            predicted_class,
            confidence
        ))

        connection.commit()

    finally:
        connection.close()


# -----------------------------------------
# LOAD TRAINED MODEL
# -----------------------------------------

print("Loading MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# -----------------------------------------
# CLASS NAMES
# -----------------------------------------

CLASS_NAMES = [
    "Chinee apple",
    "Lantana",
    "Parkinsonia",
    "Parthenium",
    "Prickly acacia",
    "Rubber vine",
    "Siam weed",
    "Snake weed",
    "Negative"
]

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# -----------------------------------------
# IMAGE VALIDATION
# -----------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# -----------------------------------------
# WEED PREDICTION
# -----------------------------------------

def predict_weed(image_path):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        (224, 224)
    )

    image = preprocess_input(
        image.numpy()
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    predictions = model.predict(
        image,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    ) * 100

    return CLASS_NAMES[predicted_index], confidence


# -----------------------------------------
# HOME / IMAGE PREDICTION
# -----------------------------------------

@app.route("/", methods=["GET", "POST"])
@login_required
def home():

    prediction = None
    confidence = None
    image_filename = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:

            error = "Please select an image."

        else:

            file = request.files["image"]

            if file.filename == "":

                error = "No image selected."

            elif not allowed_file(file.filename):

                error = "Please upload JPG, JPEG or PNG images."

            else:

                filename = secure_filename(file.filename)

                unique_name = (
                    f"{uuid.uuid4().hex}_{filename}"
                )

                image_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    unique_name
                )

                file.save(image_path)

                try:

                    # Predict weed classification
                    prediction, confidence = predict_weed(
                        image_path
                    )

                    image_filename = unique_name

                    # Save prediction into SQLite
                    save_prediction(
                        image_filename,
                        prediction,
                        confidence
                    )

                    print("Prediction saved to database!")

                    # Publish prediction through MQTT
                    try:

                        publish_prediction(
                            image_filename,
                            prediction,
                            confidence
                        )

                        print("MQTT message published!")

                    except Exception as mqtt_error:

                        print(
                            "MQTT publishing error:",
                            mqtt_error
                        )

                except Exception as e:

                    print("Prediction error:", e)

                    error = "Unable to process this image."

                    if os.path.exists(image_path):
                        os.remove(image_path)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_filename=image_filename,
        error=error
    )


# -----------------------------------------
# PREDICTION HISTORY
# -----------------------------------------

@app.route("/history")
@login_required
def history():

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
        """)

        predictions = cursor.fetchall()

    finally:

        connection.close()

    return render_template(
        "history.html",
        predictions=predictions
    )


# -----------------------------------------
# IOT MONITORING DASHBOARD
# -----------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        cursor = connection.cursor()

        # Total predictions
        cursor.execute("""
            SELECT COUNT(*)
            FROM predictions
        """)

        total_predictions = cursor.fetchone()[0]

        # Weed count
        cursor.execute("""
            SELECT COUNT(*)
            FROM predictions
            WHERE predicted_class != 'Negative'
        """)

        weed_count = cursor.fetchone()[0]

        # Negative count
        cursor.execute("""
            SELECT COUNT(*)
            FROM predictions
            WHERE predicted_class = 'Negative'
        """)

        negative_count = cursor.fetchone()[0]

        # Classification counts
        cursor.execute("""
            SELECT predicted_class, COUNT(*) AS total
            FROM predictions
            GROUP BY predicted_class
            ORDER BY total DESC
        """)

        class_counts = cursor.fetchall()

        # Latest prediction
        cursor.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
            LIMIT 1
        """)

        latest_prediction = cursor.fetchone()

    finally:

        connection.close()

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        weed_count=weed_count,
        negative_count=negative_count,
        class_counts=class_counts,
        latest_prediction=latest_prediction
    )


# -----------------------------------------
# UPLOADED IMAGE DISPLAY
# -----------------------------------------

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# -----------------------------------------
# RUN FLASK APPLICATION
# -----------------------------------------

if __name__ == "__main__":

    app.run(debug=True)
