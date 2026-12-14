# Weed Classification Using MobileNetV2 with IoT-Based Data Sharing

## 1. Project Overview

Weed Classification is a deep learning-based web application developed to identify and classify different types of weeds from uploaded plant images.

The project uses the **MobileNetV2** deep learning architecture to classify weed images into nine categories. Flask is used to develop the web application, and SQLite stores prediction history.

MQTT communication is integrated to share weed classification results through a HiveMQ broker using the MQTT Publisher and Subscriber.

## 2. Objectives

- Identify and classify different weed species from images.
- Apply MobileNetV2 for image classification.
- Develop a user-friendly web application using Flask.
- Store prediction results in an SQLite database.
- Share prediction information using MQTT communication.
- Display prediction history and classification results.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning framework |
| MobileNetV2 | Weed image classification |
| Flask | Web application framework |
| HTML, CSS, JavaScript | Frontend development |
| SQLite | Prediction history storage |
| MQTT | IoT-based data communication |
| HiveMQ | MQTT message broker |
| VS Code | Development environment |

## 4. Dataset

The project uses the DeepWeeds dataset.

- Total images: 17,509
- Training images: 10,501
- Validation images: 3,501
- Testing images: 3,507

### Classification Categories

1. Chinee Apple
2. Lantana
3. Parkinsonia
4. Parthenium
5. Prickly Acacia
6. Rubber Vine
7. Siam Weed
8. Snake Weed
9. Negative (No target weed)

## 5. Deep Learning Model

The project uses MobileNetV2 with transfer learning.

### Model Architecture

- Pretrained MobileNetV2 backbone
- Global Average Pooling
- Dropout layer
- Dense layer with 128 neurons and ReLU activation
- Softmax output layer with 9 classes

### Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 82.09% |
| Validation Accuracy | 82.26% |

Note: The confidence score displayed for an individual prediction is the model's softmax output and is not a guarantee of prediction correctness.

## 6. Project Workflow

1. User opens the Weed Classification web application.
2. User uploads a weed image.
3. Flask processes the uploaded image.
4. MobileNetV2 predicts the weed category.
5. The prediction result and confidence score are stored in SQLite.
6. MQTT Publisher sends the prediction details to HiveMQ.
7. HiveMQ forwards the message to the MQTT Subscriber.
8. The user can view previous predictions in the Prediction History page.

## 7. MQTT Communication

The project implements MQTT-based data sharing using three components:

### MQTT Publisher
- Implemented in `mqtt_publisher.py`.
- Sends classification results from the Flask application.

### HiveMQ Broker
- Acts as the MQTT message broker.
- Receives and forwards published messages.

### MQTT Subscriber
- Implemented in `mqtt_subscriber.py`.
- Receives and displays prediction messages.

**MQTT Topic:**

`agriculture/weed/result`

Example message:

```json
{
  "image_filename": "plant_123.jpg",
  "predicted_class": "Lantana",
  "confidence": 92.50
}
```

Note: The current implementation demonstrates software-based MQTT communication. Physical hardware such as ESP32 is planned as a possible future enhancement.

## 8. Project Structure

```text
Weed_Classification_IoT/
│
├── app.py
├── database.py
├── mqtt_publisher.py
├── mqtt_subscriber.py
├── evaluate_model.py
├── train_model.py
├── train_model_v2.py
├── requirements.txt
│
├── model/
│   └── v2_best.keras
│
├── dataset/
│
├── database/
│   └── weed_predictions.db
│
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   └── history.html
│
├── static/
│   └── css/
│       └── style.css
│
├── uploads/
│
└── README.md
```

## 9. Installation and Setup

### Prerequisites

- Python 3.13
- Visual Studio Code
- Internet connection for MQTT broker access
- Required Python packages

### Step 1: Clone or Download the Project

Download the project ZIP and extract it to your computer.

### Step 2: Open the Project Folder

Open the project folder in VS Code.

### Step 3: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 4: Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 6: Run the MQTT Subscriber

Open a separate terminal:

```powershell
python mqtt_subscriber.py
```

### Step 7: Start the Flask Application

In another terminal:

```powershell
python app.py
```

### Step 8: Open the Application

Open your browser and visit:

`http://127.0.0.1:5000`

## 10. Main Features

- Weed image upload
- Deep learning-based weed classification
- Prediction confidence display
- Prediction history
- Dashboard with classification statistics
- SQLite database integration
- MQTT-based prediction data sharing

## 11. Future Enhancements

- ESP32 hardware integration
- LED and buzzer-based weed detection alerts
- LCD display for prediction results
- Cloud deployment
- Mobile application integration
- Improved model performance

## 12. Conclusion

The Weed Classification project combines deep learning, web development, database management and IoT communication to create a weed image classification system.

MobileNetV2 performs image classification, Flask provides the web interface, SQLite manages prediction records, and MQTT enables prediction data sharing through HiveMQ.

The project demonstrates the integration of deep learning and IoT communication for an agricultural application.