
import json
import paho.mqtt.client as mqtt

# MQTT broker configuration
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "agriculture/weed/result"


def publish_prediction(image_filename, predicted_class, confidence):

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=""
    )

    try:
        client.connect(BROKER, PORT, 60)
        client.loop_start()

        message = {
            "image_filename": image_filename,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2)
        }

        result = client.publish(
            TOPIC,
            json.dumps(message),
            qos=1
        )

        result.wait_for_publish()

        print("MQTT message published successfully!")
        print("Topic:", TOPIC)
        print("Message:", message)

    except Exception as e:
        print("MQTT publishing error:", e)

    finally:
        client.loop_stop()
        client.disconnect()
