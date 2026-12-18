
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("waste_model.keras")

# Waste categories
classes = [
    "Cardboard",
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
    "Organic"
]

def classify_waste(image_path):

    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions)
    confidence = np.max(predictions) * 100

    print("Waste Type:", classes[predicted_index])
    print("Confidence:", round(float(confidence), 2), "%")

    return classes[predicted_index], confidence


# Test classification
classify_waste("test_waste.jpg")
