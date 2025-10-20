from tensorflow.keras.models import load_model
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'model.h5')

model = load_model(MODEL_PATH)
print("Model loaded successfully!")

input_data = np.array([[100, 105, 98]])
prediction = model.predict(input_data)
print(f"Predicted Close Price: {prediction[0][0]:.2f}")