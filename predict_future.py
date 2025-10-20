import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import os

if not os.path.exists('model/stock_model.h5'):
    raise FileNotFoundError('Model not found! Run train_model.py first.')

# Search for stock_data.csv
csv_file = None
for file in os.listdir():
    if file.lower() == 'stock_data.csv':
        csv_file = file
        break

if csv_file is None:
    raise FileNotFoundError('stock_data.csv not found in the current folder!')

model = load_model('model/stock_model.h5')
with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load data
data = pd.read_csv(csv_file)
prices = data['Close'].values.reshape(-1,1)
scaled_prices = scaler.transform(prices)

seq_len = 60
last_seq = scaled_prices[-seq_len:]
last_seq = np.reshape(last_seq, (1, seq_len, 1))

predicted_scaled = model.predict(last_seq)
predicted_price = scaler.inverse_transform(predicted_scaled)
print(f"Predicted next closing price: {predicted_price[0][0]:.2f}")