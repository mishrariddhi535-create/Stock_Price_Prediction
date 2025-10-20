import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from sklearn.preprocessing import MinMaxScaler
import pickle
import os

# Ensure model folder exists
if not os.path.exists('model'):
    os.makedirs('model')

# Search for stock_data.csv in current folder
csv_file = None
for file in os.listdir():
    if file.lower() == 'stock_data.csv':
        csv_file = file
        break

if csv_file is None:
    raise FileNotFoundError('stock_data.csv not found in the current folder!')

# Load data
data = pd.read_csv(csv_file)
prices = data['Close'].values.reshape(-1,1)

# Scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_prices = scaler.fit_transform(prices)

# Prepare sequences
X, y = [], []
seq_len = 60
for i in range(seq_len, len(scaled_prices)):
    X.append(scaled_prices[i-seq_len:i, 0])
    y.append(scaled_prices[i, 0])
X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Build LSTM model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X, y, epochs=20, batch_size=32)

# Save model and scaler
model.save('model/stock_model.h5')
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model trained and saved successfully!")