import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="LSTM Stock Prediction",
    layout="wide"
)

st.title(
    "📈 Tesla Stock Price Prediction using LSTM"
)

df = load_data()

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head()
)

close_prices = df[
    "Close"
].values.reshape(
    -1,
    1
)

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    close_prices
)

X = []
y = []

window_size = 60

for i in range(
    window_size,
    len(scaled_data)
):

    X.append(
        scaled_data[
            i-window_size:i
        ]
    )

    y.append(
        scaled_data[i]
    )

X = np.array(X)
y = np.array(y)

X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

with st.spinner(
    "Loading/Training LSTM..."
):

    model = train_model(
        X,
        y
    )

predictions = model.predict(
    X,
    verbose=0
)

predictions = scaler.inverse_transform(
    predictions
)

actual = scaler.inverse_transform(
    y.reshape(-1,1)
)

st.subheader(
    "Actual vs Predicted"
)

fig, ax = plt.subplots(
    figsize=(12,6)
)

ax.plot(
    actual,
    label="Actual Price"
)

ax.plot(
    predictions,
    label="Predicted Price"
)

ax.set_title(
    "Tesla Stock Prediction"
)

ax.legend()

st.pyplot(fig)

st.subheader(
    "Next Day Prediction"
)

last_60 = scaled_data[
    -60:
]

last_60 = last_60.reshape(
    1,
    60,
    1
)

next_day = model.predict(
    last_60,
    verbose=0
)

next_day = scaler.inverse_transform(
    next_day
)

st.success(
    f"${next_day[0][0]:.2f}"
)