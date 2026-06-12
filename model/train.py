import os
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense
)
from tensorflow.keras.models import load_model

def train_model(
    X_train,
    y_train
):

    if os.path.exists(
        "model/lstm_model.h5"
    ):

        model = load_model(
            "model/lstm_model.h5"
        )

        return model

    model = Sequential()

    model.add(
        LSTM(
            50,
            return_sequences=False,
            input_shape=(
                X_train.shape[1],
                1
            )
        )
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=32,
        verbose=0
    )

    model = load_model(
    "model/lstm_model.keras"
)

    return model