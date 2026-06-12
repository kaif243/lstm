from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense
)

def train_model(
    X_train,
    y_train
):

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
        Dense(
            1
        )
    )

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=32,
        verbose=0
    )

    return model