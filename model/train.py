import os

from tensorflow.keras.models import (
    Sequential,
    load_model
)

from tensorflow.keras.layers import (
    LSTM,
    Dense
)

def train_model(
    X_train,
    y_train
):

    model_path = (
        "model/lstm_model.keras"
    )

    # Load existing model
    if os.path.exists(
        model_path
    ):

        try:

            model = load_model(
                model_path
            )

            return model

        except Exception:

            pass

    # Create model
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
        verbose=1
    )

    # Save model
    model.save(
        model_path
    )

    return model