
import numpy as np


def predict_energy(model, input_data):
    values = np.asarray(input_data, dtype=float)

    if values.ndim != 1 or len(values) != 3:
        raise ValueError(
            "Expected exactly 3 features: wind speed, "
            "theoretical power, and wind direction."
        )

    if not np.isfinite(values).all():
        raise ValueError("All inputs must be finite numbers.")

    prediction = model.predict(values.reshape(1, -1))
    return float(prediction[0])
