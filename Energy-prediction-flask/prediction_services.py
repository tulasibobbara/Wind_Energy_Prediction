import numpy as np

def predict_energy(model, input_data):
    arr = np.array(input_data).reshape(1, -1)
    prediction = model.predict(arr)
    return prediction[0]
