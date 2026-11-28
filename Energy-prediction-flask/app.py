from flask import Flask, request, jsonify, render_template
import pickle
import requests
import numpy as np

from weather_services import get_weather
from prediction_services import predict_energy

# Initialize flask app
app = Flask(__name__)

# Load trained ML model
model = pickle.load(open('wind_energy.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route("/weather", methods=["POST"])
def weather():
    city = request.form.get("city")

    weather_data = {
        "temp": "30°C",
        "humidity": "65%",
        "pressure": "1013 hPa",
        "wind_speed": "6 m/s"
    }

    return render_template("index.html", weather=weather_data)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['inputs']
    output = predict_energy(model, data)
    return jsonify({"energy_prediction": str(output)})

if __name__ == "__main__":
    app.run(debug=True)
