
from flask import Flask, render_template, request
import pickle
import os

from weather_services import get_weather

app = Flask(__name__)

# Load the trained machine learning model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "wind_energy.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


# Manual wind energy prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        wind_speed = float(request.form["wind_speed"])
        theoretical_power = float(request.form["theoretical_power"])
        wind_direction = float(request.form["wind_direction"])

        prediction = model.predict([[
            wind_speed,
            theoretical_power,
            wind_direction
        ]])

        return render_template(
            "index.html",
            prediction=round(float(prediction[0]), 2)
        )

    except Exception as e:
        return render_template("index.html", error=str(e))


# Fetch live weather using a city name
@app.route("/weather", methods=["POST"])
def weather():
    city = request.form.get("city", "").strip()

    if not city:
        return render_template(
            "index.html",
            weather_error="Please enter a city name."
        )

    try:
        weather_data = get_weather(city)

        if weather_data is None:
            return render_template(
                "index.html",
                weather_error="City not found or weather data unavailable. Please check the city name and API key."
            )

        return render_template(
            "index.html",
            weather=weather_data
        )

    except Exception as e:
        return render_template(
            "index.html",
            weather_error="Unable to fetch weather data. Please check your internet connection and API key."
        )


if __name__ == "__main__":
    app.run(debug=True)
