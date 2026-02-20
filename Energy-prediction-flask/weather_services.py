import requests

API_KEY = "your_weather_api_key"

def get_weather(city):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}"

    response = requests.get(url)
    data = response.json()

    weather_info = {
        "city": city,
        "temperature": data['main']['temp'],
        "humidity": data['main']['humidity'],
        "condition": data['weather'][0]['description']
    }

    return weather_info
