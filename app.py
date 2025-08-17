import plotly
import plotly.graph_objs as go
import json
from flask import Flask, render_template, request
import joblib
import requests

app = Flask(__name__)

# Load your trained flood prediction model
model = joblib.load('flood_model.pkl')

API_KEY = 'c21ae5cee096afe485b2972543808bcd'  # Replace with your actual key
BASE_URL = "http://api.openweathermap.org/data/2.5/weather?"

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        city = request.form["city"]

        # Fetch weather data
        url = f"{BASE_URL}q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url)
        data = response.json()

        if data.get("cod") != 200:
            return render_template("index.html", error="❌ City not found. Please try again.")

        # Extract weather features
        temp = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        weather = data["weather"][0]["description"].title()
        rain = data.get("rain", {}).get("1h", 0)

        # Predict flood risk
        input_data = [[temp, humidity, rain]]
        prediction = model.predict(input_data)[0]
        flood_status = "⚠️ Risk of Flood" if prediction == 1 else "✅ No Flood Risk"

        # Create Plotly chart
        fig = go.Figure(data=[
            go.Bar(name='Rain (mm)', x=['Rainfall'], y=[rain], marker_color='blue'),
            go.Bar(name='Temp (°C)', x=['Temperature'], y=[temp], marker_color='orange'),
            go.Bar(name='Humidity (%)', x=['Humidity'], y=[humidity], marker_color='green')
        ])
        fig.update_layout(title='Weather Parameters', barmode='group')
        graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

        return render_template("index.html",
                               city=city.title(),
                               weather=weather,
                               temperature=round(temp, 1),
                               humidity=humidity,
                               rain=rain,
                               flood_status=flood_status,
                               graphJSON=graphJSON)

    return render_template("index.html")

if __name__ == "__main__":
     app.run(debug=True)