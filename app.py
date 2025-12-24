from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle
import requests
import os
import random

# Disable oneDNN warning
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = Flask(__name__)

# ===============================
# Load trained models
# ===============================
with open("model.pkl", "rb") as f:
    data = pickle.load(f)

model_dis = data["model_dis"]
model_risk = data["model_risk"]
scaler = data["scaler"]
le = data["label_encoder"]

WINDOW_SIZE = 7

# ===============================
# Weather API (Optional)
# ===============================
API_KEY = ""  # optional OpenWeatherMap key

def get_weather(lat, lon):
    if not API_KEY:
        return 30.0, 70.0  # fallback values
    try:
        url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
        )
        r = requests.get(url, timeout=5).json()
        return r["main"]["temp"], r["main"]["humidity"]
    except:
        return 30.0, 70.0

# ===============================
# Routes
# ===============================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_disaster():
    try:
        data_json = request.get_json()
        if not data_json:
            return jsonify({"error": "No input received"}), 400

        LAT = float(data_json["latitude"])
        LON = float(data_json["longitude"])

        temp, humidity = get_weather(LAT, LON)

        # ===============================
        # Feature vector
        # ===============================
        X_new = np.array([[LAT, LON, 10, 2, 5, 5, temp, humidity, 0.5, 1.2, 15]])

        # Sequence shaping
        X_seq = np.repeat(X_new, WINDOW_SIZE, axis=0).reshape(1, WINDOW_SIZE, X_new.shape[1])
        X_seq_scaled = scaler.transform(X_seq.reshape(-1, X_new.shape[1])).reshape(1, WINDOW_SIZE, X_new.shape[1])

        # ===============================
        # Predictions
        # ===============================
        pred_dis_idx = np.argmax(model_dis.predict(X_seq_scaled, verbose=0)[0])
        pred_dis = le.inverse_transform([pred_dis_idx])[0]

        pred_risk = float(model_risk.predict(X_seq_scaled, verbose=0)[0][0])

        # ===============================
        # Precaution + Radius Logic
        # ===============================
        if pred_risk > 0.7:
            precaution = "Evacuate immediately and follow official alerts"
            radius = 40  # km
        elif pred_risk > 0.4:
            precaution = "Stay alert and monitor the situation closely"
            radius = 25
        else:
            precaution = "No immediate threat detected"
            radius = 10

        # ===============================
        # Disaster Epicenter
        # ===============================
        # Option 1: random nearby epicenter for demo
        dis_lat = LAT + random.uniform(-0.2, 0.2)
        dis_lon = LON + random.uniform(-0.2, 0.2)

        # Option 2: uncomment this if you want epicenter exactly at selected location
        # dis_lat, dis_lon = LAT, LON

        # ===============================
        # Final Response
        # ===============================
        return jsonify({
            "disaster": pred_dis,
            "risk": round(pred_risk, 3),
            "precaution": precaution,
            "dis_lat": round(dis_lat, 5),
            "dis_lon": round(dis_lon, 5),
            "radius": radius
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ===============================
# Run app
# ===============================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
