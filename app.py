import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model ONCE at startup
model = load_model("model.h5")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        try:
            # Get form inputs
            bedrooms = float(request.form["bedrooms"])
            bathrooms = float(request.form["bathrooms"])
            size = float(request.form["size"])

            # Prepare input for model
            features = np.array([[bedrooms, bathrooms, size]])

            # Make prediction
            predicted_price = model.predict(features, verbose=0)[0][0]

            # Format output
            prediction = f"Estimated Price: {predicted_price:,.2f}"

        except Exception as e:
            prediction = "Invalid input. Please enter valid numbers."

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
