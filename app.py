from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import io
from model import predict_digit

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No drawing received"}), 400
    try:
        image = Image.open(request.files["image"].stream).convert("L")
        # The browser sends a square canvas. Resize to the 8x8 format
        # used by the scikit-learn digits dataset.
        image = image.resize((8, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.float32)
        # Canvas is white background / black ink; sklearn digits use
        # bright strokes on a dark background.
        pixels = 255.0 - pixels
        pixels = np.clip(pixels / 255.0 * 16.0, 0, 16)
        probabilities = predict_digit(pixels.reshape(1, -1))[0]
        return jsonify({
            "prediction": int(np.argmax(probabilities)),
            "probabilities": [round(float(p) * 100, 2) for p in probabilities]
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    app.run(debug=True)
