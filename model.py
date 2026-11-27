from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import os

MODEL_PATH = "digit_mlp.joblib"

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    digits = load_digits()
    X = digits.data
    y = digits.target
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                      solver="adam", max_iter=500, random_state=42,
                      early_stopping=True)
    )
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    return model

_model = load_model()

def predict_digit(pixels):
    return _model.predict_proba(pixels)
