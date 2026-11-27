# Digit Sketchpad Recognizer

A browser-based digit drawing app with a Flask API and an MLP classifier.

## 1. Requirements
- Python 3.9 or newer
- VS Code (recommended)
- Internet connection for the first-time Python package installation

## 2. Open the project
1. Extract `digit_sketchpad_recognizer.zip`.
2. Open VS Code.
3. Select **File → Open Folder** and choose the extracted `digit_sketchpad_recognizer` folder.
4. Open **Terminal → New Terminal**.

## 3. Create and activate a virtual environment

Windows PowerShell:
```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

Windows Command Prompt:
```bat
py -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the website
```bash
python app.py
```
The first launch trains the MLP model and saves `digit_mlp.joblib`. This can take a little time.

## 6. Open it in your browser
Visit:
http://127.0.0.1:5000

Draw a digit from 0 to 9. The app sends the drawing to the Flask backend and updates the predicted digit and class probabilities. Use **Clear canvas** to start again.

## Project structure
```text
digit_sketchpad_recognizer/
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## How it works
1. HTML Canvas captures mouse/touch pointer strokes.
2. JavaScript exports the canvas as a PNG image.
3. Flask receives the image at `/predict`.
4. Pillow converts it to grayscale and resizes it to 8×8.
5. The preprocessing maps white-background/black-ink pixels to the scikit-learn digits dataset format.
6. The trained MLP returns probabilities for classes 0 through 9.
7. JavaScript displays the predicted class and all ten probability bars.

## Notes and limitations
- This starter project uses the scikit-learn handwritten digits dataset (8×8), not MNIST (28×28). The drawing is resized to match that dataset.
- The probability values are the model's class scores from `predict_proba`; they are not guaranteed to be perfectly calibrated.
- This project implements an MLP classifier. A CNN version can be built using TensorFlow/Keras and MNIST as a next step.
- Keep the terminal running while using the local website. Press `Ctrl+C` to stop the server.
