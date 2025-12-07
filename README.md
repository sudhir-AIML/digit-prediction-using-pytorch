# Handwritten Digit Recognizer

A simple, end-to-end Deep Learning project that recognizes handwritten digits (0-9) using a Convolutional Neural Network (CNN) built with **PyTorch**. The project includes a web application for real-time inference using **Streamlit**.

## ✨ Features
- **Custom CNN Architecture**: Trained on the MNIST dataset (~99% accuracy).
- **Interactive UI**: A drawing canvas to draw digits directly in the browser.
- **Real-time Prediction**: Instant feedback with confidence scores and probability graphs.

## 📁 Project Structure
```
├── app.py              # Streamlit web application
├── model.py            # PyTorch model definition (DigitCNN)
├── train.py            # Script for training the model
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+ installed.

### Installation
1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd digit-prediction-dl
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Training the Model
To train the model from scratch, run the training script:
```bash
python train.py
```
This will:
- Download the MNIST dataset (if not present).
- Train the CNN for 5 epochs.
- Evaluate the model.
- Save the trained weights to `digit_model.pth`.

## 🖥️ Running the Application
Once the model is trained (or if you already have `digit_model.pth`), launch the Streamlit app:
```bash
streamlit run app.py
```
The app will open in your default browser at `http://localhost:8501`.

## 🛠️ Technologies
- **PyTorch**: Deep Learning framework.
- **Torchvision**: Computer vision utilities (datasets, transforms).
- **Streamlit**: Web application framework.
- **Streamlit Drawable Canvas**: Component for drawing input.
- **Matplotlib/Numpy/Pillow**: Data processing and visualization.
