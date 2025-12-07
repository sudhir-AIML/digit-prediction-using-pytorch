import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import numpy as np
from model import DigitCNN

# ----------------- Configuration -----------------
MODEL_PATH = "digit_model.pth"

# ----------------- Application Title -----------------
st.set_page_config(page_title="Digit Recognizer", page_icon="🔢")
st.title("🔢 Handwritten Digit Recognizer")
st.markdown(
    """
    Draw a single digit (0-9) in the box below and click **Predict** to see the result.
    The model is built using **PyTorch** and trained on the **MNIST** dataset.
"""
)


# ----------------- Model Loading -----------------
@st.cache_resource
def load_model():
    """
    Loads the trained PyTorch model.
    """
    model = DigitCNN()
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
        model.eval()
        return model
    except FileNotFoundError:
        return None


model = load_model()

# ----------------- Sidebar -----------------
st.sidebar.header("About")
st.sidebar.info(
    """
    This app uses a Convolutional Neural Network (CNN) to recognize handwritten digits.
    
    **Tech Stack:**
    - Python
    - PyTorch
    - Streamlit
"""
)

if model is None:
    st.error(
        f"⚠️ Model file `{MODEL_PATH}` not found! Please run `python train.py` to train the model first."
    )
    st.stop()

# ----------------- Drawing Canvas -----------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Draw Here")
    canvas_result = st_canvas(
        fill_color="#000000",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

# ----------------- Prediction Logic -----------------
with col2:
    st.subheader("Prediction")

    if st.button("Predict"):
        if canvas_result.image_data is not None:

            # --- Preprocessing ---
            # Get the image data (RGBA)
            img_data = canvas_result.image_data
            img = Image.fromarray(img_data.astype("uint8"), mode="RGBA")

            # Resize to 28x28 (MNIST standard)
            img = img.resize((28, 28))

            # Convert to Grayscale
            img = img.convert("L")

            # Display what the model sees
            st.image(img, caption="Processed Input (28x28)", width=100)

            # Transform to Tensor
            transform = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
            img_tensor = transform(img).unsqueeze(
                0
            )  # Add batch dimension (1, 1, 28, 28)

            # --- Inference ---
            with torch.no_grad():
                output = model(img_tensor)
                probabilities = torch.nn.functional.softmax(output, dim=1)
                best_prob, predicted_class = torch.max(probabilities, 1)

                predicted_digit = predicted_class.item()
                confidence = best_prob.item() * 100

            # --- Results ---
            st.success(f"Prediction: **{predicted_digit}**")
            st.info(f"Confidence: **{confidence:.2f}%**")

            # Probability Distribution Chart
            st.write("### Probability Distribution")
            chart_data = probabilities[0].numpy()
            st.bar_chart(chart_data)

        else:
            st.warning("Please draw a digit on the canvas first!")

# ----------------- Footer -----------------
st.markdown("---")
st.markdown("Designed with ❤️ by AI Engineer")
