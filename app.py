import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image

# -----------------------------
# Page Title
# -----------------------------
st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 Plant Disease Detection System")

# -----------------------------
# Classes and remedies
# -----------------------------
classes = ["Early_Blight", "healthy", "Late_Blight"]
remedies = {
    "Early_Blight": "Remove infected leaves and use fungicide",
    "Late_Blight": "Avoid moisture and use fungicide spray",
    "healthy": "No treatment needed",
}

# -----------------------------
# Model Definition
# -----------------------------
class PlantCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 30 * 30, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


# -----------------------------
# Load Model
# -----------------------------
model = PlantCNN(len(classes))
model_path = "plant_model.pth"
try:
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    st.success(f"Loaded model from {model_path}")
except Exception as e:
    st.error(f"Could not load model weights from {model_path}: {e}")
    st.warning("Make sure the file exists and is a valid PyTorch checkpoint.")
    st.stop()


# -----------------------------
# Prediction helper
# -----------------------------
def predict_image(image: Image.Image):
    image = image.convert("RGB")
    img = np.array(image)
    img = cv2.resize(img, (128, 128))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, pred = torch.max(probabilities, 1)

    pred_index = int(pred.item())
    disease = classes[pred_index]
    confidence = float(probabilities[0, pred_index].item()) * 100
    remedy = remedies.get(disease, "No specific remedy available")

    return {
        "disease": disease,
        "confidence": f"{confidence:.2f}%",
        "remedy": remedy,
    }


# -----------------------------
# Upload and display
# -----------------------------
uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
    except Exception as e:
        st.error(f"Unable to open image: {e}")
    else:
        st.image(image, caption="Uploaded Image", use_column_width=True)
        result = predict_image(image)

        st.subheader(f"🌱 Disease: {result['disease']}")
        st.write(f"**Confidence:** {result['confidence']}")
        st.success(f"💊 Remedy: {result['remedy']}")

