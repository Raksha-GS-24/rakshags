# -----------------------------------------
# 🌿 AI Plant Disease Detection (PyTorch)
# -----------------------------------------

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets.folder import default_loader
import cv2
import numpy as np
from pathlib import Path
import os

dataset_path = Path('dataset')
print(f"Subfolders found: {[p.name for p in dataset_path.iterdir() if p.is_dir()]}")

# -----------------------------------------
# 1. Image Preprocessing
# -----------------------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

valid_extensions = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'}
class_names = []
samples = []
for folder in sorted(dataset_path.iterdir()):
    if not folder.is_dir():
        continue
    image_files = [file for file in sorted(folder.iterdir()) if file.is_file() and file.suffix.lower() in valid_extensions]
    if not image_files:
        continue
    class_names.append(folder.name)
    for image_file in image_files:
        samples.append((str(image_file), len(class_names) - 1))

if not samples:
    raise ValueError(f"No valid training images found under {dataset_path}")

class CustomImageDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = default_loader(path)
        if self.transform:
            sample = self.transform(sample)
        return sample, target

print(f"Using classes: {class_names}")
print(f"Total training images: {len(samples)}")

dataset = CustomImageDataset(samples, transform=transform)

train_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

# -----------------------------------------
# 2. CNN Model
# -----------------------------------------
class PlantCNN(nn.Module):
    def __init__(self, num_classes):
        super(PlantCNN, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 30 * 30, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# -----------------------------------------
# 3. Initialize Model
# -----------------------------------------
num_classes = len(class_names)

model = PlantCNN(num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------------------
# 4. Train Model
# -----------------------------------------
epochs = 10

print("Training Started...\n")

for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:

        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

print("\nTraining Completed!\n")

# -----------------------------------------
# 5. Remedies Dictionary
# -----------------------------------------
remedies = {
    "Early_Blight": "Remove infected leaves and use copper fungicide",
    "Late_Blight": "Use fungicide spray and avoid excess moisture",
    "Leaf Spot": "Apply neem oil spray regularly",
    "Powdery_Mildew": "Use sulfur-based fungicide",
    "Rust": "Remove infected leaves and improve air circulation",
    "healthy": "No treatment needed"
}

# -----------------------------------------
# 6. Prediction Function
# -----------------------------------------
def predict_disease(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img.astype(np.float32) / 255.0

    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, pred = torch.max(probabilities, 1)

    pred_index = int(pred.item())
    disease = class_names[pred_index]
    confidence = float(probabilities[0, pred_index].item()) * 100
    remedy = remedies.get(disease, "No specific remedy available")

    result = {
        "disease": disease,
        "confidence": f"{confidence:.2f}%",
        "remedy": remedy
    }

    print("\n🌿 Prediction Result:")
    print("Disease:", result["disease"])
    print("Confidence:", result["confidence"])
    print("Remedy:", result["remedy"])

    return result

# -----------------------------------------
# 7. Run training and test when executed directly
# -----------------------------------------
if __name__ == "__main__":
    print("Training Started...\n")
    epochs = 10

    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

    print("\nTraining Completed!\n")
    torch.save(model.state_dict(), "plant_disease_model.pth")
    torch.save(model.state_dict(), "plant_model.pth")
    print("✓ Model saved as 'plant_disease_model.pth' and 'plant_model.pth'")

    test_image_path = Path(__file__).resolve().parent / "test_leaf.jpg"
    if test_image_path.is_dir():
        test_images = [f for f in sorted(test_image_path.iterdir()) if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}]
        if not test_images:
            raise FileNotFoundError(f"No valid image found in directory: {test_image_path}")
        test_image_path = test_images[0]
    elif not test_image_path.exists():
        raise FileNotFoundError(f"Test image not found: {test_image_path}")

    predict_disease(str(test_image_path))