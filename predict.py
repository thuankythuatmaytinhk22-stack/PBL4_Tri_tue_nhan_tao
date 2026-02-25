import torch
from torchvision import transforms
from PIL import Image
from model.alzheimers_model import AlzheimerNet
import os

# -------- CONFIG --------
MODEL_PATH = "saved_models/alzheimer_model.pth"
IMAGE_PATH = "single_test/test1.jpg"

CLASS_NAMES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented"
]

# -------- TRANSFORM --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------- LOAD MODEL --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AlzheimerNet(num_classes=4)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# -------- LOAD IMAGE --------
image = Image.open(IMAGE_PATH).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# -------- PREDICT --------
with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

predicted_class = CLASS_NAMES[predicted.item()]

print("================================")
print(f"🧠 Prediction result: {predicted_class}")
print("================================")
