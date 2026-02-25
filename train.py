"""
This file contains the main training logic for the Alzheimer's detection model
"""

import torch
from model.alzheimers_model import AlzheimerNet
from utils.data_utils import get_data_loaders
from torch import optim, nn
import os


def train_model(model, train_loader, criterion, optimizer, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{num_epochs}] - Loss: {avg_loss:.4f}")

    return model


def main():
    train_loader, _ = get_data_loaders(
        "dataset/train",
        "dataset/test"
    )

    model = AlzheimerNet(num_classes=4)

    model_path = "saved_models/alzheimer_model.pth"

    # 🔥 LOAD MODEL CŨ NẾU CÓ
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        print("🔁 Loaded existing model, continue training...")
    else:
        print("🆕 Training new model...")

    optimizer = optim.Adam(model.parameters(), lr=0.0005)  # LR nhỏ hơn
    criterion = nn.CrossEntropyLoss()

    trained_model = train_model(
        model,
        train_loader,
        criterion,
        optimizer,
        num_epochs=10   # 👈 TRAIN THÊM 10 EPOCH
    )

    os.makedirs("saved_models", exist_ok=True)
    torch.save(trained_model.state_dict(), model_path)

    print("✅ Model saved successfully")


if __name__ == "__main__":
    main()
