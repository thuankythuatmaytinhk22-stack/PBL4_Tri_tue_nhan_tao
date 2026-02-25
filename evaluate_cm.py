import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report
from model.alzheimers_model import AlzheimerNet
from utils.data_utils import get_data_loaders


def evaluate_with_confusion_matrix(model, test_loader, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix - Alzheimer Detection")
    plt.tight_layout()
    plt.show()

    # Classification report
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))


def main():
    # Paths
    train_dir = "dataset/train"
    test_dir = "dataset/test"
    model_path = "saved_models/alzheimer_model.pth"

    # Load data
    _, test_loader = get_data_loaders(train_dir, test_dir)

    # Class names (ImageFolder auto-sort)
    class_names = test_loader.dataset.classes
    print("Classes:", class_names)

    # Load model
    model = AlzheimerNet(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    print("✅ Model loaded successfully.")

    evaluate_with_confusion_matrix(model, test_loader, class_names)


if __name__ == "__main__":
    main()
