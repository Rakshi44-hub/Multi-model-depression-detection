import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split

# Define paths and parameters
DATA_DIR = os.path.join("data", "spectrograms")  # Where spectrograms are stored
MODEL_PATH = os.path.join("models", "resnet50_depression_3stage.pth")
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate():
  print(f"Using compute device: {DEVICE}")

  # 1. Transforms (must match validation setup from training)
  transform = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
  ])

  # 2. Load dataset
  if not os.path.exists(DATA_DIR):
    print(f"❌ Spectrogram directory not found: {DATA_DIR}")
    return

  dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
  class_names = dataset.classes
  print(f"Classes detected: {class_names}")

  # Split dataset to isolate a test set (e.g., 20% test split)
  test_size = int(0.2 * len(dataset))
  train_size = len(dataset) - test_size
  _, test_dataset = random_split(
      dataset,
      [train_size, test_size],
      generator=torch.Generator().manual_seed(42),
  )

  test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
  print(f"Test dataset size: {len(test_dataset)} images")

  # 3. Load Model Structure & Weights (matching training architecture)
  if not os.path.exists(MODEL_PATH):
    print(f"❌ Model weight file not found at {MODEL_PATH}")
    return

  model = models.resnet50(weights=None)
  num_ftrs = model.fc.in_features
  
  # Matching the sequential block used during training
  model.fc = nn.Sequential(
      nn.Linear(num_ftrs, 256),
      nn.ReLU(),
      nn.Dropout(0.4),
      nn.Linear(256, len(class_names)),
  )

  model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
  model = model.to(DEVICE)
  model.eval()

  # 4. Run Evaluation
  all_preds = []
  all_labels = []

  print("Running evaluation on test set...")
  with torch.no_grad():
    for inputs, labels in test_loader:
      inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
      outputs = model(inputs)
      _, preds = torch.max(outputs, 1)

      all_preds.extend(preds.cpu().numpy())
      all_labels.extend(labels.cpu().numpy())

  # 5. Generate Metrics & Confusion Matrix
  print("\n--- Classification Report ---")
  print(classification_report(all_labels, all_preds, target_names=class_names))

  # Plot Confusion Matrix
  cm = confusion_matrix(all_labels, all_preds)
  plt.figure(figsize=(8, 6))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=class_names,
      yticklabels=class_names,
  )
  plt.xlabel("Predicted Label")
  plt.ylabel("True Label")
  plt.title("Depression Detection - Confusion Matrix")
  plt.tight_layout()

  os.makedirs("outputs", exist_ok=True)
  cm_path = os.path.join("outputs", "confusion_matrix.png")
  plt.savefig(cm_path)
  print(f"📊 Confusion matrix saved successfully to {cm_path}")
  plt.show()


if __name__ == "__main__":
  evaluate()