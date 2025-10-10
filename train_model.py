import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from tqdm import tqdm
from fusion_model import FusionModel

# ========== Load Data ==========
print("📂 Loading extracted features...")
audio = np.load("data/audio_features_train.npy")
text = np.load("data/text_features_train.npy")
facial = np.load("data/facial_features_train.npy")

# Ensure all have the same number of samples
min_len = min(len(audio), len(text), len(facial))
audio, text, facial = audio[:min_len], text[:min_len], facial[:min_len]

# Load emotion labels
df = pd.read_csv("data/MELD.raw/train/train_sent_emo.csv")
labels = df["Emotion"][:min_len]
le = LabelEncoder()
y = le.fit_transform(labels)

print(f"✅ Loaded {len(y)} samples with {len(np.unique(y))} emotion classes")

# Convert to torch tensors
audio = torch.tensor(audio, dtype=torch.float32)
text = torch.tensor(text, dtype=torch.float32)
facial = torch.tensor(facial, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

# Dataset & loader
dataset = TensorDataset(audio, text, facial, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Initialize model
num_classes = len(np.unique(y))
model = FusionModel(num_classes=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ========== Training ==========
print("🚀 Training started...")
for epoch in range(80):
    total_loss = 0
    correct, total = 0, 0
    for a, t, f, yb in tqdm(loader, desc=f"Epoch {epoch+1}"):
        optimizer.zero_grad()
        outputs = model(a, t, f)  # <-- 3-modality input
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == yb).sum().item()
        total += yb.size(0)

    acc = correct / total * 100
    print(f"Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f} | Accuracy: {acc:.2f}%")

# ========== Save Model ==========
torch.save(model.state_dict(), "models/fusion_model_3mod.pth")
print("✅ Model saved to models/fusion_model_3mod.pth")
