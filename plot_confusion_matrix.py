import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
from fusion_model import FusionModel
import torch

# Load saved model and data
audio = np.load("data/audio_features_train.npy")
text = np.load("data/text_features_train.npy")
df = pd.read_csv("data/MELD.raw/train/train_sent_emo.csv")
labels = df["Emotion"]

# Prepare data
min_len = min(len(audio), len(text))
audio, text, labels = audio[:min_len], text[:min_len], labels[:min_len]
le = LabelEncoder()
y_true = le.fit_transform(labels)

# Load model
model = FusionModel()
model.load_state_dict(torch.load("models/fusion_model.pth", map_location=torch.device('cpu')))
model.eval()

# Predict
y_pred = []
with torch.no_grad():
    for i in range(len(audio)):
        a = torch.tensor(audio[i], dtype=torch.float32).unsqueeze(0)
        t = torch.tensor(text[i], dtype=torch.float32).unsqueeze(0)
        out = model(a, t)
        pred = torch.argmax(out, dim=1).item()
        y_pred.append(pred)

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)
emotions = le.classes_

# Plot
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=emotions, yticklabels=emotions)
plt.title("Confusion Matrix - Multimodal Emotion Recognition")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

