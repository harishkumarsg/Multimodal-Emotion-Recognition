import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import torch
from fusion_model import FusionModel

# ===== Load data =====
audio = np.load("data/audio_features_train.npy")
text = np.load("data/text_features_train.npy")
facial = np.load("data/facial_features_train.npy")
df = pd.read_csv("data/MELD.raw/train/train_sent_emo.csv")
labels = df["Emotion"]

min_len = min(len(audio), len(text), len(facial))
audio, text, facial, labels = audio[:min_len], text[:min_len], facial[:min_len], labels[:min_len]
le = LabelEncoder()
y_true = le.fit_transform(labels)

# ===== Load model =====
model = FusionModel(num_classes=len(le.classes_))
model.load_state_dict(torch.load("models/fusion_model_3mod.pth", map_location="cpu"))
model.eval()

# ===== Predict =====
y_pred = []
with torch.no_grad():
    for i in range(len(audio)):
        a = torch.tensor(audio[i], dtype=torch.float32).unsqueeze(0)
        t = torch.tensor(text[i], dtype=torch.float32).unsqueeze(0)
        f = torch.tensor(facial[i], dtype=torch.float32).unsqueeze(0)
        pred = torch.argmax(model(a, t, f), dim=1).item()
        y_pred.append(pred)

# ===== Confusion Matrix =====
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix - Multimodal Emotion Recognition")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("results/confusion_matrix_3mod.png", dpi=300)
print("✅ Saved confusion matrix to results/confusion_matrix_3mod.png")

# ===== F1-Bar Chart =====
report = classification_report(y_true, y_pred, target_names=le.classes_, output_dict=True, zero_division=0)
f1_scores = [report[c]['f1-score'] for c in le.classes_]
plt.figure(figsize=(7,4))
sns.barplot(x=le.classes_, y=f1_scores)
plt.title("Per-Class F1 Scores (3-Modality Fusion)")
plt.ylabel("F1-Score")
plt.ylim(0,1)
plt.tight_layout()
plt.savefig("results/f1_scores_3mod.png", dpi=300)
print("✅ Saved F1-score bar chart to results/f1_scores_3mod.png")

