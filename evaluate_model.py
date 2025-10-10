import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from fusion_model import FusionModel

# ===== Load data =====
audio = np.load("data/audio_features_train.npy")
text = np.load("data/text_features_train.npy")
facial = np.load("data/facial_features_train.npy")

min_len = min(len(audio), len(text), len(facial))
audio, text, facial = audio[:min_len], text[:min_len], facial[:min_len]

# Load labels
df = pd.read_csv("data/MELD.raw/train/train_sent_emo.csv")
labels = df["Emotion"][:min_len]
le = LabelEncoder()
y_true = le.fit_transform(labels)

# ===== Load model =====
model = FusionModel(num_classes=len(le.classes_))
model.load_state_dict(torch.load("models/fusion_model_3mod.pth", map_location=torch.device('cpu')))
model.eval()

# ===== Predict =====
y_pred = []
with torch.no_grad():
    for i in range(len(audio)):
        a = torch.tensor(audio[i], dtype=torch.float32).unsqueeze(0)
        t = torch.tensor(text[i], dtype=torch.float32).unsqueeze(0)
        f = torch.tensor(facial[i], dtype=torch.float32).unsqueeze(0)
        out = model(a, t, f)
        pred = torch.argmax(out, dim=1).item()
        y_pred.append(pred)

# ===== Evaluate =====
acc = accuracy_score(y_true, y_pred)
print(f"✅ Evaluation Accuracy: {acc*100:.2f}%\n")

print("📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

print("📉 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
