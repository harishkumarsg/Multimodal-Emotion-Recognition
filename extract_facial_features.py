import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from deepface import DeepFace

# ===== Helper Function =====
def extract_facial_features(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid_frame = total_frames // 2  # pick a middle frame for better emotion context
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return np.zeros(128)

    try:
        embedding = DeepFace.represent(img_path=frame, model_name="Facenet")[0]["embedding"]
        return np.array(embedding)
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return np.zeros(128)

# ===== Paths =====
csv_path = "data/MELD.raw/train/train_sent_emo.csv"
video_dir = "data/MELD.raw/train/train_splits"
df = pd.read_csv(csv_path)

# ===== Extract =====
features = []
print("🔹 Extracting facial embeddings from video frames...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    file_name = f'dia{row["Dialogue_ID"]}_utt{row["Utterance_ID"]}.mp4'
    video_path = os.path.join(video_dir, file_name)
    if os.path.exists(video_path):
        emb = extract_facial_features(video_path)
    else:
        emb = np.zeros(128)
    features.append(emb)

features = np.array(features)
np.save("data/facial_features_train.npy", features)
print("✅ Facial features saved to data/facial_features_train.npy")

