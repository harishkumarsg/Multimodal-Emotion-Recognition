"""
Honest evaluation of the 3-modality fusion model on MELD's TEST split.

Run from the project folder (C:\\Projects\\Multimodal-Emotion-Recognition)
with the same .venv you used for training:

    python evaluate_on_test.py

It extracts text, audio and facial features for every test utterance in
exactly the same way as your training scripts, saves them to data/, then
evaluates models/fusion_model_3mod.pth and writes results/test_metrics.txt.
If it stops half-way, just run it again: finished feature files are reused.
"""
import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from fusion_model import FusionModel

# ---------- 1. Find the test CSV and the test video folder ----------
CANDIDATE_CSVS = ["data/MELD.Raw/test_sent_emo.csv",
                  "data/MELD.Raw/test/test_sent_emo.csv"]
csv_path = next((p for p in CANDIDATE_CSVS if os.path.exists(p)), None)
if csv_path is None:
    raise SystemExit("Could not find test_sent_emo.csv in data/MELD.Raw/")

def find_video_dir(root="data/MELD.Raw/test"):
    best, best_count = None, 0
    for dirpath, _, files in os.walk(root):
        n = sum(1 for f in files if f.startswith("dia") and f.endswith(".mp4"))
        if n > best_count:
            best, best_count = dirpath, n
    return best, best_count

video_dir, n_videos = find_video_dir()
if video_dir is None:
    raise SystemExit("No test videos (dia*_utt*.mp4) found under data/MELD.Raw/test")

df = pd.read_csv(csv_path)
print(f"Test CSV: {csv_path} ({len(df)} utterances)")
print(f"Test videos: {video_dir} ({n_videos} .mp4 files)")

def video_path(row):
    return os.path.join(video_dir, f'dia{row["Dialogue_ID"]}_utt{row["Utterance_ID"]}.mp4')

def cached(path):
    if os.path.exists(path):
        arr = np.load(path)
        if len(arr) == len(df):
            print(f"Reusing {path}")
            return arr
    return None

# ---------- 2. Text features (same as extract_text_features.py) ----------
TEXT_OUT = "data/text_features_test.npy"
text = cached(TEXT_OUT)
if text is None:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    bert = AutoModel.from_pretrained("distilbert-base-uncased")
    feats = []
    for t in tqdm(df["Utterance"].fillna(""), desc="Text"):
        inputs = tok(t, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            out = bert(**inputs)
        feats.append(out.last_hidden_state.mean(dim=1).squeeze().numpy())
    text = np.array(feats)
    np.save(TEXT_OUT, text)

# ---------- 3. Audio features (same as extract_audio_features.py) ----------
AUDIO_OUT = "data/audio_features_test.npy"
audio = cached(AUDIO_OUT)
if audio is None:
    import librosa
    import ffmpeg

    def mfcc_from_video(path):
        tmp = "temp_audio_test.wav"
        try:
            (ffmpeg.input(path)
                   .output(tmp, format="wav", acodec="pcm_s16le", ac=1, ar="16000")
                   .overwrite_output().run(quiet=True))
            y, sr = librosa.load(tmp, sr=None)
            return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        except Exception as e:
            print(f"Audio error {path}: {e}")
            return np.zeros(40)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Audio"):
        p = video_path(row)
        feats.append(mfcc_from_video(p) if os.path.exists(p) else np.zeros(40))
    audio = np.array(feats)
    np.save(AUDIO_OUT, audio)

# ---------- 4. Facial features (same as extract_facial_features.py) ----------
FACE_OUT = "data/facial_features_test.npy"
facial = cached(FACE_OUT)
if facial is None:
    import cv2
    from deepface import DeepFace

    def face_from_video(path):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return np.zeros(128)
        try:
            return np.array(DeepFace.represent(img_path=frame, model_name="Facenet")[0]["embedding"])
        except Exception:
            return np.zeros(128)

    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Faces"):
        p = video_path(row)
        feats.append(face_from_video(p) if os.path.exists(p) else np.zeros(128))
    facial = np.array(feats)
    np.save(FACE_OUT, facial)

# ---------- 5. Labels: same class order as training ----------
le = LabelEncoder().fit(["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"])
y_true = le.transform(df["Emotion"])

# ---------- 6. Load the trained model and predict ----------
model = FusionModel(num_classes=len(le.classes_))
model.load_state_dict(torch.load("models/fusion_model_3mod.pth", map_location="cpu"))
model.eval()
with torch.no_grad():
    out = model(torch.tensor(audio, dtype=torch.float32),
                torch.tensor(text, dtype=torch.float32),
                torch.tensor(facial, dtype=torch.float32))
    y_pred = out.argmax(dim=1).numpy()

# ---------- 7. Metrics ----------
missing = sum(not os.path.exists(video_path(r)) for _, r in df.iterrows())
no_face = int((np.abs(facial).sum(axis=1) == 0).sum())
no_audio = int((np.abs(audio).sum(axis=1) == 0).sum())
majority = np.full_like(y_true, le.transform(["neutral"])[0])

lines = [
    "MELD TEST SET - 3-modality fusion model",
    f"Utterances: {len(df)} | missing videos: {missing} | no face found: {no_face} | no audio: {no_audio}",
    "",
    f"Accuracy:     {accuracy_score(y_true, y_pred)*100:.2f}%",
    f"Weighted F1:  {f1_score(y_true, y_pred, average='weighted')*100:.2f}%",
    f"Macro F1:     {f1_score(y_true, y_pred, average='macro')*100:.2f}%",
    "",
    "Baseline (always 'neutral'):",
    f"  Accuracy:    {accuracy_score(y_true, majority)*100:.2f}%",
    f"  Weighted F1: {f1_score(y_true, majority, average='weighted')*100:.2f}%",
    "",
    classification_report(y_true, y_pred, target_names=le.classes_, digits=3),
    "Confusion matrix (rows = true, columns = predicted):",
    " ".join(le.classes_),
    str(confusion_matrix(y_true, y_pred)),
]
report = "\n".join(lines)
print("\n" + report)
os.makedirs("results", exist_ok=True)
with open("results/test_metrics.txt", "w", encoding="utf-8") as f:
    f.write(report)
print("\nSaved to results/test_metrics.txt")