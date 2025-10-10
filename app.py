import streamlit as st
import torch
import numpy as np
import librosa
import cv2
from transformers import AutoTokenizer, AutoModel
from deepface import DeepFace
from fusion_model import FusionModel
import tempfile
import os

# ========== Load Model ==========
@st.cache_resource
def load_model():
    model = FusionModel(num_classes=7)
    model.load_state_dict(torch.load("models/fusion_model_3mod.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()
emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

# ========== Helper Functions ==========

def extract_audio_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        return mfcc
    except Exception:
        return np.zeros(40)

def extract_facial_features(video_path):
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return np.zeros(128)
        emb = DeepFace.represent(
            img_path=frame,
            model_name="Facenet",
            detector_backend="opencv",
            enforce_detection=False
        )[0]["embedding"]
        return np.array(emb)
    except Exception:
        return np.zeros(128)

def extract_text_features(sentence):
    try:
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model_text = AutoModel.from_pretrained("distilbert-base-uncased")
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model_text(**inputs)
            text_emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        return text_emb
    except Exception:
        return np.zeros(768)

# ========== Streamlit UI ==========

st.title("🎭 Multimodal Emotion Recognition Demo")
st.markdown("Upload a short **video clip** OR enter **text** to predict the emotion.")

uploaded_video = st.file_uploader("🎬 Upload video (.mp4)", type=["mp4"])
input_text = st.text_area("💬 Enter the spoken text here:")

if st.button("🔍 Predict Emotion"):
    if uploaded_video is None and input_text.strip() == "":
        st.warning("Please upload a video or enter some text to continue.")
    else:
        with st.spinner("Extracting features and predicting..."):

            # Default feature vectors (in case something is missing)
            audio_feat = np.zeros(40)
            facial_feat = np.zeros(128)
            text_feat = np.zeros(768)

            # ====== Video Features (if provided) ======
            if uploaded_video is not None:
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                temp_file.write(uploaded_video.read())

                audio_feat = extract_audio_features(temp_file.name)
                facial_feat = extract_facial_features(temp_file.name)

                os.unlink(temp_file.name)
                st.info("🎬 Video features extracted successfully.")

            # ====== Text Features (if provided) ======
            if input_text.strip() != "":
                text_feat = extract_text_features(input_text)
                st.info("💬 Text features extracted successfully.")

            # Convert to tensors
            a = torch.tensor(audio_feat, dtype=torch.float32).unsqueeze(0)
            t = torch.tensor(text_feat, dtype=torch.float32).unsqueeze(0)
            f = torch.tensor(facial_feat, dtype=torch.float32).unsqueeze(0)

            # Predict
            with torch.no_grad():
                out = model(a, t, f)
                pred = torch.argmax(out, dim=1).item()

            st.success(f"🎯 Predicted Emotion: **{emotions[pred].capitalize()}**")

st.markdown("---")
st.caption("🧠 Powered by DeepFace + DistilBERT + PyTorch Fusion Model")
