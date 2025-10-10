import torch
import numpy as np
import librosa
from transformers import AutoTokenizer, AutoModel
from train_model import FusionModel
import ffmpeg
import os

# ========== Load model ==========
model = FusionModel()
model.load_state_dict(torch.load("models/fusion_model.pth", map_location=torch.device('cpu')))
model.eval()

# ========== Label map ==========
emotions = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']

# ========== Helper functions ==========
def extract_audio_features(video_path):
    tmp_audio = "temp_demo.wav"
    (
        ffmpeg
        .input(video_path)
        .output(tmp_audio, format='wav', acodec='pcm_s16le', ac=1, ar='16000')
        .overwrite_output()
        .run(quiet=True)
    )
    y, sr = librosa.load(tmp_audio, sr=None)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    os.remove(tmp_audio)
    return mfcc

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = AutoModel.from_pretrained("distilbert-base-uncased")

def extract_text_features(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embedding

# ========== Predict function ==========
def predict_emotion(text, video_path):
    audio_f = extract_audio_features(video_path)
    text_f = extract_text_features(text)

    a = torch.tensor(audio_f, dtype=torch.float32).unsqueeze(0)
    t = torch.tensor(text_f, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        output = model(a, t)
        pred = torch.argmax(output, dim=1).item()
        return emotions[pred]

# ========== Run Demo ==========
if __name__ == "__main__":
    # Example usage
    sample_video = "data/MELD.raw/train/train_splits/dia0_utt1.mp4"
    sample_text = "I'm so happy to see you again!"
    result = predict_emotion(sample_text, sample_video)
    print(f"Predicted Emotion: {result}")

