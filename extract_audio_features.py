import librosa
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import ffmpeg  # <--- new import

def extract_audio_features(video_path):
    try:
        # Extract temporary wav audio from mp4
        tmp_audio = "temp_audio.wav"
        (
            ffmpeg
            .input(video_path)
            .output(tmp_audio, format='wav', acodec='pcm_s16le', ac=1, ar='16000')
            .overwrite_output()
            .run(quiet=True)
        )

        # Load and extract MFCC
        y, sr = librosa.load(tmp_audio, sr=None)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)

        # Remove temporary file
        os.remove(tmp_audio)
        return mfcc
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return np.zeros(40)

# ======= main part =======
base_dir = "data/MELD.raw/train/train_splits"
csv_path = "data/MELD.raw/train/train_sent_emo.csv"

df = pd.read_csv(csv_path)
features = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    file_name = f'dia{row["Dialogue_ID"]}_utt{row["Utterance_ID"]}.mp4'
    file_path = os.path.join(base_dir, file_name)
    
    if os.path.exists(file_path):
        mfcc = extract_audio_features(file_path)
        features.append(mfcc)
    else:
        features.append(np.zeros(40))

np.save("data/audio_features_train.npy", np.array(features))
print("✅ Audio features extracted and saved to data/audio_features_train.npy")
