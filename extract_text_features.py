import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModel

# Load pretrained DistilBERT model + tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")

# Load your dataset
csv_path = "data/MELD.raw/train/train_sent_emo.csv"
df = pd.read_csv(csv_path)

# Extract text features
features = []

print("🔹 Extracting text embeddings from Utterance column...")
for text in tqdm(df["Utterance"].fillna("")):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    # Average pooling of the last hidden state
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    features.append(embedding)

# Convert to NumPy and save
features = np.array(features)
np.save("data/text_features_train.npy", features)
print("✅ Text features extracted and saved to data/text_features_train.npy")

