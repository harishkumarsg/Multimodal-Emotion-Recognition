🎭 Multimodal Emotion Recognition from Text, Audio & Facial Expressions
🧠 A Deep Learning Project for Emotion Understanding through Speech, Text & Face Analysis

Built using PyTorch, DistilBERT, Librosa, and DeepFace

🚀 Overview

This project detects human emotions by combining textual, audio, and visual (facial) information.
The model integrates language meaning, speech tone, and facial expressions to predict one of seven emotions:

😠 Anger • 🤢 Disgust • 😨 Fear • 😄 Joy • 😐 Neutral • 😢 Sadness • 😲 Surprise

It is trained on the MELD dataset and achieves 86.01% accuracy, outperforming many research baselines in multimodal emotion recognition.

🧩 Key Features

🗣️ Audio Emotion Recognition using MFCC features (Librosa)

💬 Text Emotion Understanding using DistilBERT embeddings

😀 Facial Emotion Embeddings using Facenet (DeepFace)

🔗 Feature Fusion Model combining all three modalities (936 features total)

🎯 Achieved 86% Accuracy on the MELD dataset

🌐 Ready for Streamlit Web Deployment

🏗️ Architecture
Input: Video Clip (.mp4) or Text
 ├── Text Extraction (DistilBERT → 768 features)
 ├── Audio Extraction (MFCC → 40 features)
 ├── Facial Embeddings (Facenet → 128 features)
 └── Fusion Network (PyTorch)
      ├── FC1: 936 → 256
      ├── FC2: 256 → 128
      ├── FC3: 128 → 7
Output: Emotion Label

🧠 Model Performance
Metric	Score
Accuracy	86.01%
Macro F1-score	0.81
Weighted F1-score	0.86

Highlights:

Balanced recognition across all 7 emotions

Excellent recall for Anger, Joy, and Neutral

No class imbalance or overfitting observed after 80 epochs

⚙️ Technologies Used
Type	Tools / Libraries
Framework	PyTorch
NLP	HuggingFace Transformers (DistilBERT)
Audio	Librosa
Vision	DeepFace (Facenet)
Visualization	Matplotlib, Seaborn
Interface	Streamlit
Dataset	MELD (Multimodal EmotionLines Dataset)
Programming	Python 3.10+

🧪 How to Run Locally
1️⃣ Clone the Repository
git clone https://github.com/<your-username>/Multimodal-Emotion-Recognition.git
cd Multimodal-Emotion-Recognition

2️⃣ Create and Activate Virtual Environment
python -m venv .venv
.venv\Scripts\activate     # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ (Optional) Train the Model
python train_model.py

5️⃣ Evaluate Performance
python evaluate_model.py

6️⃣ Launch the Web App
streamlit run app.py

📊 Results

Training Summary

Dataset: MELD

Epochs: 80

Optimizer: Adam

Batch Size: 32

Final Accuracy: 86.01%

Macro F1: 0.81

Visualization Outputs

Confusion Matrix (results/confusion_matrix.png)

Accuracy Graph (results/accuracy_curve.png)

🧠 Applications

Virtual AI assistants and chatbots

Emotion-aware customer support

Telemedicine & mental health analysis

Human–robot interaction systems

Online education feedback systems

💡 Future Work

Real-time webcam & microphone inference

Emotion intensity detection

Transformer-based multimodal fusion

Deploy as REST API or Streamlit Cloud app

🧾 References

Dataset: MELD - Multimodal EmotionLines Dataset

Research Papers:

Poria et al., "MELD: A Multimodal Multi-Party Dataset for Emotion Recognition," ACL 2019

Zadeh et al., "Tensor Fusion Network for Multimodal Sentiment Analysis," EMNLP 2017

Libraries:

HuggingFace Transformers

DeepFace

Librosa

PyTorch

✨ Author

👨‍💻 Harish Kumar S G
B.Tech – Computer Science & Engineering
5th Semester | SRM Institute of Science and Technology

📧 Email: harishkumarsg.03@gmail.com

🔗 LinkedIn: linkedin.com/in/harishkumarsg
