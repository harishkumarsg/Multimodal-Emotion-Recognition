# Multimodal Emotion Recognition (MELD)

A PyTorch model that recognises seven emotions in TV-show dialogue by combining three kinds of information about each utterance: what is said (text), how it is said (audio) and the speaker's face (video frame).

Emotions: anger, disgust, fear, joy, neutral, sadness, surprise.
Dataset: [MELD](https://affective-meld.github.io/) (Poria et al., ACL 2019), built from the TV series *Friends*.

## Results on the MELD test set

Evaluated on MELD's official held-out test split (2,610 utterances), which the model never saw during training.

| | This model | Baseline: always predict "neutral" |
|---|---|---|
| **Weighted F1** | **53.6%** | 31.3% |
| Accuracy | 56.3% | 48.1% |
| Macro F1 | 34.7% | – |

Per-class results:

| Emotion | Precision | Recall | F1 | Test examples |
|---|---|---|---|---|
| anger | 0.402 | 0.304 | 0.347 | 345 |
| disgust | 0.194 | 0.103 | 0.135 | 68 |
| fear | 0.161 | 0.100 | 0.123 | 50 |
| joy | 0.487 | 0.383 | 0.429 | 402 |
| neutral | 0.662 | 0.821 | 0.733 | 1256 |
| sadness | 0.296 | 0.154 | 0.203 | 208 |
| surprise | 0.445 | 0.477 | 0.460 | 281 |

The model clearly beats the majority-class baseline, but it struggles with the rare emotions (fear, disgust, sadness). No face was detected in 607 of the 2,610 test clips; those clips use an all-zero face vector.

**Correction:** an earlier version of this README reported 86% accuracy. That number was measured on the training data, not on unseen data, so it showed how well the model fit its training set rather than how well it generalises. The figures above are the honest test-set results.

## How it works

| Modality | Feature extractor | Size |
|---|---|---|
| Text | DistilBERT (`distilbert-base-uncased`), mean of the last hidden state | 768 |
| Audio | 40 MFCCs from the clip's audio (librosa), averaged over time | 40 |
| Face | FaceNet embedding (DeepFace) of the middle video frame | 128 |

The three vectors are concatenated (936 values) and passed through a small fusion network:
936 → 256 → 128 → 7, with ReLU activations and dropout (0.3).
Training: Adam (learning rate 0.001), cross-entropy loss, batch size 32, 80 epochs on the MELD training split.

## Running it

1. Download MELD and place it under `data/MELD.Raw/` (train, dev and test folders plus the `*_sent_emo.csv` files).
2. Create an environment and install the dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Audio extraction also needs [FFmpeg](https://ffmpeg.org/) on your PATH.
3. Extract training features: `extract_text_features.py`, `extract_audio_features.py`, `extract_facial_features.py`
4. Train: `python train_model.py` (saves `models/fusion_model_3mod.pth`)
5. Evaluate on the test set: `python evaluate_on_test.py` (writes `results/test_metrics.txt`)
6. Optional demo: `streamlit run app.py`

`evaluate_model.py` and `plot_results.py` run on the **training** data. They are useful for checking how well the model fits, but they are not a measure of real performance.

## Limitations and next steps

- **Overfitting:** the model trained for 80 epochs without a validation set. Early stopping on MELD's dev split should help.
- **Class imbalance:** almost half of MELD is "neutral". Class weighting or oversampling could improve the rare emotions.
- **Faces:** one middle frame is used, and about a quarter of test clips had no detected face. Using several frames or a stronger face detector would help.
- **No conversation context:** each utterance is classified on its own, while the best MELD models use the surrounding dialogue.

## Author

Harish Kumar S G, B.Tech Computer Science and Engineering, SRM Institute of Science and Technology, Chennai.
Developed as a team project in 2025.
LinkedIn: [linkedin.com/in/harishkumarsg](https://www.linkedin.com/in/harishkumarsg)
