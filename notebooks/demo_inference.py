"""
Single-clip inference demo.

This is the script to run on-camera for the video demo/prototype
deliverable: it loads the trained checkpoint and predicts the emotion of
a single .wav file, printing a probability distribution over all 7
classes so the "confidence" of the prediction is visible.

Usage:
    python notebooks/demo_inference.py \
        --checkpoint checkpoints/wav2vec2_ser/best_model \
        --wav_path ravdess/Actor_24/03-01-05-02-01-01-24.wav
"""

import argparse

import torch
import torch.nn.functional as F
from transformers import Wav2Vec2ForSequenceClassification

from src.dataset import EMOTION_CLASSES, preprocess_waveform
import torchaudio


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the single-clip demo."""
    parser = argparse.ArgumentParser(description="Predict the emotion of a single speech clip.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--wav_path", type=str, required=True)
    return parser.parse_args()


def predict(checkpoint_path: str, wav_path: str) -> None:
    """Load a checkpoint and print the predicted emotion + full probability
    distribution for a single audio file.

    Args:
        checkpoint_path: Path to a directory saved via model.save_pretrained.
        wav_path: Path to the .wav file to classify.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Wav2Vec2ForSequenceClassification.from_pretrained(checkpoint_path).to(device)
    model.eval()

    waveform, sr = torchaudio.load(wav_path)
    waveform = preprocess_waveform(waveform, sr).unsqueeze(0).to(device)  # [1, samples]

    with torch.no_grad():
        logits = model(input_values=waveform).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu()

    pred_idx = int(probs.argmax())
    print(f"\nFile: {wav_path}")
    print(f"Predicted emotion: {EMOTION_CLASSES[pred_idx]}  (confidence {probs[pred_idx]:.2%})\n")
    print("Full distribution:")
    for label, p in sorted(zip(EMOTION_CLASSES, probs.tolist()), key=lambda x: -x[1]):
        bar = "█" * int(p * 40)
        print(f"  {label:10s} {p:6.2%}  {bar}")


if __name__ == "__main__":
    args = parse_args()
    predict(args.checkpoint, args.wav_path)
