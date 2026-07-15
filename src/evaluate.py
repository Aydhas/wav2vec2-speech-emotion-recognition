"""
Standalone evaluation script: loads a trained checkpoint, runs it on the
held-out (speaker-independent) test split, and writes accuracy, macro-F1,
a full per-class classification report, and a confusion matrix plot.

Usage:
    python -m src.evaluate \
        --data_root ravdess/ \
        --checkpoint checkpoints/wav2vec2_ser/best_model \
        --report_dir reports/
"""

import argparse
import os

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import Wav2Vec2ForSequenceClassification

from src.dataset import EMOTION_CLASSES, RAVDESSSpeechEmotionDataset, list_speech_files, speaker_independent_split
from src.utils import save_json


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a trained SER checkpoint.")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="Path to a saved model directory (from model.save_pretrained).")
    parser.add_argument("--report_dir", type=str, default="reports/")
    parser.add_argument("--batch_size", type=int, default=8)
    return parser.parse_args()


@torch.no_grad()
def run_inference(model, loader, device):
    """Run the model over a DataLoader and collect predictions/labels.

    Args:
        model: A loaded Wav2Vec2ForSequenceClassification model.
        loader: DataLoader yielding (waveform, label) batches.
        device: torch device.

    Returns:
        (all_predictions, all_labels) as parallel Python lists.
    """
    model.eval()
    all_preds, all_labels = [], []
    for waveforms, labels in loader:
        waveforms = waveforms.to(device)
        logits = model(input_values=waveforms).logits
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    return all_preds, all_labels


def plot_confusion_matrix(labels, preds, class_names, save_path: str) -> None:
    """Render and save a confusion matrix heatmap.

    Args:
        labels: Ground-truth integer labels.
        preds: Predicted integer labels.
        class_names: Human-readable class names, in label-index order.
        save_path: Where to write the PNG.
    """
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Speech Emotion Recognition — Confusion Matrix (held-out speakers)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def main() -> None:
    """Full evaluation pipeline: load checkpoint -> run inference -> report."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_files = list_speech_files(args.data_root)
    _, test_files = speaker_independent_split(all_files)
    test_ds = RAVDESSSpeechEmotionDataset(test_files, transform=None)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = Wav2Vec2ForSequenceClassification.from_pretrained(args.checkpoint).to(device)

    preds, labels = run_inference(model, test_loader, device)

    accuracy = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    macro_f1 = f1_score(labels, preds, average="macro")
    weighted_f1 = f1_score(labels, preds, average="weighted")
    report_text = classification_report(labels, preds, target_names=EMOTION_CLASSES, zero_division=0)

    print(f"Test accuracy: {accuracy:.3f}")
    print(f"Macro F1:      {macro_f1:.3f}  (primary metric per project spec)")
    print(f"Weighted F1:   {weighted_f1:.3f}")
    print(report_text)

    os.makedirs(args.report_dir, exist_ok=True)
    save_json(
        {"accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
         "num_test_clips": len(test_files)},
        os.path.join(args.report_dir, "metrics.json"),
    )
    with open(os.path.join(args.report_dir, "classification_report.txt"), "w") as f:
        f.write(report_text)
    plot_confusion_matrix(labels, preds, EMOTION_CLASSES,
                           os.path.join(args.report_dir, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
