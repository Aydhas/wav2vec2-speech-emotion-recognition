"""
Training entry point for the Wav2Vec2-based Speech Emotion Recognition
classifier.

============================== BASELINE ====================================
Running this script with no optional flags reproduces the course's Day 2
Tutorial, Task 2 ("Emotion Classification") training loop as closely as
possible, changing only what the project spec explicitly requires:

  - Architecture: Wav2Vec2ForSequenceClassification instead of the
    tutorial's small AudioCNN (project spec requirement).
  - Input: raw 16kHz mono waveform instead of log-Mel spectrograms
    (project spec requirement -- "unlike spectrogram-based models...").
  - Labels: the project's merged 7-class taxonomy instead of the
    tutorial's raw 8-class RAVDESS labels (project spec requirement).
  - CNN feature extractor frozen (project spec requirement).

Everything else mirrors the tutorial's Task 2 code directly:
  - Speaker-independent split, actors 1-20 train / 21-24 test.
  - WeightedRandomSampler over the training set (tutorial: "WeightedRandomSampler
    for class imbalance").
  - Class-weighted CrossEntropyLoss, weights normalized to sum to num_classes
    (tutorial: `weights_tensor / weights_tensor.sum() * 8`, here * 7).
  - Adam-family optimizer with weight_decay=1e-4 (tutorial's optimizer config).
  - Gradient clipping at max_norm=1.0 (tutorial's shared `train_epoch`).
  - No LR scheduler (the tutorial's Task 2 loop does not use one -- only
    Task 1, keyword spotting, does).
  - No waveform augmentation (the tutorial's Task 2 loop does not use it --
    augmentation is demonstrated separately, in Section 11, as a general
    technique, not applied to any of the three RAVDESS training runs).
  - Metrics: accuracy + macro F1 (tutorial's `evaluate_emotion` function).

One necessary deviation: the tutorial's lr=1e-3 was tuned for a small
AudioCNN trained from scratch and would diverge on a pretrained
transformer. Neither the project spec nor Tutorial 4 specifies a
fine-tuning LR for Wav2Vec2ForSequenceClassification, so a conservative
default (3e-5) is used here as a necessary implementation choice, not an
added "technique" -- override with --lr if your own experiments suggest
otherwise.

========================= OPTIONAL ENHANCEMENTS ============================
Disabled by default. Enable individually via CLI flags. Each is an
established technique but is NOT required by the project spec or shown in
the tutorials for this specific task, so none of them run unless you ask:

  --freeze_transformer_layers N   Freeze N bottom transformer layers too
                                   (spec only requires freezing the CNN).
  --use_augmentation               Waveform noise/shift/gain augmentation
                                   (shown in tutorial Sec. 11, general-purpose,
                                   not part of the Task 2 RAVDESS loop).
  --use_scheduler                  Cosine-annealing LR schedule (tutorial
                                   uses this for Task 1 only, not Task 2).

Usage (baseline):
    python -m src.train --data_root ravdess/ --output_dir checkpoints/wav2vec2_ser

Usage (with optional enhancements):
    python -m src.train --data_root ravdess/ --output_dir checkpoints/wav2vec2_ser \\
        --use_augmentation --use_scheduler --freeze_transformer_layers 4
"""

import argparse
import os
from collections import Counter

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.augment import WaveformAugmenter
from src.dataset import (
    EMOTION_CLASSES,
    NUM_CLASSES,
    RAVDESSSpeechEmotionDataset,
    list_speech_files,
    speaker_independent_split,
)
from src.model import build_feature_extractor, build_model, count_trainable_parameters
from src.utils import build_class_weighted_sampler, compute_class_weights, save_json, set_seed


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train a Wav2Vec2 SER classifier on RAVDESS.")

    baseline = parser.add_argument_group("Baseline (reproduces Day 2 Tutorial, Task 2)")
    baseline.add_argument("--data_root", type=str, required=True,
                           help="Path to the extracted RAVDESS directory (contains Actor_01/...).")
    baseline.add_argument("--output_dir", type=str, default="checkpoints/wav2vec2_ser",
                           help="Where to save the best model checkpoint and training log.")
    baseline.add_argument("--model_name", type=str, default="facebook/wav2vec2-base-960h")
    baseline.add_argument("--epochs", type=int, default=8,
                           help="Tutorial Task 2 uses EMO_EPOCHS = 8.")
    baseline.add_argument("--batch_size", type=int, default=16,
                           help="Tutorial Task 2 DataLoader uses batch_size=16.")
    baseline.add_argument("--lr", type=float, default=3e-5,
                           help="NOT specified in the spec/tutorials for Wav2Vec2 fine-tuning; "
                                "conservative default chosen since the tutorial's lr=1e-3 was "
                                "tuned for a from-scratch CNN, not a pretrained transformer.")
    baseline.add_argument("--weight_decay", type=float, default=1e-4,
                           help="Matches the tutorial's optimizer config.")
    baseline.add_argument("--seed", type=int, default=42)

    enhancements = parser.add_argument_group(
        "Optional Enhancements (all OFF by default -- not in the spec or tutorials)")
    enhancements.add_argument("--freeze_transformer_layers", type=int, default=0,
                               help="[Optional] Additionally freeze N bottom transformer layers. "
                                    "Spec only requires freezing the CNN feature extractor.")
    enhancements.add_argument("--use_augmentation", action="store_true", default=False,
                               help="[Optional] Waveform noise/shift/gain augmentation "
                                    "(Tutorial Sec. 11, not used in the Task 2 loop itself).")
    enhancements.add_argument("--use_scheduler", action="store_true", default=False,
                               help="[Optional] Cosine-annealing LR schedule "
                                    "(tutorial uses this for Task 1 only, not Task 2).")

    return parser.parse_args()


def print_class_distribution(labels) -> None:
    """Print the per-class sample counts for the training split, so the
    decision to use class-weighted sampling/loss is a documented,
    data-driven choice rather than an unexamined default.

    Args:
        labels: Integer class labels for every training sample.
    """
    counts = Counter(labels)
    print("Training class distribution (post speaker-independent split, post 7-class merge):")
    for idx, name in enumerate(EMOTION_CLASSES):
        print(f"    {name:10s}: {counts.get(idx, 0):4d}")


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    """Run one training epoch. Mirrors the tutorial's shared `train_epoch`
    function (grad clipping at max_norm=1.0 included).

    Args:
        model: The Wav2Vec2ForSequenceClassification model.
        loader: Training DataLoader yielding (waveform, label) batches.
        optimizer: Optimizer instance.
        criterion: Loss function (class-weighted CrossEntropyLoss).
        device: torch device.

    Returns:
        Mean training loss over the epoch.
    """
    model.train()
    total_loss, total_samples = 0.0, 0
    for waveforms, labels in tqdm(loader, desc="train", leave=False):
        waveforms, labels = waveforms.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(input_values=waveforms).logits
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * waveforms.size(0)
        total_samples += waveforms.size(0)
    return total_loss / total_samples


@torch.no_grad()
def evaluate_split(model, loader, device) -> dict:
    """Evaluate the model on a held-out split. Mirrors the tutorial's
    `evaluate_emotion` function (accuracy + macro F1 + weighted F1).

    Args:
        model: The Wav2Vec2ForSequenceClassification model.
        loader: DataLoader for the split to evaluate.
        device: torch device.

    Returns:
        Dict with 'accuracy', 'macro_f1', and 'weighted_f1' keys.
    """
    model.eval()
    all_preds, all_labels = [], []
    for waveforms, labels in loader:
        waveforms = waveforms.to(device)
        logits = model(input_values=waveforms).logits
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    return {"accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


def main() -> None:
    """Full training pipeline: data -> model -> train loop -> checkpoint."""
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data ---
    all_files = list_speech_files(args.data_root)
    train_files, test_files = speaker_independent_split(all_files)
    print(f"Train clips: {len(train_files)} | Test clips: {len(test_files)}")

    # [Optional Enhancement] waveform augmentation -- off unless --use_augmentation
    augmenter = WaveformAugmenter() if args.use_augmentation else None
    if args.use_augmentation:
        print("[Optional Enhancement] Waveform augmentation ENABLED.")

    train_ds = RAVDESSSpeechEmotionDataset(train_files, transform=augmenter)
    test_ds = RAVDESSSpeechEmotionDataset(test_files, transform=None)
    print_class_distribution(train_ds.labels())

    # Baseline: WeightedRandomSampler (tutorial's approach for RAVDESS class imbalance)
    sampler = build_class_weighted_sampler(train_ds.labels())
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # --- Model ---
    if args.freeze_transformer_layers > 0:
        print(f"[Optional Enhancement] Freezing {args.freeze_transformer_layers} "
              f"additional bottom transformer layers (not required by spec).")
    model = build_model(
        model_name=args.model_name,
        num_labels=NUM_CLASSES,
        freeze_feature_extractor=True,  # baseline requirement, always on
        freeze_transformer_layers=args.freeze_transformer_layers,
    ).to(device)
    print("Parameter summary:", count_trainable_parameters(model))

    # Baseline: class-weighted CrossEntropyLoss (tutorial's approach)
    class_weights = compute_class_weights(train_ds.labels(), NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )

    # [Optional Enhancement] cosine LR schedule -- off unless --use_scheduler
    scheduler = None
    if args.use_scheduler:
        print("[Optional Enhancement] Cosine-annealing LR schedule ENABLED.")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Train loop with best-checkpoint tracking ---
    os.makedirs(args.output_dir, exist_ok=True)
    best_macro_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        metrics = evaluate_split(model, test_loader, device)
        if scheduler is not None:
            scheduler.step()

        print(
            f"Epoch {epoch:2d} | train_loss {train_loss:.4f} | "
            f"test_acc {metrics['accuracy']:.3f} | test_macro_f1 {metrics['macro_f1']:.3f}"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_path = os.path.join(args.output_dir, "best_model")
            model.save_pretrained(best_path)
            build_feature_extractor(args.model_name).save_pretrained(best_path)
            print(f"  -> New best macro-F1 ({best_macro_f1:.3f}), checkpoint saved to {best_path}")

    save_json({"history": history, "best_macro_f1": best_macro_f1, "args": vars(args)},
               os.path.join(args.output_dir, "training_log.json"))


if __name__ == "__main__":
    main()
