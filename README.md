## Pretrained Checkpoint
Download the fine-tuned Wav2Vec2-SER checkpoint [here](https://drive.google.com/file/d/1GHry5sxMOTHVKBDHCYXR5h92E3t8H2Fu/view?usp=sharing). 
Unpack this zip file into `checkpoints/wav2vec2_ser/best_model/` to run inference.

# Speech Emotion Recognition (SER) — Wav2Vec 2.0 Fine-tuning

Speaker-independent 7-class emotion classification on RAVDESS.

**Design principle: the default run reproduces the course's Day 2 Tutorial
(Task 2 — Emotion Classification) training loop as closely as possible,**
changed only where the project specification explicitly requires a
different choice (Wav2Vec2 architecture on raw waveforms instead of the
tutorial's log-Mel CNN, frozen CNN feature extractor, 7-class taxonomy).
Anything beyond that — extra transformer-layer freezing, waveform
augmentation, LR scheduling — is implemented but **disabled by default**
and clearly marked as an **Optional Enhancement** (see below). Nothing
outside the spec/tutorials runs unless you explicitly ask for it.

## Problem

Classify the *emotional tone* of a speech clip (Angry, Disgust, Fear, Happy,
Neutral, Sad, Surprise) using only acoustic/prosodic information — no text,
no vision. The model must generalize to **unseen speakers**, not just unseen
utterances, which is why the train/test split is done at the *actor* level
(this matches the tutorial's own RAVDESS split).

## Dataset

[RAVDESS](https://zenodo.org/record/1188976) — 1,440 speech-only `.wav`
files from 24 professional actors (12 male, 12 female), 8 original emotion
classes. We merge `calm` into `neutral` to get a cleaner 7-class taxonomy
(this also reduces label ambiguity between "calm" and "neutral", which
annotators frequently confuse).

| Original RAVDESS code | Merged class |
|---|---|
| 01 neutral, 02 calm | `neutral` |
| 03 happy | `happy` |
| 04 sad | `sad` |
| 05 angry | `angry` |
| 06 fearful | `fear` |
| 07 disgust | `disgust` |
| 08 surprised | `surprise` |

## Architecture

`facebook/wav2vec2-base-960h` (pretrained on LibriSpeech, CTC-fine-tuned for
ASR) is repurposed for classification:

```
raw waveform (16kHz, mono)
        │
        ▼
CNN feature encoder      ← FROZEN (preserves low-level acoustic priors)
        │
        ▼
Transformer encoder      ← fine-tuned (optionally: first N layers frozen too)
        │
        ▼
mean-pool over time
        │
        ▼
Linear(hidden_size → 7)  ← classification head, trained from scratch
```

Freezing the CNN feature extractor (and optionally the lower transformer
layers) is the key defence against **catastrophic forgetting**: RAVDESS has
only ~1,150 training clips, which is nowhere near enough to safely update
all ~95M parameters of the base model from scratch.

## Repository layout

```
ser_project/
├── README.md
├── requirements.txt
├── src/
│   ├── dataset.py     # RAVDESS parsing, speaker-independent split, Dataset class
│   ├── model.py        # Wav2Vec2 classifier construction + freezing logic
│   ├── train.py         # training loop / CLI entry point
│   ├── evaluate.py     # accuracy, macro-F1, confusion matrix, report
│   └── utils.py          # seeding, class-weighted sampler, checkpoint I/O
└── notebooks/
    └── demo_inference.ipynb   # loads a checkpoint, predicts on a sample clip
```

## Setup

```bash
pip install -r requirements.txt
```

## Data

Download and unzip the "Audio_Speech_Actors_01-24.zip" from Zenodo into
`./ravdess/`:

```bash
wget https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip -O ravdess.zip
unzip -o ravdess.zip -d ravdess/
```

## What comes from where (verified against source documents)

Every default below was checked against the actual text of the project
spec / Day 2 notebook / Tutorial 4 notebook — not reconstructed from
memory. Where a citation is given, it is a near-verbatim quote or
paraphrase of the source cell.

| Parameter | Value | Source | Citation |
|---|---|---|---|
| Sample rate | 16 kHz | Project spec | "must be precisely resampled to 16 kHz" |
| Mono conversion | channel averaging | Day 2 notebook | `preprocess_pipeline`: `if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0, keepdim=True)` |
| Fixed clip duration | 3.0 s pad/truncate | Day 2 notebook | `RAVDESSDataset.__init__(..., duration_sec=3.0)` |
| 7-class taxonomy (calm→neutral) | — | Project spec | "the original classes are merged into a cleaner 7-class taxonomy" |
| Wav2Vec2 architecture | `facebook/wav2vec2-base-960h` | Project spec | "Wav2Vec 2.0 (`facebook/wav2vec2-base-960h`...) is highly recommended" |
| Freeze CNN feature extractor | True | Project spec | "the CNN feature extractor layers must be explicitly frozen" |
| Classification head | pooling + linear | Project spec | "`Wav2Vec2ForSequenceClassification`... placing a pooling layer and a fully connected linear projection" |
| Optimizer | Adam family | Day 2 notebook, Task 2 | `emo_optimizer = torch.optim.Adam(emo_model.parameters(), lr=1e-3, weight_decay=1e-4)` |
| Weight decay | 1e-4 | Day 2 notebook, Task 2 | same line as above |
| Learning rate | 3e-5 | **Implementation decision** | tutorial's `lr=1e-3` was tuned for a from-scratch `AudioCNN`; no spec/tutorial value exists for fine-tuning a pretrained transformer — see `src/train.py` docstring |
| Batch size | 16 | Day 2 notebook, Task 2 | `rav_train_loader = DataLoader(rav_train, batch_size=16, sampler=rav_sampler, num_workers=2)` |
| Epochs | 8 | Day 2 notebook, Task 2 | `EMO_EPOCHS = 8` |
| WeightedRandomSampler | used | Day 2 notebook, Task 2 | cell comment: `# WeightedRandomSampler for class imbalance`, `rav_sampler = WeightedRandomSampler(sample_weights, ...)` |
| Class-weighted CrossEntropyLoss | used | Day 2 notebook, Task 2 | cell comment: `# Class-weighted loss as a supplement to oversampling`, `emo_criterion = nn.CrossEntropyLoss(weight=weights_tensor...)` |
| Gradient clipping | max-norm 1.0 | Day 2 notebook, shared `train_epoch()` | `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` — used by every task, including Task 2 |
| LR scheduler | **not used** in baseline | Day 2 notebook, Task 2 (absent) | Task 2's loop has no `scheduler.step()` call; only Task 1 (keyword spotting) calls `kw_scheduler.step()` |
| Speaker-independent split (actors 1-20 / 21-24) | used | Day 2 notebook, Task 2 | `train_files = [f for f in all_files if get_actor_id(f) in range(1, 21)]` |
| Metrics: accuracy, macro-F1, weighted-F1 | used | Day 2 notebook, `evaluate_emotion()` | `f1_mac = f1_score(..., average='macro')`, `f1_wtd = f1_score(..., average='weighted')` |
| Wav2Vec2 fine-tuning usage pattern | — | Tutorial 4 | self-supervised encoder + classification-head walkthrough |
| Waveform augmentation | **optional, off** | Day 2 notebook, Sec. 11 (separate) | `class AudioAugmenter` appears under "Data Augmentation for Classification" — a general demo, never applied inside the Task 2 loop |
| Extra transformer-layer freezing | **optional, off** | Not in any source document | no mention in spec, Day 2, or Tutorial 4 |

## Train (baseline)

```bash
python -m src.train \
    --data_root ravdess/ \
    --output_dir checkpoints/wav2vec2_ser
```

This alone reproduces the tutorial's Task 2 loop (adapted to Wav2Vec2 per
the spec) — 8 epochs, batch size 16, weighted sampler, class-weighted loss,
no augmentation, no LR schedule, no extra layer freezing.

## Evaluate

```bash
python -m src.evaluate \
    --data_root ravdess/ \
    --checkpoint checkpoints/wav2vec2_ser/best_model \
    --report_dir reports/
```

Outputs `metrics.json`, `confusion_matrix.png`, and a full
`classification_report` (per-class precision/recall/F1) into `--report_dir`.

## Optional Enhancements (disabled by default)

None of these are required by the project spec or shown in the tutorial's
Task 2 loop — they're implemented as opt-in ablations so the baseline stays
a faithful reproduction. Enable them individually to see whether they help:

```bash
python -m src.train \
    --data_root ravdess/ \
    --output_dir checkpoints/wav2vec2_ser_enhanced \
    --freeze_transformer_layers 4 \
    --use_augmentation \
    --use_scheduler
```

| Flag | What it does | Why it's optional, not baseline |
|---|---|---|
| `--freeze_transformer_layers N` | Additionally freezes the bottom N transformer layers | Spec only requires freezing the CNN feature extractor |
| `--use_augmentation` | Waveform noise / time-shift / gain augmentation | Shown in Tutorial Sec. 11 as a general technique, not applied in the Task 2 RAVDESS loop |
| `--use_scheduler` | Cosine-annealing LR schedule | Tutorial uses this for Task 1 (keyword spotting) only, not Task 2 |

If you use any of these in your final submission, report them explicitly
in your project report as deliberate deviations from the baseline, with
a before/after comparison — don't silently fold them into "the model."

## Expected results

Target: **79–85% held-out accuracy**, macro-F1 in a similar range.
Speaker-independent RAVDESS SER is genuinely hard — the RAVDESS test speakers
were never seen in training, so any accuracy in this band on the *full*
7-class task is a solid, credible result (do not expect >90%; that usually
signals speaker leakage between train/test).

## Notes on why this is hard (see report for details)

- Labels are subjective — actors "perform" emotions, annotators disagree.
- Same lexical content across all emotions (semantically neutral statements)
  removes any linguistic signal, forcing the model to rely purely on
  prosody/paralinguistics.
- Without speaker-independent splitting, models learn to recognize the
  *actor's voice* rather than the *emotion*, inflating accuracy artificially.
