"""
RAVDESS dataset loading for Speech Emotion Recognition.

RAVDESS filenames encode metadata as 7 dash-separated numeric fields, e.g.
`03-01-06-01-02-01-12.wav`:

    modality-vocal_channel-emotion-intensity-statement-repetition-actor

We keep only modality == "03" (audio-only, no video) AND vocal_channel ==
"01" (speech, not song) -- both fields must be checked, since RAVDESS's
song recordings are also released as modality "03" and would otherwise be
silently included if a combined speech+song archive is used. We merge the
original 8 emotion classes into 7 by folding "calm" into "neutral" (see
README for rationale).

The train/test split is done at the ACTOR level (not the clip level) so
that the model is evaluated on genuinely unseen speakers -- this is what
makes the task "speaker-independent" and prevents the model from solving
the task by speaker recognition instead of emotion recognition.
"""

import glob
import os
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

# Original RAVDESS emotion codes -> merged 7-class taxonomy.
# "01" (neutral) and "02" (calm) are merged into a single "neutral" class.
RAVDESS_CODE_TO_MERGED_LABEL = {
    "01": "neutral",
    "02": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

EMOTION_CLASSES: List[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(EMOTION_CLASSES)}
NUM_CLASSES = len(EMOTION_CLASSES)


def get_actor_id(path: str) -> int:
    """Extract the actor ID (1-24) from a RAVDESS filename.

    Args:
        path: Path to a RAVDESS .wav file.

    Returns:
        The actor ID as an integer, e.g. 12 for "...-12.wav".
    """
    return int(os.path.basename(path).split("-")[6].split(".")[0])


def get_emotion_label(path: str) -> str:
    """Extract the merged 7-class emotion label from a RAVDESS filename.

    Args:
        path: Path to a RAVDESS .wav file.

    Returns:
        One of EMOTION_CLASSES.
    """
    code = os.path.basename(path).split("-")[2]
    return RAVDESS_CODE_TO_MERGED_LABEL[code]


def list_speech_files(root_dir: str) -> List[str]:
    """Recursively list all speech .wav files under `root_dir`, excluding
    song recordings.

    RAVDESS filenames encode BOTH modality (field 0: 01=full-AV,
    02=video-only, 03=audio-only) AND vocal channel (field 1: 01=speech,
    02=song) as separate fields. Filtering on modality=="03" alone is
    NOT sufficient to exclude song files -- song recordings are also
    modality "03" when downloaded as audio-only. If your `root_dir`
    contains both the Speech and Song RAVDESS archives (a common case
    when using a combined/mirrored download), filtering on modality
    alone silently pulls in ~1,012 extra song clips.

    This function requires modality=="03" AND vocal_channel=="01" to
    keep only genuine speech-only clips, regardless of what else is
    present in `root_dir`.

    Args:
        root_dir: Root of the extracted RAVDESS archive(s) (contains
            Actor_01/ ... Actor_24/ subfolders).

    Returns:
        Sorted list of speech-only file paths. Should be exactly 1,440
        files for the full RAVDESS speech release (60 clips x 24 actors).
    """
    all_files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    speech_files = []
    for f in all_files:
        fields = os.path.basename(f).split("-")
        modality, vocal_channel = fields[0], fields[1]
        if modality == "03" and vocal_channel == "01":
            speech_files.append(f)
    return sorted(speech_files)


def speaker_independent_split(
    files: List[str],
    train_actors: range = range(1, 21),
    test_actors: range = range(21, 25),
) -> Tuple[List[str], List[str]]:
    """Split files by actor ID so train/test actors never overlap.

    Default split: actors 1-20 train, actors 21-24 (2 male, 2 female)
    held out for test -- matches the ~83%/17% split used in the course
    tutorial.

    Args:
        files: All speech file paths.
        train_actors: Range of actor IDs assigned to training.
        test_actors: Range of actor IDs assigned to testing.

    Returns:
        (train_files, test_files)
    """
    train_files = [f for f in files if get_actor_id(f) in train_actors]
    test_files = [f for f in files if get_actor_id(f) in test_actors]
    return train_files, test_files


def preprocess_waveform(
    waveform: torch.Tensor,
    src_sr: int,
    target_sr: int = 16000,
    target_duration_sec: float = 3.0,
) -> torch.Tensor:
    """Standard acoustic preprocessing: resample -> mono -> pad/truncate ->
    normalize. Wav2Vec2 was pretrained at 16 kHz mono on zero-mean,
    unit-variance normalized input; deviating from any part of this
    (wrong sample rate, un-normalized amplitude, etc.) degrades the
    model's learned acoustic priors and can destabilize fine-tuning.

    The normalization step reproduces exactly what
    `Wav2Vec2FeatureExtractor.__call__` does when `do_normalize=True`
    (its default) -- Tutorial 4 gets this for free by always routing
    audio through `Wav2Vec2Processor(...)` before calling the model.
    Because this dataset loads audio directly via `torchaudio.load`
    instead of going through the processor, the normalization has to be
    applied explicitly here, or the model receives raw [-1, 1] amplitude
    audio it was never trained on -- which is what caused NaN training
    loss in initial runs of this codebase.

    Args:
        waveform: Raw waveform tensor, shape [channels, samples].
        src_sr: Original sample rate of `waveform`.
        target_sr: Target sample rate (16000 for Wav2Vec2).
        target_duration_sec: Fixed clip duration in seconds. Shorter clips
            are zero-padded, longer clips are truncated.

    Returns:
        Tensor of shape [target_sr * target_duration_sec] (1D, mono,
        zero-mean unit-variance normalized).
    """
    if src_sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=target_sr)
        waveform = resampler(waveform)

    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    target_samples = int(target_sr * target_duration_sec)
    n = waveform.shape[-1]
    if n > target_samples:
        waveform = waveform[:, :target_samples]
    elif n < target_samples:
        waveform = F.pad(waveform, (0, target_samples - n))

    waveform = waveform.squeeze(0)  # [target_samples]

    # Zero-mean, unit-variance normalization (matches Wav2Vec2FeatureExtractor
    # with do_normalize=True). eps=1e-7 matches HuggingFace's implementation.
    waveform = (waveform - waveform.mean()) / torch.sqrt(waveform.var() + 1e-7)

    return waveform


class RAVDESSSpeechEmotionDataset(Dataset):
    """PyTorch Dataset that yields (raw_waveform, label_idx) pairs from
    RAVDESS speech files, ready to be fed to a Wav2Vec2FeatureExtractor.
    """

    def __init__(
        self,
        file_list: List[str],
        target_sr: int = 16000,
        target_duration_sec: float = 3.0,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        """
        Args:
            file_list: List of .wav file paths belonging to this split.
            target_sr: Sample rate to resample all audio to.
            target_duration_sec: Fixed clip duration in seconds.
            transform: Optional callable applied to the raw waveform after
                preprocessing (e.g. waveform-level augmentation). Should
                accept and return a 1D tensor.
        """
        self.files = file_list
        self.target_sr = target_sr
        self.target_duration_sec = target_duration_sec
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.files[idx]
        waveform, sr = torchaudio.load(path)
        waveform = preprocess_waveform(
            waveform, sr, self.target_sr, self.target_duration_sec
        )
        if self.transform is not None:
            waveform = self.transform(waveform)
        label = LABEL_TO_IDX[get_emotion_label(path)]
        return waveform, label

    def labels(self) -> List[int]:
        """Return the integer label for every file, without loading audio.
        Useful for building class-weighted samplers cheaply.
        """
        return [LABEL_TO_IDX[get_emotion_label(f)] for f in self.files]
