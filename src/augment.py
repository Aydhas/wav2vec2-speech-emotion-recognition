"""
[OPTIONAL ENHANCEMENT -- disabled by default, see README]

Waveform-level augmentation (additive noise / time shift / gain), mirroring
the general `AudioAugmenter` shown in Day 2 Tutorial, Section 11 ("Data
Augmentation for Classification"). That section is presented as a general
technique applicable to audio classification tasks -- it is not part of
the RAVDESS emotion-classification training loop (Task 2) itself, and the
project spec does not require it.

It is kept here only as an opt-in ablation (`--use_augmentation`), off by
default so the baseline run reproduces the tutorial's Task 2 pipeline
exactly.
"""

import torch
import torch.nn as nn


class WaveformAugmenter(nn.Module):
    """Randomly applies additive Gaussian noise, a circular time shift, and
    a random gain to a raw waveform. Each augmentation is applied
    independently with probability 0.5, so a given clip may receive zero,
    some, or all three transformations in a given forward pass.
    """

    def __init__(
        self,
        noise_std: float = 0.05,
        shift_max_fraction: float = 0.1,
        gain_range: tuple = (0.8, 1.2),
        p: float = 0.5,
    ):
        """
        Args:
            noise_std: Standard deviation of additive Gaussian noise, as a
                fraction of the input's unit variance (input is z-score
                normalized -- see forward()). 0.05 was previously tuned
                for raw [-1, 1] amplitude audio and would be negligible
                here; adjusted accordingly.
            shift_max_fraction: Max circular time shift, as a fraction of
                clip length.
            gain_range: (min, max) multiplicative gain factor.
            p: Independent probability of applying each augmentation.
        """
        super().__init__()
        self.noise_std = noise_std
        self.shift_max_fraction = shift_max_fraction
        self.gain_range = gain_range
        self.p = p

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: 1D tensor, shape [samples]. Expected to already be
                zero-mean/unit-variance normalized (see
                `dataset.preprocess_waveform`), NOT raw [-1, 1] amplitude
                audio -- this augmenter runs on the same input the model
                actually sees.

        Returns:
            Augmented 1D tensor of the same shape.
        """
        if torch.rand(1).item() < self.p:
            waveform = waveform + torch.randn_like(waveform) * self.noise_std

        if torch.rand(1).item() < self.p:
            max_shift = int(self.shift_max_fraction * waveform.shape[-1])
            if max_shift > 0:
                shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                waveform = torch.roll(waveform, shift, dims=-1)

        if torch.rand(1).item() < self.p:
            gain = torch.empty(1).uniform_(*self.gain_range).item()
            waveform = waveform * gain

        # No [-1, 1] clamp here: the waveform is z-score normalized (not
        # raw amplitude), so its natural range is unbounded (roughly a
        # few standard deviations). Clamping to [-1, 1] would silently
        # clip most of the signal.
        return waveform
