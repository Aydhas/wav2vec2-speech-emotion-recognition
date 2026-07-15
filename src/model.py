"""
Model construction: wraps HuggingFace's Wav2Vec2ForSequenceClassification.

BASELINE (default, matches the project specification exactly):
  - Load `facebook/wav2vec2-base-960h`.
  - Freeze the CNN feature extractor only. This is the one freezing
    requirement stated explicitly in the project brief: "the CNN feature
    extractor layers must be explicitly frozen to preserve basic acoustic
    feature extraction."
  - Add a sequence-classification head (pooling + linear projection to the
    7-dimensional emotion space), also as specified.
  - The transformer encoder is fully trainable. The brief does not ask for
    any additional freezing beyond the CNN encoder, and neither Day 2 nor
    Tutorial 4 freezes transformer layers, so the baseline does not either.

OPTIONAL ENHANCEMENT (off by default -- see README "Optional Enhancements"):
  - `freeze_transformer_layers` additionally freezes the bottom N
    transformer layers. This is a reasonable idea for a small dataset, but
    it is NOT in the project spec or the tutorials, so it defaults to 0
    (disabled) and must be explicitly requested via --freeze_transformer_layers.
"""

from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification


def build_model(
    model_name: str = "facebook/wav2vec2-base-960h",
    num_labels: int = 7,
    freeze_feature_extractor: bool = True,
    freeze_transformer_layers: int = 0,
) -> Wav2Vec2ForSequenceClassification:
    """Build a Wav2Vec2 classifier initialized from a pretrained checkpoint.

    Args:
        model_name: HuggingFace hub ID of the pretrained Wav2Vec2 model.
        num_labels: Number of emotion classes (7 for the merged taxonomy).
        freeze_feature_extractor: If True, freeze the CNN feature encoder.
            This is the baseline behaviour required by the project spec
            and should normally stay True.
        freeze_transformer_layers: [OPTIONAL ENHANCEMENT, default 0/off]
            Number of transformer encoder layers (counting from the
            bottom) to additionally freeze. Not part of the project spec
            or tutorials -- only enable this deliberately, as an ablation.

    Returns:
        A Wav2Vec2ForSequenceClassification model ready for fine-tuning.
    """
    config = Wav2Vec2Config.from_pretrained(model_name, num_labels=num_labels)
    # Mean-pool the transformer's hidden states over time before the
    # classification head (the standard/default pooling mode).
    config.classifier_proj_size = 256

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name, config=config, ignore_mismatched_sizes=True
    )

    # --- Baseline requirement (project spec) ---
    if freeze_feature_extractor:
        model.freeze_feature_encoder()

    # --- Optional enhancement (disabled unless explicitly requested) ---
    if freeze_transformer_layers > 0:
        encoder_layers = model.wav2vec2.encoder.layers
        num_to_freeze = min(freeze_transformer_layers, len(encoder_layers))
        for layer in encoder_layers[:num_to_freeze]:
            for param in layer.parameters():
                param.requires_grad = False

    return model


def build_feature_extractor(
    model_name: str = "facebook/wav2vec2-base-960h",
) -> Wav2Vec2FeatureExtractor:
    """Load the matching Wav2Vec2FeatureExtractor, which handles input
    normalization (zero-mean, unit-variance) to match pretraining.

    Args:
        model_name: HuggingFace hub ID of the pretrained Wav2Vec2 model.

    Returns:
        A Wav2Vec2FeatureExtractor instance.
    """
    return Wav2Vec2FeatureExtractor.from_pretrained(model_name)


def count_trainable_parameters(model) -> dict:
    """Report trainable vs. total parameter counts, useful for sanity
    checking that the freezing strategy took effect as expected.

    Args:
        model: A torch.nn.Module.

    Returns:
        Dict with 'trainable', 'total', and 'trainable_pct' keys.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable": trainable,
        "total": total,
        "trainable_pct": round(100 * trainable / total, 2),
    }
