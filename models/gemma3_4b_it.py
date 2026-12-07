"""Model runner registration: Gemma 3 4B it (instruct version of IdioSteer's Gemma-3-4B; multimodal checkpoint, text part used). Added 2026-12-07 (plan v3 D3: recent Qwen / Llama / Gemma)."""

from models.decoder_runner import DecoderRunner
from models.registry import register_model


@register_model(
    "gemma-3-4b-it",
    hf_repo="google/gemma-3-4b-it",
    revision="093f9f388b31de276ce2de164bdc2081324b9767",
    kind="decoder",
    default_precision="bf16",
)
class Gemma3FourBRunner(DecoderRunner):
    """Runner for gemma-3-4b-it."""
