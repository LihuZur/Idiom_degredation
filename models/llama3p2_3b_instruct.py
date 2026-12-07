"""Model runner registration: Llama 3.2 3B Instruct (instruct version of IdioSteer's Llama-3.2-3B). Added 2026-12-07 (plan v3 D3: recent Qwen / Llama / Gemma)."""

from models.decoder_runner import DecoderRunner
from models.registry import register_model


@register_model(
    "llama-3.2-3b-instruct",
    hf_repo="meta-llama/Llama-3.2-3B-Instruct",
    revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
    kind="decoder",
    default_precision="bf16",
)
class Llama32ThreeBRunner(DecoderRunner):
    """Runner for llama-3.2-3b-instruct."""
