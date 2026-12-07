"""Model runner registration: Llama 3.1 8B Instruct (instruct version of IdioSteer's Llama-3.1-8B). Added 2026-12-07 (plan v3 D3: recent Qwen / Llama / Gemma)."""

from models.decoder_runner import DecoderRunner
from models.registry import register_model


@register_model(
    "llama-3.1-8b-instruct",
    hf_repo="meta-llama/Llama-3.1-8B-Instruct",
    revision="0e9e39f249a16976918f6564b8830bc894c89659",
    kind="decoder",
    default_precision="bf16",
)
class Llama31EightBRunner(DecoderRunner):
    """Runner for llama-3.1-8b-instruct."""
