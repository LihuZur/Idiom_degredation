"""Model runner registration: Gemma 4 E4B it (newer Gemma generation; 4.5B effective, 8B with embeddings; thinking switched off). Added 2026-12-07 (plan v3 D3: recent Qwen / Llama / Gemma)."""

from typing import Any, ClassVar

from models.decoder_runner import DecoderRunner
from models.registry import register_model


@register_model(
    "gemma-4-e4b-it",
    hf_repo="google/gemma-4-E4B-it",
    revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    kind="decoder",
    default_precision="bf16",
)
class Gemma4E4BRunner(DecoderRunner):
    """Runner for gemma-4-e4b-it."""

    CHAT_TEMPLATE_KWARGS: ClassVar[dict[str, Any]] = {"enable_thinking": False}
