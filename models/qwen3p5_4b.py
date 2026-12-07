"""Model runner registration: Qwen 3.5 4B (instruct with switchable thinking; thinking switched off). Added 2026-12-07 (plan v3 D3: recent Qwen / Llama / Gemma)."""

from typing import Any, ClassVar

from models.decoder_runner import DecoderRunner
from models.registry import register_model


@register_model(
    "qwen3.5-4b",
    hf_repo="Qwen/Qwen3.5-4B",
    revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    kind="decoder",
    default_precision="bf16",
)
class Qwen35FourBRunner(DecoderRunner):
    """Runner for qwen3.5-4b."""

    CHAT_TEMPLATE_KWARGS: ClassVar[dict[str, Any]] = {"enable_thinking": False}
