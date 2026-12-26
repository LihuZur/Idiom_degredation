import numpy as np

from scripts.attention_span import N_CONTROL, masses


def _offsets(n: int) -> list[tuple[int, int]]:
    return [(2 * i, 2 * i + 1) for i in range(n)]  # token i covers character 2i


def test_masses_split_span_context_and_control() -> None:
    attn = np.tile(np.arange(10, dtype=float), (2, 1))  # 2 layers, weight = token index
    m = masses(attn, _offsets(10), 0, 20, 12, 15)  # span = tokens 6, 7; text = tokens 0..9
    assert m is not None
    assert m["n_span"] == 2
    assert m["S"].tolist() == [13.0, 13.0]
    assert m["K"].tolist() == [2.0 + 3 + 4 + 5] * 2  # the 4 tokens before the span
    assert m["C"].tolist() == [sum(range(10)) - 13.0] * 2


def test_control_falls_back_to_tokens_after_span() -> None:
    attn = np.ones((1, 10))
    m = masses(attn, _offsets(10), 0, 20, 2, 3)  # span = token 1, only one token before it
    assert m is not None
    assert m["K"].tolist() == [float(N_CONTROL)]  # tokens 2..5


def test_missing_span_returns_none() -> None:
    assert masses(np.ones((1, 5)), _offsets(5), 0, 10, 40, 41) is None
