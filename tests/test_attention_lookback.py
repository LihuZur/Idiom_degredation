import numpy as np

from scripts.attention_lookback import lookback


def _offsets(n: int) -> list[tuple[int, int]]:
    return [(2 * i, 2 * i + 1) for i in range(n)]  # token i covers character 2i


def test_lookback_matches_ghosh_eq4_by_hand() -> None:
    # 12 tokens: text = tokens 0..9, span = tokens 6, 7, 8; tokens 10, 11 come after the text
    a = np.zeros((1, 12, 12))
    a[0, 7, 6] = 0.2  # span token 7 -> earlier span token 6
    a[0, 8, 6], a[0, 8, 7] = 0.1, 0.3  # span token 8 -> earlier span tokens
    a[0, 6, 0], a[0, 7, 1], a[0, 8, 5] = 0.5, 0.4, 0.6  # span tokens -> context before the span
    a[0, 10, 7], a[0, 11, 2] = 0.9, 0.8  # tokens after the text -> span / rest of the text
    a[0, 11, 7] = 0.1  # last token -> span
    m = lookback(a, _offsets(12), 0, 20, 12, 17)
    assert m is not None
    assert np.isclose(m["AQQ"][0], (0.0 + 0.2 + 0.4) / 3)  # mean over the 3 span tokens
    assert np.isclose(m["AQC"][0], (0.5 + 0.4 + 0.6) / 3)
    assert np.isclose(m["AUS"][0], (0.9 + 0.1) / 2)
    assert np.isclose(m["AUC"][0], 0.8 / 2)
    assert m["n_before"] == 6
    assert np.isclose(m["S"][0], 0.1)  # answer-position measure from the last row
