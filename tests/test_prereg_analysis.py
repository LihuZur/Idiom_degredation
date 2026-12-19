from scripts.prereg_analysis import holm


def test_holm_step_down() -> None:
    # thresholds for 4 tests: 0.0125, 0.0167, 0.025, 0.05; 0.03 > 0.025 stops the procedure
    ps = {"a": 0.012, "b": 0.004, "c": 0.04, "d": 0.03}
    assert holm(ps) == {"b": True, "a": True, "d": False, "c": False}


def test_holm_mnli_newer_models() -> None:
    # the five MNLI per-model p-values: smallest 0.0138 > 0.05 / 5, so none is significant
    ps = {"qwen": 0.0138, "gemma3": 0.0251, "gemma4": 0.0717, "llama3b": 0.3145, "llama8b": 0.43}
    assert not any(holm(ps).values())
