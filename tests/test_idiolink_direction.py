import numpy as np
import pandas as pd

from analysis.figurative import (
    four_groups,
    group_contrasts,
    perm_p_fast,
    project,
    random_control,
    random_directions,
)
from analysis.interp import perm_diff_p
from augmentation.heldout_idioms import HELDOUT_BANK, IDIOLINK_TRAIN, drop_heldout, is_heldout
from data.figurative import select_idiolink


def test_select_idiolink_keeps_canonical_form_only():
    recs = [
        {
            "id": "a",
            "sentence": "It was Cut and dried by noon.",
            "idiom": "cut and dried",
            "usage": "idiomatic",
        },
        {
            "id": "b",
            "sentence": "The herbs were cut and dried.",
            "idiom": "cut and dried",
            "usage": "literal",
        },
        {
            "id": "c",
            "sentence": "He went to town on it.",
            "idiom": "go to town",
            "usage": "idiomatic",
        },  # inflected
        {
            "id": "d",
            "sentence": "It was cut and dried.",
            "idiom": "cut and dried",
            "usage": "sense",
        },
    ]
    out = select_idiolink(recs)
    assert [r["id"] for r in out] == ["idiolink-a", "idiolink-b"]
    a = out[0]
    assert a["label"] == 1 and a["text"][a["span"][0] : a["span"][1]] == "Cut and dried"
    assert out[1]["label"] == 0


def test_heldout_bank():
    assert len(IDIOLINK_TRAIN) == 22 and len(HELDOUT_BANK) == 16
    assert is_heldout("4369|4370") and is_heldout("7302") and not is_heldout("4891")

    class Entry:
        def __init__(self, m: str) -> None:
            self.midas_ids = m

    assert [i.midas_ids for i in drop_heldout([Entry("4891"), Entry("5751"), Entry("1|7301")])] == [
        "4891"
    ]


def test_perm_p_fast_matches_reference():
    rng = np.random.default_rng(1)
    vals = rng.standard_normal(120)
    grp = np.zeros(120, bool)
    grp[:30] = True
    vals[:30] -= 0.6
    cells = np.array(["m1", "m2", "m3"] * 40)
    fast = perm_p_fast(vals, grp, cells, 3000, np.random.default_rng(0))
    ref = perm_diff_p(vals, grp, cells, 3000, np.random.default_rng(0))
    assert abs(fast - ref) < 0.02


def test_random_directions_are_unit_and_signed():
    rng = np.random.default_rng(0)
    acts = rng.standard_normal((40, 3, 8)).astype(np.float32)
    labels = np.array([1, 0] * 20)
    for v, mid, sd in random_directions(acts, labels, 4):
        assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
        proj = project(acts, v)
        assert (proj[labels == 1].mean(0) >= proj[labels == 0].mean(0)).all()
        assert np.allclose(proj.mean(0), mid, atol=1e-5) and (sd > 0).all()


def _chosen(n_models: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for m in range(n_models):
        for n in range(80):
            group = (
                ("idiom_only_wrong", "literal_only_wrong", "both_wrong")[n % 3]
                if n < 24
                else "both_right"
            )
            rows.append(
                {
                    "model": f"m{m}",
                    "task": "t",
                    "id": str(n),
                    "idiom": f"i{n % 10}",
                    "group": group,
                    "score_idi": (-1.0 if group == "idiom_only_wrong" else 1.0)
                    + 0.1 * rng.standard_normal(),
                    "score_lit": 0.0,
                    "log_freq": float(n % 7),
                    "score_rand0": rng.standard_normal(),
                    "score_rand1": rng.standard_normal(),
                }
            )
    return pd.DataFrame(rows)


def test_four_groups_and_contrasts():
    chosen = _chosen()
    g = four_groups(chosen).set_index(["task", "model"])
    assert (
        g.loc[("t", "m0"), "n_idiom_only_wrong"] == 8 and g.loc[("t", "all"), "n_both_right"] == 112
    )
    assert g.loc[("t", "all"), "mean_idiom_only_wrong"] < g.loc[("t", "all"), "mean_both_right"]
    c = group_contrasts(chosen, n_perm=300)
    pooled = c[(c["model"] == "all") & (c["contrast"] == "idiom_only_wrong - both_right")].iloc[0]
    assert pooled["diff"] < 0 and pooled["p"] < 0.01 and pooled["p_freq"] < 0.01
    lit = c[(c["model"] == "all") & (c["contrast"] == "literal_only_wrong - both_right")].iloc[0]
    assert lit["p"] > 0.05
    ctrl = random_control(chosen, n_perm=300).iloc[0]
    assert ctrl["real_p"] < 0.01 and abs(ctrl["real_diff_sd"]) > ctrl["random_max_abs_diff_sd"]


def test_whitening_recovers_direction_under_massive_activation() -> None:
    """One huge, label-unrelated dimension (Gemma-3 style) hides the signal in raw space; whitening recovers it."""
    from analysis.figurative import cv_auc_by_layer, whiten, whiten_stats  # noqa: PLC0415

    rng = np.random.default_rng(0)
    n, hidden = 400, 64
    labels = np.arange(n) % 2
    acts = rng.normal(size=(n, 1, hidden)).astype(np.float32)
    acts[:, 0, 1:] += 0.4 * labels[:, None]  # weak signal spread over many dimensions
    acts[:, 0, 0] = rng.normal(scale=1e4, size=n)  # massive activation, pure noise
    folds = np.arange(n) % 5
    raw = float(cv_auc_by_layer(acts, labels, folds).mean())
    mu, sd = whiten_stats(acts)
    whit = float(cv_auc_by_layer(whiten(acts, mu, sd), labels, folds).mean())
    assert raw < 0.7
    assert whit > 0.95
