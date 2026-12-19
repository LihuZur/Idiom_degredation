"""Interpretability test A (plan v3 O42, 2026-11-20): does the model read our inserted idiom figuratively, and does a
literal reading predict its errors?

Direction: mean-difference between figurative and literal activations at the idiom's last token, unit length
(IdiomSteer §4.1, "MD"), built per model and layer on MAGPIE sentences (`data/figurative.py`), in two contexts:
`bare` (the sentence alone, as IdiomSteer §4.3) and `template` (the sentence inside the model's chat template with a
neutral instruction, like our evaluation prompts).

Validity: idiom-disjoint cross-validation; how well the projection on a direction built from other idioms separates
held-out figurative from literal uses (AUC). Our choice; IdiomSteer reports cross-validated probe accuracy (App. D).

Score: projection of a POC item's activation at the idiom's last token, rescaled so that +1 is the average MAGPIE
figurative use and -1 the average literal use of the same model, layer and context.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis.interp import perm_diff_p


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (Mann-Whitney; ties count half)."""
    pos = labels.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def md_direction(acts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Unit mean-difference direction per layer. acts [n, layers, hidden], labels 1 figurative / 0 literal ->
    [layers, hidden]."""
    pos = labels.astype(bool)
    diff = acts[pos].astype(np.float32).mean(axis=0) - acts[~pos].astype(np.float32).mean(axis=0)
    return diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12)


def whiten_stats(acts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean and standard deviation per layer, [n, layers, hidden] -> two [layers, hidden] arrays.
    Massive-activation dimensions (Gemma-3) otherwise dominate projections and cosines (IdioSteer App. R)."""
    a = acts.astype(np.float32)
    return a.mean(axis=0), np.maximum(a.std(axis=0), 1e-6)


def whiten(acts: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Z-score every dimension with `whiten_stats` (works for [n, layers, hidden] and [layers, hidden])."""
    return ((acts.astype(np.float32) - mu) / sd).astype(np.float32)


def project(acts: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """[n, layers, hidden] x [layers, hidden] -> [n, layers]."""
    return np.einsum("nlh,lh->nl", acts.astype(np.float32), direction)


def idiom_folds(idioms: Sequence[str], k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per sentence; all sentences of an idiom fall in the same fold."""
    types = sorted(set(idioms))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(types))
    fold_of = {types[i]: n % k for n, i in enumerate(order)}
    return np.array([fold_of[i] for i in idioms])


def cv_auc_by_layer(acts: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """[folds, layers] AUC of held-out projections, directions built on the other folds' idioms."""
    out = []
    for f in np.unique(folds):
        test = folds == f
        v = md_direction(acts[~test], labels[~test])
        proj = project(acts[test], v)
        out.append([auc(proj[:, layer], labels[test]) for layer in range(proj.shape[1])])
    return np.array(out)


def scale_reference(
    acts: np.ndarray, labels: np.ndarray, direction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per layer: midpoint and half-gap of the figurative and literal mean projections (for the +1 / -1 scale)."""
    proj = project(acts, direction)
    pos = labels.astype(bool)
    fig, lit = proj[pos].mean(axis=0), proj[~pos].mean(axis=0)
    return (fig + lit) / 2, np.maximum((fig - lit) / 2, 1e-12)


def rescale(proj: np.ndarray, mid: np.ndarray, half: np.ndarray) -> np.ndarray:
    return (proj - mid) / half


def best_layers(validity: pd.DataFrame) -> pd.DataFrame:
    """Per model: the context and layer with the highest mean held-out AUC (chosen on MAGPIE only, never on POC)."""
    idx = validity.groupby("model")["auc_mean"].idxmax()
    return validity.loc[
        idx, ["model", "context", "layer", "depth", "auc_mean", "auc_min"]
    ].reset_index(drop=True)


def depth_table(validity: pd.DataFrame) -> pd.DataFrame:
    v = validity.copy()
    v["depth_bin"] = pd.cut(
        v["depth"],
        [0, 0.25, 0.5, 0.75, 1.0001],
        right=False,
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
    )
    table = v.pivot_table(
        index=["model", "context"],
        columns="depth_bin",
        values="auc_mean",
        aggfunc="max",
        observed=True,
    )
    return table.reset_index()


def at_best(scores: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """POC scores at each model's chosen context and layer."""
    keys = best[["model", "context", "layer"]]
    return scores.merge(keys, on=["model", "context", "layer"], how="inner")


def group_tests(chosen: pd.DataFrame, n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Idiom score of items wrong only with the idiom (and, as control, wrong only with the literal version) vs items
    right in both; labels permuted within model and task. Hypothesis: idiom-only errors have lower (more literal)
    scores; literal-only errors should not."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for flip in ("idiom_only_wrong", "literal_only_wrong"):
        for task in [*sorted(chosen["task"].unique()), "all"]:
            sel = chosen[chosen["group"].isin([flip, "both_right"])]
            if task != "all":
                sel = sel[sel["task"] == task]
            in_group = np.asarray(sel["group"] == flip, dtype=bool)
            if in_group.sum() == 0 or (~in_group).sum() == 0:
                continue
            vals = np.asarray(sel["score_idi"], dtype=float)
            cells = np.asarray(sel["model"].astype(str) + "|" + sel["task"].astype(str))
            out.append(
                {
                    "flip": flip,
                    "task": task,
                    "n_flip": int(in_group.sum()),
                    "n_both_right": int((~in_group).sum()),
                    "score_flip": vals[in_group].mean(),
                    "score_both_right": vals[~in_group].mean(),
                    "p_perm": perm_diff_p(vals, in_group, cells, n_perm, rng),
                }
            )
    return pd.DataFrame(out)


def score_vs_pgold(chosen: pd.DataFrame) -> pd.DataFrame:
    """Spearman of the idiom score with the p_gold drop (literal - idiomatic), per task and pooled, after centring
    both within model and task. Hypothesis: negative (more literal reading, bigger drop)."""
    d = chosen.dropna(subset=["pg_lit", "pg_idi", "score_idi"]).copy()
    d["drop"] = d["pg_lit"].astype(float) - d["pg_idi"].astype(float)
    for c in ("drop", "score_idi"):
        d[c + "_c"] = d[c] - d.groupby(["model", "task"])[c].transform("mean")
    rows: list[dict[str, Any]] = []
    for task in [*sorted(d["task"].unique()), "all"]:
        sel = cast(pd.DataFrame, d if task == "all" else d[d["task"] == task])
        x, y = cast(pd.Series, sel["score_idi_c"]), cast(pd.Series, sel["drop_c"])
        rho = float(x.corr(y, method="spearman"))
        rows.append({"task": task, "n": len(sel), "rho_score_vs_pgold_drop": rho})
    return pd.DataFrame(rows)


# --- Four pair groups (plan v3 D1, 2026-12-07) and controls -----------------------------------------------------------

N_RANDOM = 10
ALPHA = 0.05
GROUP_ORDER = ("both_right", "idiom_only_wrong", "literal_only_wrong", "both_wrong")
CONTRASTS = (
    ("idiom_only_wrong", "both_right"),
    ("literal_only_wrong", "both_right"),
    ("idiom_only_wrong", "literal_only_wrong"),
)


def random_directions(
    acts: np.ndarray, labels: np.ndarray, n: int, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """`n` random unit directions per layer (control), each with a reference scale from the direction sentences:
    centre = mean projection, unit = its standard deviation (a random direction has no figurative / literal gap to
    scale by). Signed so the figurative mean is above the literal one, as for the real direction."""
    rng = np.random.default_rng(seed)
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pos = labels.astype(bool)
    for _ in range(n):
        v = rng.standard_normal(acts.shape[1:]).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        proj = project(acts, v)
        sign = np.where(proj[pos].mean(axis=0) >= proj[~pos].mean(axis=0), 1.0, -1.0).astype(
            np.float32
        )
        v *= sign[:, None]
        proj *= sign
        out.append((v, proj.mean(axis=0), np.maximum(proj.std(axis=0), 1e-12)))
    return out


def perm_p_fast(
    values: np.ndarray,
    in_group: np.ndarray,
    cells: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    """Same test as `analysis.interp.perm_diff_p` (two-sided, labels shuffled within each cell), vectorised for many
    small cells (e.g. model x task x idiom)."""
    observed = values[in_group].mean() - values[~in_group].mean()
    codes = np.unique(cells, return_inverse=True)[1]
    base = np.argsort(codes, kind="stable")
    n_in = int(in_group.sum())
    total = values.sum()
    hits = 0
    for _ in range(n_perm):
        order = np.lexsort((rng.random(len(values)), codes))
        lab = np.empty_like(in_group)
        lab[base] = in_group[order]
        s_in = values[lab].sum()
        diff = s_in / n_in - (total - s_in) / (len(values) - n_in)
        hits += abs(diff) >= abs(observed) - 1e-12
    return hits / n_perm


def _cell_key(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    key = d[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + "|" + d[c].astype(str)
    return np.asarray(key)


def _units(d: pd.DataFrame, *, overall: bool) -> list[tuple[str, str, pd.DataFrame]]:
    """(task, model, rows): each task x model, each task pooled over models, and (if asked) everything."""
    units: list[tuple[str, str, pd.DataFrame]] = []
    for task in sorted({str(t) for t in d["task"]}):
        dt = cast(pd.DataFrame, d[d["task"].astype(str) == task])
        for model in sorted({str(m) for m in dt["model"]}):
            units.append((task, model, cast(pd.DataFrame, dt[dt["model"].astype(str) == model])))
        units.append((task, "all", dt))
    if overall and d["task"].nunique() > 1:
        units.append(("all", "all", d))
    return units


def four_groups(chosen: pd.DataFrame, score: str = "score_idi") -> pd.DataFrame:
    """Per task and model (and pooled per task): number of pairs and mean score in each of the four pair groups."""
    rows: list[dict[str, Any]] = []
    for task, model, g in _units(chosen, overall=False):
        row: dict[str, Any] = {"task": task, "model": model}
        for grp in GROUP_ORDER:
            vals = np.asarray(g.loc[g["group"] == grp, score], dtype=float)
            row[f"n_{grp}"] = len(vals)
            row[f"mean_{grp}"] = float(vals.mean()) if len(vals) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _contrast(
    d: pd.DataFrame,
    a: str,
    b: str,
    score: str,
    cells: list[str],
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[int, int, float, float, float]:
    sel = cast(pd.DataFrame, d[d["group"].isin([a, b])])
    in_a = np.asarray(sel["group"] == a, dtype=bool)
    nan = float("nan")
    if in_a.sum() == 0 or (~in_a).sum() == 0:
        return int(in_a.sum()), int((~in_a).sum()), nan, nan, nan
    vals = np.asarray(sel[score], dtype=float)
    diff = float(vals[in_a].mean() - vals[~in_a].mean())
    sd = float(vals.std())
    p = perm_p_fast(vals, in_a, _cell_key(sel, cells), n_perm, rng)
    return int(in_a.sum()), int((~in_a).sum()), diff, diff / sd if sd > 0 else nan, p


def _freq_residual(d: pd.DataFrame, score: str) -> pd.DataFrame:
    """Rows with a log frequency, score replaced by its residual on log frequency within model x
    task."""
    f = d.assign(log_freq=pd.to_numeric(d["log_freq"], errors="coerce")).dropna(subset=["log_freq"])
    out = f.assign(_resid=np.nan)
    for key in np.unique(_cell_key(f, ["model", "task"])):
        mask = _cell_key(f, ["model", "task"]) == key
        x = np.asarray(f.loc[mask, "log_freq"], dtype=float)
        y = np.asarray(f.loc[mask, score], dtype=float)
        fit = np.polyfit(x, y, 1) if np.ptp(x) > 0 else np.array([0.0, y.mean()])
        out.loc[mask, "_resid"] = y - np.polyval(fit, x)
    return out


def group_contrasts(
    chosen: pd.DataFrame, score: str = "score_idi", n_perm: int = 5000, seed: int = 0
) -> pd.DataFrame:
    """Score difference between pair groups (`CONTRASTS`), per (task, model) and pooled per task and over all tasks.
    p: permutation, labels shuffled within model x task. Pooled rows also give p_within_idiom (labels shuffled within
    model x task x idiom, so an idiom is only compared with itself; idiom-identity control after Sun et al. 2026) and
    p_freq (score residualised on log frequency within model x task, pairs with a frequency). Hypothesis (D1): idiom-only
    errors read less figuratively than pairs right in both; literal-only errors should not."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for a, b in CONTRASTS:
        for task, model, g in _units(chosen, overall=True):
            n_a, n_b, diff, diff_sd, p = _contrast(g, a, b, score, ["model", "task"], n_perm, rng)
            row: dict[str, Any] = {
                "contrast": f"{a} - {b}",
                "task": task,
                "model": model,
                "n_a": n_a,
                "n_b": n_b,
                "diff": diff,
                "diff_sd": diff_sd,
                "p": p,
            }
            if model == "all":
                row["p_within_idiom"] = _contrast(
                    g, a, b, score, ["model", "task", "idiom"], n_perm, rng
                )[4]
                if "log_freq" in g.columns:
                    f = _freq_residual(g, score)
                    row["n_freq"] = int(np.asarray(f["group"].isin([a, b])).sum())
                    row["p_freq"] = _contrast(f, a, b, "_resid", ["model", "task"], n_perm, rng)[4]
            rows.append(row)
    return pd.DataFrame(rows)


def random_control(chosen: pd.DataFrame, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Idiom-only errors vs both right, per task (pooled over models), along the real direction and along each random
    direction, in standard-deviation units. The real effect should be larger than the random ones."""
    rng = np.random.default_rng(seed)
    rand_cols = sorted(c for c in chosen.columns if c.startswith("score_rand"))
    rows: list[dict[str, Any]] = []
    for task, _, g in [u for u in _units(chosen, overall=True) if u[1] == "all"]:
        _, _, _, real_sd, real_p = _contrast(
            g, "idiom_only_wrong", "both_right", "score_idi", ["model", "task"], n_perm, rng
        )
        rand = [
            _contrast(g, "idiom_only_wrong", "both_right", c, ["model", "task"], n_perm, rng)
            for c in rand_cols
        ]
        rows.append(
            {
                "task": task,
                "real_diff_sd": real_sd,
                "real_p": real_p,
                "random_n": len(rand),
                "random_mean_abs_diff_sd": float(np.mean([abs(r[3]) for r in rand]))
                if rand
                else float("nan"),
                "random_max_abs_diff_sd": float(np.max([abs(r[3]) for r in rand]))
                if rand
                else float("nan"),
                "random_share_p_below_alpha": float(np.mean([r[4] < ALPHA for r in rand]))
                if rand
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)
