"""Pre-registered analysis (`paper_preparations/PREREGISTRATION_dataset2_SIQA_2026-12-18.md`), fixed in code before
any Social IQa evaluation result exists (written 2026-12-20). Runs on any dataset with the same layout, so it is
validated by reproducing the MNLI numbers reported earlier.

  python -m scripts.prereg_analysis covariates --dataset siqa_full          # local, BGE (CPU), once per dataset
  python -m scripts.prereg_analysis analyze --dataset siqa_full --results-dir <folder(s) with the model JSONs>

Unit: a pair answered by a model in both versions. Idiom-caused error = twin right, idiom wrong; literal-caused error =
the reverse. "Stacked" models: each (model, pair) gives two rows, err = idiom-caused (version 1) and err =
literal-caused (version 0); logit with model fixed effects, standard errors clustered by pair.

Sections: H1 (newer models: idiom cost), H2 (older models: contrast), H3 (newer models: cost x opacity), each with
the replication rule of pre-registration §4 applied mechanically; then the PROPOSED estimand (deviation logged
2026-12-20, not yet decided): the idiom effect over all models, with between-model heterogeneity. H4 needs the
figurative-direction run on this dataset and is not here.

Covariates (defined here once; plan O55 and pre-registration §3/§5):
  bge_sent   cosine of BGE (bge-base-en-v1.5) embeddings of the idiomatic and the literal text
  bge_span   the same for the idiom phrase and its literal replacement
  len_diff   words in the replacement minus words in the idiom phrase
  overlap    Jaccard overlap of the word sets of the idiom phrase and its replacement
  edit_share (words in the idiom phrase + words in the replacement) / words in the idiomatic text
  sent_len   words in the idiomatic text
"""

import csv
import json
import re
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import binomtest, norm

from augmentation.heldout_idioms import is_heldout

NEW_MODELS = (
    "gemma-3-4b-it",
    "gemma-4-e4b-it",
    "llama-3.1-8b-instruct",
    "llama-3.2-3b-instruct",
    "qwen3.5-4b",
)  # primary models of the pre-registration (§2); every other model is "older" (contrast)
ALPHA = 0.05
_W = re.compile(r"\w+")


def _words(s: str) -> list[str]:
    return _W.findall(s.lower())


def _pairs(dataset: str) -> pd.DataFrame:
    """One row per pair (IdioLink-train idioms excluded): idiom metadata and the text-only covariates."""
    rows: list[dict[str, Any]] = []
    with (Path("datasets_out") / dataset / "idiomatic.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = json.loads(r["meta"])["idiom"]
            if is_heldout(str(m.get("midas_ids", ""))):
                continue
            wi, wl, wx = _words(m["idiom_text"]), _words(m["literal_text"]), _words(r["x"])
            rows.append(
                {
                    "id": r["id"],
                    "idiom": m.get("idiom", ""),
                    "opacity": m.get("opacity"),
                    "len_diff": len(wl) - len(wi),
                    "overlap": len(set(wi) & set(wl)) / max(1, len(set(wi) | set(wl))),
                    "edit_share": (len(wi) + len(wl)) / max(1, len(wx)),
                    "sent_len": len(wx),
                }
            )
    return pd.DataFrame(rows)


@click.group()
def main() -> None:
    """Pre-registered tests H1-H3 and the proposed all-model estimate."""


@main.command()
@click.option("--dataset", required=True)
def covariates(dataset: str) -> None:
    """BGE similarities of the two texts and of the two phrases -> datasets_out/<dataset>/covariates.csv."""
    from augmentation.idiom_retrieval import bge_embedder  # noqa: PLC0415  (loads torch)

    texts: dict[str, dict[str, str]] = {}
    for version in ("idiomatic", "span_literal"):
        with (Path("datasets_out") / dataset / f"{version}.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m = json.loads(r["meta"])["idiom"]
                d = texts.setdefault(r["id"], {})
                d[f"x_{version}"] = r["x"]
                d["idiom_text"], d["literal_text"] = m["idiom_text"], m["literal_text"]
    ids = [i for i, d in texts.items() if "x_idiomatic" in d and "x_span_literal" in d]
    embed = bge_embedder()

    def cos(a: list[str], b: list[str]) -> np.ndarray:
        return (embed(a, False) * embed(b, False)).sum(axis=1)

    out = pd.DataFrame(
        {
            "id": ids,
            "bge_sent": cos(
                [texts[i]["x_idiomatic"] for i in ids], [texts[i]["x_span_literal"] for i in ids]
            ),
            "bge_span": cos(
                [texts[i]["idiom_text"] for i in ids], [texts[i]["literal_text"] for i in ids]
            ),
        }
    )
    path = Path("datasets_out") / dataset / "covariates.csv"
    out.to_csv(path, index=False)
    click.echo(f"wrote {path} ({len(out)} pairs)")


def _load(dataset: str, results_dirs: tuple[Path, ...]) -> pd.DataFrame:
    """Per (model, pair): correctness of the three versions."""
    keep = set(_pairs(dataset)["id"])
    rows: list[tuple[str, str, int, int, float]] = []
    seen: set[str] = set()
    for d in results_dirs:
        for f in sorted(d.rglob("*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(r, dict) or r.get("dataset") != dataset or "per_task" not in r:
                continue
            model = str(r["model_id"])
            if model in seen:
                raise click.ClickException(f"{model}: two result files for {dataset} ({f})")
            seen.add(model)
            for t in r["per_task"]:
                if str(t["id"]) in keep:
                    o = t.get("original", {}).get("correct")
                    rows.append(
                        (
                            model,
                            str(t["id"]),
                            int(bool(t["span_literal"]["correct"])),
                            int(bool(t["idiomatic"]["correct"])),
                            float(bool(o)) if o is not None else np.nan,
                        )
                    )
    x = pd.DataFrame(rows, columns=["model", "id", "L", "I", "O"])
    x["idi_err"] = ((x["L"] == 1) & (x["I"] == 0)).astype(int)
    x["lit_err"] = ((x["L"] == 0) & (x["I"] == 1)).astype(int)
    x["new"] = x["model"].isin(NEW_MODELS).astype(int)
    return x


def _stack(x: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [x.assign(err=x["idi_err"], version=1), x.assign(err=x["lit_err"], version=0)],
        ignore_index=True,
    )


def _logit(s: pd.DataFrame, formula: str, term: str) -> tuple[float, float]:
    """Coefficient and ONE-sided p (predicted direction: positive) of `term`, pair-clustered."""
    r = smf.logit(formula, s).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(s["id"])[0]}
    )
    b, p2 = float(r.params[term]), float(r.pvalues[term])
    return b, p2 / 2 if b > 0 else 1 - p2 / 2


def holm(ps: dict[str, float]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for j, (m, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        if p > ALPHA / (len(ps) - j):
            out.update({k: False for k, _ in sorted(ps.items(), key=lambda kv: kv[1])[j:]})
            break
        out[m] = True
    return out


def _loo_max(s: pd.DataFrame, formula: str, term: str, ids: list[str]) -> float:
    """Largest one-sided p when each of `ids` is left out in turn (no single pair may decide a result)."""
    return (
        max(_logit(_sel(s, s["id"] != i), formula, term)[1] for i in ids) if ids else float("nan")
    )


def _sel(x: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    return cast(pd.DataFrame, x.loc[mask])


def _count(g: pd.DataFrame, col: str) -> int:
    return int(np.sum(g[col].to_numpy()))


def _flip_ids(x: pd.DataFrame) -> list[str]:
    return sorted(set(x.loc[(x["idi_err"] == 1) | (x["lit_err"] == 1), "id"]))


def _z(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = d.copy()
    for c in cols:
        d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()
    return d


def _yes(b: bool) -> str:
    return "yes" if b else "NO"


def _h1(x: pd.DataFrame, loo: bool) -> None:
    n = _sel(x, x["new"] == 1)
    click.echo("H1 - idiom cost in the newer models (primary)")
    ps: dict[str, float] = {}
    dirs: dict[str, bool] = {}
    for m, g in n.groupby("model"):
        i, l_ = _count(g, "idi_err"), _count(g, "lit_err")
        ps[str(m)] = binomtest(i, i + l_, 0.5, alternative="greater").pvalue if i + l_ else 1.0
        dirs[str(m)] = i > l_
        click.echo(
            f"  per model  {m:26} idiom-caused {i:3} vs literal-caused {l_:3}  one-sided p = {ps[str(m)]:.4f}"
        )
    sig = holm(ps)
    n_sig = sum(sig.values())
    missing = sorted(set(NEW_MODELS) - set(ps))
    click.echo(
        f"  Holm over the {len(ps)} newer models: significant in {n_sig} ({', '.join(k for k, v in sig.items() if v) or 'none'})"
    )
    if missing:
        click.echo(f"  MISSING newer models (verdict provisional): {', '.join(missing)}")
    s = _stack(n)
    f0 = "err ~ version + C(model)"
    b, p = _logit(s, f0, "version")
    click.echo(
        f"  POOLED (stacked logit, model fixed effects): version {b:+.3f}, one-sided p = {p:.4f}"
    )
    rob: dict[str, float] = {}
    if loo:
        rob["leave-one-pair-out (largest p)"] = _loo_max(s, f0, "version", _flip_ids(n))
    per_pair = cast(pd.DataFrame, n.groupby("id")[["idi_err", "lit_err"]].sum())
    net = per_pair["idi_err"] - per_pair["lit_err"]
    up, down = int((net > 0).sum()), int((net < 0).sum())
    rob["pair level (each pair once, sign test)"] = binomtest(
        up, up + down, 0.5, alternative="greater"
    ).pvalue
    click.echo(f"  pair level: {up} pairs lean idiom-caused, {down} literal-caused")
    half = _sel(s, s["bge_sent"] >= s.drop_duplicates("id")["bge_sent"].median())
    rob["most-equivalent half (BGE sentence)"] = _logit(half, f0, "version")[1]
    sz = _z(s, ["bge_sent", "edit_share", "sent_len"])
    rob["O55 covariates"] = _logit(
        sz, "err ~ version * (bge_sent_z + edit_share_z + sent_len_z) + C(model)", "version"
    )[1]
    for k, v in rob.items():
        click.echo(f"  POOLED robustness: {k:40} one-sided p = {v:.4f}")
    rule_a = n_sig >= 3  # noqa: PLR2004 - pre-registration §4
    rule_b = (
        n_sig >= 2  # noqa: PLR2004
        and len(dirs) == len(NEW_MODELS)
        and all(dirs.values())
        and p < ALPHA
        and all(v < ALPHA for v in rob.values())
    )
    click.echo(
        f"  RULE (§4): >= 3 of 5 per model after Holm: {_yes(rule_a)}; or >= 2 + all 5 in direction + POOLED and all "
        f"robustness significant: {_yes(rule_b)}  ->  H1 {'REPLICATED' if rule_a or rule_b else 'NOT REPLICATED'}"
        + (" (provisional: models missing)" if missing else "")
    )


def _h2(x: pd.DataFrame) -> None:
    o = _sel(x, x["new"] == 0)
    click.echo("\nH2 - older models (contrast; two-sided)")
    ps: dict[str, float] = {}
    for m, g in o.groupby("model"):
        i, l_ = _count(g, "idi_err"), _count(g, "lit_err")
        ps[str(m)] = binomtest(i, i + l_, 0.5).pvalue if i + l_ else 1.0
        click.echo(f"  per model  {m:26} {i:3} vs {l_:3}  two-sided p = {ps[str(m)]:.4f}")
    sig = holm(ps)
    click.echo(
        f"  Holm over {len(ps)}: significant in {sum(sig.values())} ({', '.join(k for k, v in sig.items() if v) or 'none'})"
    )
    s = _stack(o)
    r = smf.logit("err ~ version + C(model)", s).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(s["id"])[0]}
    )
    click.echo(
        f"  POOLED older: version {r.params['version']:+.3f}, two-sided p = {r.pvalues['version']:.4f}"
    )
    s = _stack(x)
    b, p = _logit(s, "err ~ version * new + C(model)", "version:new")
    click.echo(
        f"  POOLED groups: idiom share of flips higher in newer than older models: {b:+.3f}, one-sided p = {p:.4f}"
    )


def _h3(x: pd.DataFrame, loo: bool) -> None:
    n = _sel(x, (x["new"] == 1) & x["opacity"].notna())
    click.echo(
        f"\nH3 - idiom cost x opacity, newer models (normed idioms: {n['id'].nunique()} pairs)"
    )
    s = _z(_stack(n), ["opacity", "bge_sent", "bge_span", "len_diff", "overlap"])
    f0 = "err ~ version * opacity_z + C(model)"
    fc = "err ~ version * (opacity_z + bge_sent_z + bge_span_z + len_diff_z + overlap_z) + C(model)"
    b0, p0 = _logit(s, f0, "version:opacity_z")
    bc, pc = _logit(s, fc, "version:opacity_z")
    click.echo(f"  POOLED interaction, no controls:      {b0:+.3f}, one-sided p = {p0:.4f}")
    click.echo(f"  POOLED interaction, wording controls: {bc:+.3f}, one-sided p = {pc:.4f}")
    pl = _loo_max(s, f0, "version:opacity_z", _flip_ids(n)) if loo else float("nan")
    click.echo(f"  leave-one-pair-out (largest p):        {pl:.4f}")
    for m, g in s.groupby("model"):
        try:
            r = smf.logit("err ~ version * opacity_z", g).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(g["id"])[0]}
            )
            click.echo(
                f"  per model (not a criterion) {m:26} {r.params['version:opacity_z']:+.3f}, two-sided p = {r.pvalues['version:opacity_z']:.3f}"
            )
        except Exception as e:
            click.echo(f"  per model {m}: fit failed ({type(e).__name__})")
    ok = p0 < ALPHA and pc < ALPHA and (pl < ALPHA if loo else False)
    click.echo(
        f"  RULE (§4): significant with and without controls and under leave-one-pair-out -> H3 "
        f"{'REPLICATED' if ok else 'NOT REPLICATED'}" + ("" if loo else " (run without --no-loo)")
    )


def _all_models(x: pd.DataFrame) -> None:
    """PROPOSED estimand (deviation of 2026-12-20, undecided): the idiom effect over all models."""
    click.echo(
        "\nPROPOSED (not pre-registered; deviation 2026-12-20): idiom effect over ALL models"
    )
    est: list[tuple[str, float, float]] = []
    for m, g in x.groupby("model"):
        d = (g["I"] - g["L"]).to_numpy(dtype=float)
        se = d.std(ddof=1) / np.sqrt(len(d))
        est.append((str(m), 100 * d.mean(), 100 * se))
        rw = 100 * float(np.nanmean(g["L"] - g["O"]))
        click.echo(
            f"  {m:26} idiom minus twin {100 * d.mean():+5.2f} pts (95% CI {100 * (d.mean() - 1.96 * se):+5.2f} to "
            f"{100 * (d.mean() + 1.96 * se):+5.2f}) | twin minus original {rw:+5.2f} pts"
        )
    y = np.array([e[1] for e in est])
    v = np.array([e[2] for e in est]) ** 2
    w = 1 / v
    fixed = float((w * y).sum() / w.sum())
    q = float((w * (y - fixed) ** 2).sum())
    k = len(y)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (v + tau2)
    mu = float((wr * y).sum() / wr.sum())
    se_mu = float(np.sqrt(1 / wr.sum()))
    from scipy.stats import chi2  # noqa: PLC0415

    click.echo(
        f"  RANDOM-EFFECTS over {k} models: idiom minus twin {mu:+.2f} pts (95% CI {mu - 1.96 * se_mu:+.2f} to "
        f"{mu + 1.96 * se_mu:+.2f}), two-sided p = {2 * norm.sf(abs(mu / se_mu)):.4f}"
    )
    click.echo(
        f"  between-model heterogeneity: Q = {q:.1f} on {k - 1} df, p = {chi2.sf(q, k - 1):.3f}, "
        f"I2 = {100 * max(0.0, (q - (k - 1)) / q) if q > 0 else 0:.0f}%"
    )
    click.echo(
        "  CAUTION: the random-effects estimate treats models as independent, but all models answer the same pairs;"
        " the pair-level tests below are the valid ones (2026-12-23)."
    )
    st = _stack(x)
    b, p = _logit(st, "err ~ version + C(model)", "version")
    per_pair = cast(pd.DataFrame, x.groupby("id")[["idi_err", "lit_err"]].sum())
    net = per_pair["idi_err"] - per_pair["lit_err"]
    up, down = int((net > 0).sum()), int((net < 0).sum())
    click.echo(
        f"  ALL MODELS, pair-clustered logit (model fixed effects): version {b:+.3f}, one-sided p = {p:.4f}"
    )
    click.echo(
        f"  ALL MODELS, each pair once: {up} pairs lean idiom-caused vs {down} literal-caused, one-sided sign p = "
        f"{binomtest(up, up + down, 0.5, alternative='greater').pvalue:.4f}"
    )
    click.echo(
        f"  mean over models: twin minus original {100 * float(np.nanmean(x['L'] - x['O'])):+.2f} pts, "
        f"idiom minus original {100 * float(np.nanmean(x['I'] - x['O'])):+.2f} pts"
    )


@main.command()
@click.option("--dataset", required=True)
@click.option(
    "--results-dir",
    "results_dirs",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Folder(s) searched recursively for the evaluation JSONs of this dataset (one file per model).",
)
@click.option(
    "--no-loo", is_flag=True, help="Skip the leave-one-pair-out refits (quick look only)."
)
def analyze(dataset: str, results_dirs: tuple[Path, ...], no_loo: bool) -> None:
    """H1-H3 as pre-registered, the §4 rules applied, then the proposed all-model estimate."""
    cov = Path("datasets_out") / dataset / "covariates.csv"
    if not cov.exists():
        raise click.ClickException(f"run `covariates --dataset {dataset}` first ({cov} missing)")
    x = _load(dataset, results_dirs)
    if x.empty:
        raise click.ClickException(f"no result files for {dataset} under {results_dirs}")
    x = x.merge(_pairs(dataset), on="id").merge(pd.read_csv(cov, dtype={"id": str}), on="id")
    models = sorted(x["model"].unique())
    click.echo(
        f"{dataset}: {x['id'].nunique()} pairs, {len(models)} models "
        f"({sum(m in NEW_MODELS for m in models)} newer, {sum(m not in NEW_MODELS for m in models)} older)\n"
    )
    _h1(x, loo=not no_loo)
    if (x["new"] == 0).any():
        _h2(x)
    _h3(x, loo=not no_loo)
    _all_models(x)


if __name__ == "__main__":
    main()
