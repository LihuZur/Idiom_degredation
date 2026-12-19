"""Meaning closeness pilot (2026-12-07, after the IdioLink direction gave no group effect on its first two models).

For each pair, the model reads the idiomatic and the literal version in the evaluation prompt. Two comparisons per
layer, as cosine similarity between the two versions' residual-stream states:
- `meaning_close`: at the last token of the idiom (idiomatic version) vs the last token of its literal replacement
  (literal version). The text before is identical, so the gap comes from the phrase: is the idiom held like its
  meaning?
- `answer_close`: at the last prompt token of each version (the state the answer is generated from).
Repeats pilot analysis 1 (`d_span`, `d_il` in `analysis/interp.py`; POC-3, no significant result) on the full data.
The figurativeness test (`scripts/figurative_direction.py`) is kept as it is.

  python -m scripts.meaning_closeness run --config configs/eval/qwen3p5_4b.yaml --results-dir <dir with mnli_full/>
  python -m scripts.meaning_closeness summary --out-dir results_meaning [--layers-from chosen_layers.csv]

Hypothesis: idiom-caused errors (literal right, idiomatic wrong) have lower meaning closeness than pairs right in both
versions; literal-caused errors do not. answer_close is only compared between the two error groups (an error group
must differ at the answer state from pairs right in both, so that contrast is circular).
"""

import json
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import yaml

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from analysis.figurative import four_groups, group_contrasts, perm_p_fast, whiten, whiten_stats
from analysis.interp import group_of
from augmentation.heldout_idioms import is_heldout
from eval.config import EvalConfig
from eval.registry import get_evaluator
from models.decoder_runner import DecoderRunner
from models.registry import get_model_class, get_model_spec


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity per layer of two [layers, hidden] arrays."""
    num = (a * b).sum(axis=1)
    return num / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


@click.group()
def main() -> None:
    """Meaning closeness between the idiomatic and the literal version."""


@main.command()
@click.option("--config", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dataset", default="mnli_full", show_default=True)
@click.option("--results-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("results_meaning"))
@click.option("--limit", type=int, default=None, help="First N pairs only (a quick check).")
@click.option(
    "--whiten/--no-whiten",
    "do_whiten",
    default=False,
    help="Z-score every dimension per layer (statistics over all pairs' states, both versions) before the cosines:"
    " needed for Gemma-3's massive activations (IdioSteer App. R; plan O59). Use a separate --out-dir.",
)
def run(
    config: Path, dataset: str, results_dir: Path, out_dir: Path, limit: int | None, do_whiten: bool
) -> None:
    """Closeness per pair and layer for one model; joined with its correctness from --results-dir."""
    cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
    stem = cfg.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_{dataset}_closeness.csv"
    if path.exists() and limit is None:
        click.echo(f"{cfg.model}: done, skipped")
        return
    evaluator = get_evaluator(dataset)(cfg)
    rows = {
        v: {r.id: r for r in evaluator.load_rows(Path("datasets_out") / dataset / f"{v}.csv")}
        for v in ("idiomatic", "span_literal")
    }
    res_file = results_dir / dataset / f"{stem}.json"
    res = {str(t["id"]): t for t in json.loads(res_file.read_text(encoding="utf-8"))["per_task"]}
    runner = cast(type[DecoderRunner], get_model_class(cfg.model))(
        get_model_spec(cfg.model), precision=cfg.precision
    )
    kept: list[tuple[dict[str, Any], tuple[np.ndarray, ...]]] = []
    ids = list(rows["idiomatic"])[:limit] if limit else list(rows["idiomatic"])
    skipped = 0
    for n, i in enumerate(ids):
        ex_idi, ex_lit, t = rows["idiomatic"][i], rows["span_literal"].get(i), res.get(i)
        meta = ex_idi.meta.get("idiom") or {}
        if ex_lit is None or t is None or is_heldout(str(meta.get("midas_ids", ""))):
            skipped += 1
            continue
        states = []
        for ex, key in ((ex_idi, "idiomatic_span"), (ex_lit, "literal_span")):
            span = meta.get(key)
            prompt = runner.prompt_text(evaluator.format(ex))
            start = prompt.find(ex.x)
            got = (
                runner.residuals_span_and_last(prompt, start + int(span[0]), start + int(span[1]))
                if span and start >= 0
                else None
            )
            if got is not None:
                states.append((got[0].numpy(), got[1].numpy()))
        if len(states) < 2:  # noqa: PLR2004 - both versions needed
            skipped += 1
            continue
        (s_idi, l_idi), (s_lit, l_lit) = states
        lit_c, idi_c = int(bool(t["span_literal"]["correct"])), int(bool(t["idiomatic"]["correct"]))
        base = {
            "model": cfg.model,
            "task": dataset,
            "id": i,
            "idiom": meta.get("idiom", ""),
            "log_freq": meta.get("log_freq"),
            "group": group_of(lit_c, idi_c),
            "whitened": int(do_whiten),
        }
        kept.append((base, (s_idi, s_lit, l_idi, l_lit)))
        if (n + 1) % 50 == 0:
            click.echo(f"  {n + 1} / {len(ids)} pairs", err=False)
    span_stats = last_stats = None
    if do_whiten and kept:
        span_stats = whiten_stats(np.stack([x for _, st in kept for x in st[:2]]))
        last_stats = whiten_stats(np.stack([x for _, st in kept for x in st[2:]]))
    out: list[dict[str, Any]] = []
    for base, st in kept:
        s_idi, s_lit, l_idi, l_lit = st
        if span_stats is not None and last_stats is not None:
            s_idi, s_lit = whiten(s_idi, *span_stats), whiten(s_lit, *span_stats)
            l_idi, l_lit = whiten(l_idi, *last_stats), whiten(l_lit, *last_stats)
        meaning, answer = _cos(s_idi, s_lit), _cos(l_idi, l_lit)
        n_layers = len(meaning)
        out += [
            {
                **base,
                "layer": k,
                "depth": k / max(n_layers - 1, 1),
                "meaning_close": float(meaning[k]),
                "answer_close": float(answer[k]),
            }
            for k in range(n_layers)
        ]
    pd.DataFrame(out).to_csv(path, index=False)
    click.echo(f"{cfg.model}: wrote {path} ({len(out)} rows; {skipped} pairs skipped)")


def loo_max_p(d: pd.DataFrame, a: str, b: str, score: str, n_perm: int = 300) -> float:
    """Largest permutation p over leaving out each pair of group `a` in turn (one pair must not decide the result)."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for pid in sorted(set(d.loc[d["group"] == a, "id"].astype(str))):
        sel = d[(d["id"].astype(str) != pid) & d["group"].isin([a, b])]
        in_a = np.asarray(sel["group"] == a, dtype=bool)
        if in_a.sum() == 0:
            continue
        vals = np.asarray(sel[score], dtype=float)
        cells = np.asarray(sel["model"].astype(str))
        worst = max(worst, perm_p_fast(vals, in_a, cells, n_perm, rng))
    return worst


def _layer_pick(d: pd.DataFrame, layers_from: Path | None) -> pd.DataFrame:
    """Primary layer per model, fixed before looking at the groups: the IdioLink direction's chosen layer if given,
    otherwise the layer nearest to half depth."""
    chosen: dict[str, int] = {}
    if layers_from is not None:
        c = pd.read_csv(layers_from)
        chosen = {str(m): int(k) for m, k in zip(c["model"], c["layer"], strict=True)}
    parts: list[pd.DataFrame] = []
    for m in sorted({str(x) for x in d["model"]}):
        dm = cast(pd.DataFrame, d[d["model"].astype(str) == m])
        if m in chosen:
            layer = chosen[m]
        else:
            depths = dm.drop_duplicates("layer")
            layer = int(depths.loc[(depths["depth"] - 0.5).abs().idxmin(), "layer"])
        parts.append(cast(pd.DataFrame, dm[dm["layer"] == layer]))
    return pd.concat(parts, ignore_index=True)


@main.command()
@click.option(
    "--out-dir", type=click.Path(exists=True, path_type=Path), default=Path("results_meaning")
)
@click.option("--layers-from", type=click.Path(exists=True, path_type=Path), default=None)
def summary(out_dir: Path, layers_from: Path | None) -> None:
    """Per model first (pooled rows are marked model = all): groups, contrasts, leave-one-pair-out."""
    d = pd.concat(
        [pd.read_csv(f) for f in sorted(out_dir.glob("*_closeness.csv"))], ignore_index=True
    )
    prim = _layer_pick(d, layers_from)
    # Closeness levels differ a lot between models (about 0.6 to 0.998), so contrasts use the value standardised
    # within each model (z); per-model p is unchanged by this, pooled differences are in SD units of each model.
    for score in ("meaning_close", "answer_close"):
        grp = prim.groupby("model")[score]
        prim[f"{score}_z"] = (prim[score] - grp.transform("mean")) / grp.transform("std")
    fmt = {"display.width": 220, "display.max_rows": 400, "display.float_format": "{:.3f}".format}
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        click.echo("Primary layer per model (fixed in advance):")
        click.echo(
            prim.drop_duplicates("model")[["model", "layer", "depth"]].to_string(index=False)
        )
        for score in ("meaning_close", "answer_close"):
            click.echo(f"\n=== {score}: pairs and mean per group (model = all: POOLED over models)")
            click.echo(four_groups(prim, score=score).to_string(index=False))
            c = group_contrasts(prim, score=f"{score}_z")
            if score == "answer_close":  # only the error-group contrast is informative here
                c = c[c["contrast"] == "idiom_only_wrong - literal_only_wrong"]
            c = c.copy()
            loo: list[float] = []
            for model, contrast in zip(
                c["model"].astype(str), c["contrast"].astype(str), strict=True
            ):
                grp_a, grp_b = contrast.split(" - ")
                sub = prim if model == "all" else cast(pd.DataFrame, prim[prim["model"] == model])
                loo.append(loo_max_p(sub, grp_a, grp_b, f"{score}_z"))
            c["loo_max_p"] = loo
            click.echo(
                f"\n=== {score}: contrasts on the within-model z score (diff in SD; model = all: POOLED)"
            )
            click.echo(c.to_string(index=False))
        click.echo(
            "\nAll layers, idiom-caused vs both right, meaning_close (EXPLORATORY, many tests):"
        )
        rng = np.random.default_rng(0)
        rows: list[dict[str, Any]] = []
        for m in sorted({str(x) for x in d["model"]}):
            dm = cast(pd.DataFrame, d[d["model"].astype(str) == m])
            for k in sorted({int(x) for x in dm["layer"]}):
                g = cast(pd.DataFrame, dm[dm["layer"] == k])
                sel = g[g["group"].isin(["idiom_only_wrong", "both_right"])]
                in_a = np.asarray(sel["group"] == "idiom_only_wrong", dtype=bool)
                vals = np.asarray(sel["meaning_close"], dtype=float)
                if in_a.sum() == 0 or in_a.all():
                    continue
                rows.append(
                    {
                        "model": m,
                        "layer": k,
                        "diff": vals[in_a].mean() - vals[~in_a].mean(),
                        "p": perm_p_fast(vals, in_a, np.zeros(len(vals)), 1000, rng),
                    }
                )
        click.echo(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
