"""Lookback attention test (plan O64, design amendment 2 in `paper_preparations/ATTENTION_TEST_DESIGN_2026-12-26.md`).

The measure of Ghosh, Vennemeyer & Jiang (ICLR 2027, eq. 4) transplanted to an incidental idiom and its literal twin:
Q = the idiom span (or the twin span), C = the task text before it. Per layer, averaged over heads:
  A_QQ = mean over i in Q of the attention from i to earlier tokens of Q,
  A_QC = mean over i in Q of the attention from i to C,
  LR = A_QQ / (A_QQ + A_QC), computed from the layer-averaged A_QQ and A_QC.
Exploratory (L3): attention from the tokens after the text (question, options, hypothesis) to the span (A_US) and to
the rest of the text (A_UC). The same pass also stores the answer-position measure of `scripts/attention_span.py`
(columns S, C, K, n_span), so both analyses rest on one run.

  python -m scripts.attention_lookback run --config configs/eval/qwen3p5_4b.yaml --dataset siqa_full \
      --results-dir results_full --out-dir results_attention_lookback        # GPU (Colab)
  python -m scripts.attention_lookback summary --out-dir results_attention_lookback --dataset siqa_full   # local

Resumable (author rule 2026-12-18): rows appended every 50 pairs to `<model>_<dataset>_lookback.partial.csv`, ids in
`.done.txt`; a rerun continues and a finished model (`..._lookback.csv`) is skipped.
"""

import json
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from augmentation.heldout_idioms import is_heldout
from eval.config import EvalConfig
from eval.registry import get_evaluator
from models.decoder_runner import DecoderRunner, span_token_indices
from models.registry import get_model_class, get_model_spec
from scripts.attention_span import (
    ALPHA,
    GROUPS,
    Row,
    by_key,
    covariate_p,
    holm,
    link_test,
    masses,
    pair_rows,
    shift_test,
)

FLUSH_EVERY = 50


def lookback(
    a: np.ndarray, offsets: list[tuple[int, int]], text_lo: int, text_hi: int, lo: int, hi: int
) -> dict[str, Any] | None:
    """Per-layer A_QQ, A_QC (span tokens as queries), A_US, A_UC (tokens after the text as queries) and the
    answer-position masses S, C, K. `a` is [layers, seq, seq] (query, key). None if a set cannot be formed."""
    s_idx = span_token_indices(offsets, lo, hi)
    t_idx = span_token_indices(offsets, text_lo, text_hi)
    if not s_idx or not t_idx:
        return None
    s_set = set(s_idx)
    before = [i for i in t_idx if i < s_idx[0]]
    rest = [i for i in t_idx if i not in s_set]
    after = [n for n, (x, y) in enumerate(offsets) if y > x >= text_hi]
    last = masses(a[:, -1, :], offsets, text_lo, text_hi, lo, hi)
    if last is None:
        return None
    n_layers = a.shape[0]
    qq = np.zeros(n_layers)
    for n, i in enumerate(s_idx[1:], start=1):  # earlier span tokens of token i: s_idx[:n]
        qq += a[:, i, s_idx[:n]].sum(axis=1)
    qq /= len(s_idx)
    qc = a[:, s_idx][:, :, before].sum(axis=2).mean(axis=1) if before else np.full(n_layers, np.nan)
    us = a[:, after][:, :, s_idx].sum(axis=2).mean(axis=1) if after else np.full(n_layers, np.nan)
    uc = (
        a[:, after][:, :, rest].sum(axis=2).mean(axis=1)
        if after and rest
        else np.full(n_layers, np.nan)
    )
    return {**last, "AQQ": qq, "AQC": qc, "AUS": us, "AUC": uc, "n_before": len(before)}


def _pair(
    runner: DecoderRunner, evaluator: Any, ex_idi: Any, ex_lit: Any
) -> dict[str, dict[str, Any]] | None:
    got: dict[str, dict[str, Any]] = {}
    for version, ex, key in (
        ("idiomatic", ex_idi, "idiomatic_span"),
        ("literal", ex_lit, "literal_span"),
    ):
        span = (ex.meta.get("idiom") or {}).get(key)
        prompt = runner.prompt_text(evaluator.format(ex))
        start = prompt.find(ex.x)
        out = runner.attention_matrix(prompt) if span and start >= 0 else None
        m = (
            lookback(
                out[0].numpy(),
                out[1],
                start,
                start + len(ex.x),
                start + int(span[0]),
                start + int(span[1]),
            )
            if out is not None and span
            else None
        )
        if m is None:
            return None
        got[version] = m
    return got


def _rows(
    model: str, dataset: str, pair_id: str, got: dict[str, dict[str, Any]], t: dict[str, Any]
) -> list[Row]:
    lit_c, idi_c = int(bool(t["span_literal"]["correct"])), int(bool(t["idiomatic"]["correct"]))
    cols = ("S", "C", "K", "AQQ", "AQC", "AUS", "AUC")
    return [
        {
            "model": model,
            "task": dataset,
            "id": pair_id,
            "version": version,
            "layer": k,
            **{c: float(m[c][k]) for c in cols},
            "n_span": m["n_span"],
            "n_before": m["n_before"],
            "lit_correct": lit_c,
            "idi_correct": idi_c,
        }
        for version, m in got.items()
        for k in range(len(m["S"]))
    ]


@click.group()
def main() -> None:
    """Lookback attention (Ghosh et al. eq. 4) for the idiom vs its literal twin (plan O64)."""


@main.command()
@click.option("--config", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dataset", default="siqa_full", show_default=True)
@click.option("--results-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results_attention_lookback")
)
@click.option(
    "--limit", type=int, default=None, help="First N pairs only (a quick check; progress is kept)."
)
def run(config: Path, dataset: str, results_dir: Path, out_dir: Path, limit: int | None) -> None:
    """Lookback and answer-position attention per pair, version and layer (resumes an interrupted run)."""
    cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
    stem = cfg.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = str(out_dir / f"{stem}_{dataset}_lookback")
    path, partial, done_file = (
        Path(f"{base}.csv"),
        Path(f"{base}.partial.csv"),
        Path(f"{base}.done.txt"),
    )
    if path.exists():
        click.echo(f"{cfg.model}: done, skipped")
        return
    evaluator = get_evaluator(dataset)(cfg)
    rows = {
        v: {r.id: r for r in evaluator.load_rows(Path("datasets_out") / dataset / f"{v}.csv")}
        for v in ("idiomatic", "span_literal")
    }
    res_file = results_dir / dataset / f"{stem}.json"
    res = {str(t["id"]): t for t in json.loads(res_file.read_text(encoding="utf-8"))["per_task"]}
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    if done:
        click.echo(f"  resuming: {len(done)} pairs already done")
    runner = cast(type[DecoderRunner], get_model_class(cfg.model))(
        get_model_spec(cfg.model), precision=cfg.precision
    )
    buf: list[Row] = []
    buf_ids: list[str] = []
    skipped, n_done, ids = 0, len(done), list(rows["idiomatic"])

    def flush() -> None:
        if buf:
            pd.DataFrame(buf).to_csv(partial, mode="a", header=not partial.exists(), index=False)
        with done_file.open("a", encoding="utf-8") as f:
            f.writelines(i + "\n" for i in buf_ids)

    for i in ids:
        if i in done:
            continue
        if limit and n_done >= limit:
            break
        ex_idi, ex_lit, t = rows["idiomatic"][i], rows["span_literal"].get(i), res.get(i)
        if (
            ex_lit is None
            or t is None
            or is_heldout(str((ex_idi.meta.get("idiom") or {}).get("midas_ids", "")))
        ):
            continue
        got = _pair(runner, evaluator, ex_idi, ex_lit)
        buf_ids.append(i)
        n_done += 1
        if got is None:
            skipped += 1
        else:
            buf.extend(_rows(cfg.model, dataset, i, got, t))
        if len(buf_ids) >= FLUSH_EVERY:
            flush()
            buf, buf_ids = [], []
            click.echo(f"  {n_done} of {len(ids)} pairs done (saved; {skipped} skipped so far)")
    flush()
    if limit:
        click.echo(
            f"{cfg.model}: stopped after {n_done} pairs (--limit); progress kept in {partial}"
        )
        return
    partial.replace(path)
    click.echo(f"{cfg.model}: wrote {path} ({skipped} pairs skipped)")


def lookback_rows(d: pd.DataFrame) -> list[Row]:
    """One record per (model, pair): layer-averaged A_QQ, A_QC per version, LR from those, and differences."""
    acc: dict[tuple[str, str, str], list[float]] = {}
    meta: dict[tuple[str, str, str], tuple[int, int]] = {}
    outcome: dict[tuple[str, str], tuple[int, int]] = {}
    for rec in cast(list[dict[str, Any]], d.to_dict("records")):
        key = (str(rec["model"]), str(rec["id"]), str(rec["version"]))
        a = acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0])
        for n, col in enumerate(("AQQ", "AQC", "AUS", "AUC")):
            a[n] += float(rec[col])
        a[4] += 1.0
        meta[key] = (int(rec["n_span"]), int(rec["n_before"]))
        outcome[key[:2]] = (int(rec["lit_correct"]), int(rec["idi_correct"]))
    rows: list[Row] = []
    for (m, i), lc_ic in outcome.items():
        ki, kl = (m, i, "idiomatic"), (m, i, "literal")
        if ki not in acc or kl not in acc:
            continue
        vi, vl = [x / acc[ki][4] for x in acc[ki][:4]], [x / acc[kl][4] for x in acc[kl][:4]]
        (ni, bi), (nl, _) = meta[ki], meta[kl]
        if min(ni, nl) < 2 or bi < 1:  # noqa: PLR2004 - design amendment 2: spans of >= 2 tokens, context before
            continue
        lri, lrl = vi[0] / (vi[0] + vi[1]), vl[0] / (vl[0] + vl[1])
        rows.append(
            {
                "model": m,
                "id": i,
                "dLR": lri - lrl,
                "dAQQ": vi[0] - vl[0],
                "dAQC": vi[1] - vl[1],
                "dAUS": vi[2] - vl[2],
                "dAUC": vi[3] - vl[3],
                "dn": ni - nl,
                "ni": ni,
                "nl": nl,
                "matched": int(
                    abs(ni - nl) <= 1
                ),  # "closely matched" (Ghosh et al.): within one token
                "exact": int(ni == nl),
                "group": GROUPS[lc_ic],
            }
        )
    return rows


def length_adjusted_test(rows: list[Row], col: str, sign: int, label: str) -> None:
    """Design amendment 4: all eligible pairs, one effect per span length (no linearity assumption).

    Per model, pair-level OLS of the idiom-minus-twin difference on indicators 1[n_idiom = n] - 1[n_twin = n]
    (shortest length as reference) with robust (HC3) errors; the intercept is the idiom effect at equal length.
    One-sided in the predicted direction, Holm over models.
    """
    ps: dict[str, float] = {}
    for m, g in sorted(by_key(rows, "model").items()):
        ni = np.array([int(r["ni"]) for r in g])
        nl = np.array([int(r["nl"]) for r in g])
        lens = sorted(set(ni.tolist()) | set(nl.tolist()))[1:]
        x = np.column_stack(
            [np.ones(len(g))] + [(ni == n).astype(float) - (nl == n).astype(float) for n in lens]
        )
        y = np.array([float(r[col]) for r in g])
        fit = sm.OLS(y, x).fit(cov_type="HC3")
        b, p2 = float(fit.params[0]), float(fit.pvalues[0])
        ps[m] = p2 / 2 if b * sign > 0 else 1 - p2 / 2
        click.echo(f"  {m:26} idiom effect at equal length {b:+.5f}  one-sided p = {ps[m]:.4f}")
    sig = holm(ps)
    verdict = "SUPPORTED" if sum(sig.values()) > len(sig) / 2 else "NOT SUPPORTED"
    click.echo(
        f"  Holm: significant in {sum(sig.values())} of {len(sig)} models  ->  {label} {verdict}"
    )


def _report_link(rows: list[Row], col: str, label: str) -> None:
    main_r = link_test(rows, col, "idiom_caused")
    lit_r = link_test(rows, col, "literal_caused")
    ok = (
        main_r["lean"] > main_r["models"] / 2
        and main_r["p"] < ALPHA
        and main_r["loo"] < ALPHA
        and main_r["pair"] < ALPHA
        and lit_r["p"] >= ALPHA
    )
    verdict = (
        "SUPPORTED" if ok else ("TREND, NOT A FINDING" if main_r["p"] < ALPHA else "NOT SUPPORTED")
    )
    for name, r in (("idiom-caused errors", main_r), ("control: literal-caused errors", lit_r)):
        click.echo(
            f"  {label} {name:30} lean {r['lean']:.0f}/{r['models']:.0f}, pooled one-sided p = {r['p']:.4f}, "
            f"leave-one-pair-out p = {r['loo']:.4f}, each pair once p = {r['pair']:.4f}"
        )
    click.echo(f"  RULE -> {label} {verdict}")


@main.command()
@click.option(
    "--out-dir",
    type=click.Path(exists=True, path_type=Path),
    default=Path("results_attention_lookback"),
)
@click.option("--dataset", default="siqa_full", show_default=True)
def summary(out_dir: Path, dataset: str) -> None:
    """L1-L3 of design amendment 2, then the original answer-position tests A1-A3 on the same run."""
    files = sorted(out_dir.glob(f"*_{dataset}_lookback.csv"))
    if not files:
        raise click.ClickException(f"no finished lookback files for {dataset} in {out_dir}")
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files], ignore_index=True)
    rows = lookback_rows(d)
    exact = [r for r in rows if r["exact"] == 1]
    within_one = [r for r in rows if r["matched"] == 1]
    n_models = max(1, len(by_key(rows, "model")))
    click.echo(
        f"{dataset}: {n_models} models; eligible pairs per model about {len(rows) // n_models}, of which "
        f"exactly length-matched {len(exact) // n_models}, within one token {len(within_one) // n_models}"
    )
    # Design amendment 4 (2027-01-02): exact length is the primary set for every part of L1 and for L2,
    # because one extra span token raises LR mechanically (stage-1 check, plan section 11).
    click.echo(
        "\nL1 - lookback ratio higher for the idiom than for its twin (exact length match, amendment 4)"
    )
    shift_test(exact, "dLR", +1, "L1 (LR)")
    click.echo("  components:")
    shift_test(exact, "dAQQ", +1, "L1 (A_QQ up)")
    shift_test(exact, "dAQC", -1, "L1 (A_QC down)")
    click.echo("  robustness, all eligible pairs, one effect per span length (amendment 4):")
    length_adjusted_test(rows, "dLR", +1, "L1 length-adjusted (LR)")
    length_adjusted_test(rows, "dAQQ", +1, "L1 length-adjusted (A_QQ up)")
    length_adjusted_test(rows, "dAQC", -1, "L1 length-adjusted (A_QC down)")
    click.echo(
        "  shown for comparison only, NOT length-controlled (amendment 3 set, within one token):"
    )
    shift_test(within_one, "dLR", +1, "L1 within one token (LR)")
    click.echo(
        "\nL2 - dLR higher in idiom-caused errors than in pairs right in both (exact length match, amendment 4)"
    )
    _report_link(exact, "dLR", "L2")
    click.echo(
        "  shown for comparison only (a linear length term does not remove the length effect, amendment 4): "
        f"all eligible pairs with the token-count covariate p = {covariate_p(rows, 'dLR'):.4f}"
    )
    click.echo(
        "\nL3 (exploratory) - tokens after the text: attention to the span up, to the rest of the text down"
    )
    shift_test(rows, "dAUS", +1, "L3 (A_US up)")
    shift_test(rows, "dAUC", -1, "L3 (A_UC down)")
    click.echo("\nOriginal answer-position measure on the same run (design sections 2-4):")
    old = pair_rows(d)
    shift_test(old, "dS_tok", +1, "A1 per token")
    shift_test(old, "dC", -1, "A2")
    r = link_test(old, "dS", "idiom_caused")
    click.echo(
        f"  A3: lean {r['lean']:.0f}/{r['models']:.0f}, pooled p = {r['p']:.4f}, leave-one-pair-out p = {r['loo']:.4f}, "
        f"each pair once p = {r['pair']:.4f}"
    )


if __name__ == "__main__":
    main()
