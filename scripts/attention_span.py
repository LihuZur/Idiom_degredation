"""Attention test (plan O64; design `paper_preparations/ATTENTION_TEST_DESIGN_2026-12-26.md`, fixed before any data).

For each pair, model and version, the attention weights from the last prompt token (where the answer is produced),
averaged over heads, are summed per layer over three token sets: S = the idiom (idiomatic version) or its plain-meaning
replacement (twin), C = the rest of the task text, K = the 4 tokens just before S, or just after it when S is near the start
(identical in both versions).

  python -m scripts.attention_span run --config configs/eval/qwen3p5_4b.yaml --dataset siqa_full \
      --results-dir results_full --out-dir results_attention            # GPU (Colab)
  python -m scripts.attention_span summary --out-dir results_attention --dataset siqa_full     # local

`run` is resumable (author rule 2026-12-18): rows are appended every 50 pairs to `<model>_<dataset>_attention.partial.csv`
with the processed ids in `.done.txt`; a rerun continues, and a finished model (`..._attention.csv`) is skipped.
"""

import json
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from augmentation.heldout_idioms import is_heldout
from eval.config import EvalConfig
from eval.registry import get_evaluator
from models.decoder_runner import DecoderRunner, span_token_indices
from models.registry import get_model_class, get_model_spec

FLUSH_EVERY = 50
N_CONTROL = 4  # tokens before the span used as the control set K (design §2)
ALPHA = 0.05
Row = dict[str, Any]


def masses(
    attn: np.ndarray, offsets: list[tuple[int, int]], text_lo: int, text_hi: int, lo: int, hi: int
) -> dict[str, Any] | None:
    """Per-layer attention mass on S (the span), C (the rest of the task text) and K (the tokens before S)."""
    s_idx = span_token_indices(offsets, lo, hi)
    t_idx = span_token_indices(offsets, text_lo, text_hi)
    if not s_idx or not t_idx:
        return None
    first, last = s_idx[0], s_idx[-1]
    k_idx = [i for i in t_idx if i < first][-N_CONTROL:]
    if (
        len(k_idx) < N_CONTROL
    ):  # span near the start of a short text: use the tokens just after it (amendment §6)
        k_idx = [i for i in t_idx if i > last][:N_CONTROL]
    if len(k_idx) < N_CONTROL:
        return None
    s_set = set(s_idx)
    c_idx = [i for i in t_idx if i not in s_set]
    return {
        "S": attn[:, s_idx].sum(axis=1),
        "C": attn[:, c_idx].sum(axis=1),
        "K": attn[:, k_idx].sum(axis=1),
        "n_span": len(s_idx),
    }


@click.group()
def main() -> None:
    """Attention to the idiom vs its literal twin (plan O64)."""


def _pair_masses(
    runner: DecoderRunner, evaluator: Any, ex_idi: Any, ex_lit: Any
) -> dict[str, dict[str, Any]] | None:
    """Masses for both versions of one pair, or None if a span cannot be located in either prompt."""
    got: dict[str, dict[str, Any]] = {}
    for version, ex, key in (
        ("idiomatic", ex_idi, "idiomatic_span"),
        ("literal", ex_lit, "literal_span"),
    ):
        span = (ex.meta.get("idiom") or {}).get(key)
        prompt = runner.prompt_text(evaluator.format(ex))
        start = prompt.find(ex.x)
        a = runner.attention_from_last(prompt) if span and start >= 0 else None
        m = (
            masses(
                a[0].numpy(),
                a[1],
                start,
                start + len(ex.x),
                start + int(span[0]),
                start + int(span[1]),
            )
            if a is not None and span
            else None
        )
        if m is None:
            return None
        got[version] = m
    return got


def _rows_for(
    model: str, dataset: str, pair_id: str, got: dict[str, dict[str, Any]], t: dict[str, Any]
) -> list[Row]:
    lit_c, idi_c = int(bool(t["span_literal"]["correct"])), int(bool(t["idiomatic"]["correct"]))
    return [
        {
            "model": model,
            "task": dataset,
            "id": pair_id,
            "version": version,
            "layer": k,
            "S": float(m["S"][k]),
            "C": float(m["C"][k]),
            "K": float(m["K"][k]),
            "n_span": m["n_span"],
            "lit_correct": lit_c,
            "idi_correct": idi_c,
        }
        for version, m in got.items()
        for k in range(len(m["S"]))
    ]


@main.command()
@click.option("--config", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dataset", default="siqa_full", show_default=True)
@click.option("--results-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("results_attention"))
@click.option(
    "--limit", type=int, default=None, help="First N pairs only (a quick check; progress is kept)."
)
def run(config: Path, dataset: str, results_dir: Path, out_dir: Path, limit: int | None) -> None:
    """Attention masses per pair, version and layer for one model (resumes an interrupted run)."""
    cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
    stem = cfg.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = str(out_dir / f"{stem}_{dataset}_attention")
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
    buf: list[dict[str, Any]] = []
    buf_ids: list[str] = []
    skipped = 0
    n_done = len(done)

    def flush() -> None:
        if buf:
            pd.DataFrame(buf).to_csv(partial, mode="a", header=not partial.exists(), index=False)
        with done_file.open("a", encoding="utf-8") as f:
            f.writelines(i + "\n" for i in buf_ids)

    ids = list(rows["idiomatic"])
    for i in ids:
        if i in done:
            continue
        if limit and n_done >= limit:
            break
        ex_idi, ex_lit, t = rows["idiomatic"][i], rows["span_literal"].get(i), res.get(i)
        meta = ex_idi.meta.get("idiom") or {}
        if ex_lit is None or t is None or is_heldout(str(meta.get("midas_ids", ""))):
            continue
        got = _pair_masses(runner, evaluator, ex_idi, ex_lit)
        buf_ids.append(i)
        n_done += 1
        if got is None:
            skipped += 1
        else:
            buf.extend(_rows_for(cfg.model, dataset, i, got, t))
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
    click.echo(
        f"{cfg.model}: wrote {path} ({skipped} pairs skipped: span not found or too close to the start)"
    )


GROUPS = {
    (1, 1): "both_right",
    (1, 0): "idiom_caused",
    (0, 1): "literal_caused",
    (0, 0): "both_wrong",
}


def pair_rows(d: pd.DataFrame) -> list[Row]:
    """One record per (model, pair): layer-averaged masses per version, their differences and the outcome group."""
    acc: dict[tuple[str, str, str], list[float]] = {}
    outcome: dict[tuple[str, str], tuple[int, int]] = {}
    for rec in cast(list[dict[str, Any]], d.to_dict("records")):
        key = (str(rec["model"]), str(rec["id"]), str(rec["version"]))
        a = acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0])
        for n, col in enumerate(("S", "C", "K", "n_span")):
            a[n] += float(rec[col])
        a[4] += 1.0
        outcome[key[:2]] = (int(rec["lit_correct"]), int(rec["idi_correct"]))
    rows: list[Row] = []
    for (m, i), lc_ic in outcome.items():
        a, b = acc.get((m, i, "idiomatic")), acc.get((m, i, "literal"))
        if a is None or b is None:
            continue
        ai, bi = [x / a[4] for x in a[:4]], [x / b[4] for x in b[:4]]
        rows.append(
            {
                "model": m,
                "id": i,
                "dS": ai[0] - bi[0],
                "dC": ai[1] - bi[1],
                "dK": ai[2] - bi[2],
                "dS_tok": ai[0] / ai[3] - bi[0] / bi[3],
                "dn": ai[3] - bi[3],
                "group": GROUPS[lc_ic],
            }
        )
    return rows


def holm(ps: dict[str, float]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    order = sorted(ps.items(), key=lambda kv: kv[1])
    for j, (m, p) in enumerate(order):
        if p > ALPHA / (len(ps) - j):
            out.update({k: False for k, _ in order[j:]})
            break
        out[m] = True
    return out


def by_key(rows: list[Row], key: str) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = {}
    for r in rows:
        out.setdefault(str(r[key]), []).append(r)
    return out


def shift_test(rows: list[Row], col: str, sign: int, label: str) -> None:
    """A1 / A2: per model one-sided Wilcoxon (Holm) and each pair once (sign test on the model mean)."""
    alt = "greater" if sign > 0 else "less"
    ps: dict[str, float] = {}
    for m, g in sorted(by_key(rows, "model").items()):
        v = np.array([float(r[col]) for r in g])
        ps[m] = float(cast(Any, wilcoxon(v, alternative=alt)).pvalue)
        click.echo(
            f"  {m:26} mean {v.mean():+.5f}  share {'>' if sign > 0 else '<'} 0: "
            f"{100 * float(np.mean(v * sign > 0)):.0f}%  one-sided p = {ps[m]:.4f}"
        )
    sig = holm(ps)
    per_pair = [
        float(np.mean([float(r[col]) for r in g])) * sign for g in by_key(rows, "id").values()
    ]
    up, down = sum(x > 0 for x in per_pair), sum(x < 0 for x in per_pair)
    p_pair = float(cast(Any, binomtest(up, up + down, alternative="greater")).pvalue)
    verdict = (
        "SUPPORTED" if sum(sig.values()) > len(sig) / 2 and p_pair < ALPHA else "NOT SUPPORTED"
    )
    click.echo(
        f"  Holm: significant in {sum(sig.values())} of {len(sig)} models | each pair once: {up} vs {down}, "
        f"one-sided p = {p_pair:.4g}  ->  {label} {verdict}"
    )


def _with_z(rows: list[Row], col: str) -> list[Row]:
    out: list[Row] = []
    for g in by_key(rows, "model").values():
        v = np.array([float(r[col]) for r in g])
        sd = float(v.std(ddof=1)) or 1.0
        out += [{**r, "z": (float(r[col]) - float(v.mean())) / sd} for r in g]
    return out


def _logit_p(d: pd.DataFrame, extra: str = "") -> tuple[float, float]:
    """One-sided p (predicted direction: positive) of z, model fixed effects, clustered by pair."""
    r = smf.logit(f"y ~ z{extra} + C(model)", d).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d["id"])[0]}
    )
    b, p2 = float(r.params["z"]), float(r.pvalues["z"])
    return b, p2 / 2 if b > 0 else 1 - p2 / 2


def link_test(rows: list[Row], col: str, err: str) -> dict[str, float]:
    """A3: within-model z of `col` in `err` pairs vs pairs right in both."""
    zr = _with_z(rows, col)
    sub = [{**r, "y": int(r["group"] == err)} for r in zr if r["group"] in (err, "both_right")]
    d = pd.DataFrame(sub)
    lean = 0
    for g in by_key(sub, "model").values():
        hit = [float(r["z"]) for r in g if r["y"] == 1]
        rest = [float(r["z"]) for r in g if r["y"] == 0]
        lean += int(bool(hit) and float(np.mean(hit)) > float(np.mean(rest)))
    b, p = _logit_p(d)
    ids = sorted({str(r["id"]) for r in sub if r["y"] == 1})
    worst = (
        max(_logit_p(cast(pd.DataFrame, d[d["id"] != i]))[1] for i in ids) if ids else float("nan")
    )
    by_pair = by_key(zr, "id")
    mean_z = {i: float(np.mean([float(r["z"]) for r in g])) for i, g in by_pair.items()}
    any_err = [mean_z[i] for i, g in by_pair.items() if any(r["group"] == err for r in g)]
    all_right = [
        mean_z[i] for i, g in by_pair.items() if all(r["group"] == "both_right" for r in g)
    ]
    p_pair = float(cast(Any, mannwhitneyu(any_err, all_right, alternative="greater")).pvalue)
    n_models = len(by_key(sub, "model"))
    return {"lean": lean, "models": n_models, "b": b, "p": p, "loo": worst, "pair": p_pair}


def covariate_p(rows: list[Row], col: str = "dS") -> float:
    """A3 with the token-count difference as a covariate."""
    dn = np.array([float(r["dn"]) for r in rows])
    mu, sd = float(dn.mean()), float(dn.std(ddof=1)) or 1.0
    zr = _with_z(rows, col)
    sub = [
        {**r, "y": int(r["group"] == "idiom_caused"), "dn_z": (float(r["dn"]) - mu) / sd}
        for r in zr
        if r["group"] in ("idiom_caused", "both_right")
    ]
    return _logit_p(pd.DataFrame(sub), " + dn_z")[1]


@main.command()
@click.option(
    "--out-dir", type=click.Path(exists=True, path_type=Path), default=Path("results_attention")
)
@click.option("--dataset", default="siqa_full", show_default=True)
def summary(out_dir: Path, dataset: str) -> None:
    """A1-A3 with the decision rules of the design (sections 3-4)."""
    files = sorted(out_dir.glob(f"*_{dataset}_attention.csv"))
    if not files:
        raise click.ClickException(f"no finished attention files for {dataset} in {out_dir}")
    rows = pair_rows(
        pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files], ignore_index=True)
    )
    click.echo(f"{dataset}: {len(by_key(rows, 'model'))} models, {len(by_key(rows, 'id'))} pairs")
    click.echo("\nA1 - the idiom receives more attention than its twin (dS > 0)")
    shift_test(rows, "dS", +1, "A1")
    click.echo("\nA2 - the rest of the text receives less attention with the idiom (dC < 0)")
    shift_test(rows, "dC", -1, "A2")
    click.echo("\nA3 - dS higher in idiom-caused errors than in pairs right in both")
    main_r = link_test(rows, "dS", "idiom_caused")
    lit_r = link_test(rows, "dS", "literal_caused")
    for label, r in (
        ("per token", link_test(rows, "dS_tok", "idiom_caused")),
        ("control span K", link_test(rows, "dK", "idiom_caused")),
        ("control: literal-caused errors", lit_r),
    ):
        click.echo(
            f"  {label:32} lean {r['lean']:.0f}/{r['models']:.0f}, pooled p = {r['p']:.4f}, "
            f"leave-one-pair-out p = {r['loo']:.4f}, each pair once p = {r['pair']:.4f}"
        )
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
    click.echo(
        f"  MAIN (dS): lean {main_r['lean']:.0f}/{main_r['models']:.0f}, pooled one-sided p = {main_r['p']:.4f}, "
        f"leave-one-pair-out p = {main_r['loo']:.4f}, each pair once p = {main_r['pair']:.4f}; "
        f"with the token-count covariate p = {covariate_p(rows):.4f}"
    )
    click.echo(f"  RULE (design section 4) -> A3 {verdict}")


if __name__ == "__main__":
    main()
