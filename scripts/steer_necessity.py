"""Proposal A (plan v3 O57, decided 2026-12-10): is the figurative reading NECESSARY for correct task answers?

Per model: the IdioLink figurative-vs-literal direction (mean difference at the idiom's last token, at the model's
chosen layer and context from the direction run) is added in the literal direction after decoder block 2 at the
idiom's last token (IdioSteer §4.1-4.3: source layer mid-to-late, injection layer 2), inside the normal MNLI prompt.
Outcome: the answer chosen by option log-probabilities and p_gold (as `eval.base.attach_option_scores`), on pairs
answered correctly in both versions without a push.

Push strength: alpha = factor x ||mean difference|| (IdioSteer App. H). The factor is calibrated on IdioLink only:
the smallest factor in a fixed grid at which IdioLink figurative sentences, pushed, reach the literal mean at the
source layer (rescaled score <= -1). Conditions per pair: literal push on the idiomatic version at 0.5x / 1x / 2x the
calibrated factor; the same pushes at the literal replacement's last token in the twin (control 1); equal-norm random
directions on the idiomatic version (control 2: 3 directions at 1x and 2x); a figurative push at 1x (expected to do
nothing: IdioSteer's sign asymmetry).

  python -m scripts.steer_necessity run --config configs/eval/llama3p2_3b_instruct.yaml \\
      --layers-from local/audit/t4_run_2026-12-09/chosen_layers.csv --out-dir results_steer
  python -m scripts.steer_necessity summary --out-dir results_steer

Resumable (author rule 2026-12-18): progress is appended every 25 pairs to `<model>_<dataset>_steer.partial.csv`, with
the processed pair ids in `.done.txt`; the direction and calibration are cached (`_steer_calibration.json`,
`_steer_direction.npy`). A rerun continues where it stopped; a finished model (`_steer.csv`) is skipped.
"""

import json
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import torch
import yaml

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from analysis.figurative import md_direction, perm_p_fast, scale_reference
from augmentation.heldout_idioms import is_heldout
from data.figurative import read_jsonl
from eval.config import EvalConfig
from eval.registry import get_evaluator
from models.decoder_runner import DecoderRunner
from models.registry import get_model_class, get_model_spec
from scripts.figurative_direction import IDIOLINK_SENTENCES, template_prompt

INJECT_LAYER = 2  # IdioSteer §5: Li = 2 for all models
FACTOR_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
N_RANDOM = 3
N_CALIB = 60
FLUSH_EVERY = 25
Condition = tuple[str, str, float, torch.Tensor | None]
Ref = tuple[
    np.ndarray, float, float, float
]  # unit direction, ||mean difference||, rescale mid, rescale half


def _prompt_for(runner: DecoderRunner, text: str, context: str) -> tuple[str, int]:
    return (text, 0) if context == "bare" else template_prompt(runner, text)


def _direction(runner: DecoderRunner, sents: list[dict[str, Any]], layer: int, context: str) -> Ref:
    """Unit direction at `layer`, raw mean-difference norm, and the (+1 figurative / -1 literal) rescaling."""
    acts: list[np.ndarray] = []
    labels: list[int] = []
    for s in sents:
        prompt, start = _prompt_for(runner, s["text"], context)
        if start < 0:
            continue
        h = runner.residual_at(prompt, start + s["span"][0], start + s["span"][1])
        if h is not None:
            acts.append(h[layer].numpy())
            labels.append(int(s["label"]))
    a, y = np.stack(acts)[:, None, :], np.array(labels)
    v = md_direction(a, y)[0]
    raw = a[y == 1, 0].mean(0) - a[y == 0, 0].mean(0)
    mid, half = scale_reference(a, y, v[None])
    return v, float(np.linalg.norm(raw)), float(mid[0]), float(half[0])


def _calibrate(
    runner: DecoderRunner, sents: list[dict[str, Any]], ref: Ref, layer: int, context: str
) -> tuple[float, list[dict[str, float]]]:
    """Smallest grid factor at which pushed IdioLink figurative sentences reach the literal mean at `layer`."""
    v, s_md, mid, half = ref
    vt = torch.tensor(v)
    curve: list[dict[str, float]] = []
    for f in FACTOR_GRID:
        scores: list[float] = []
        for s in [s for s in sents if s["label"] == 1][:N_CALIB]:
            prompt, start = _prompt_for(runner, s["text"], context)
            h = runner.residual_at_steered(
                prompt, start + s["span"][0], start + s["span"][1], INJECT_LAYER, -f * s_md * vt
            )
            if h is not None:
                scores.append((float(h[layer].numpy() @ v) - mid) / half)
        curve.append({"factor": f, "mean_score": float(np.mean(scores))})
        if curve[-1]["mean_score"] <= -1:
            return f, curve
    return FACTOR_GRID[-1], curve


def _setup(
    runner: DecoderRunner, sents: list[dict[str, Any]], layer: int, context: str, base: str
) -> tuple[Ref, float, list[dict[str, float]]]:
    """Direction and calibrated factor, from the cache if a previous (interrupted) run saved them."""
    cal_path, vec_path = Path(f"{base}_calibration.json"), Path(f"{base}_direction.npy")
    if cal_path.exists() and vec_path.exists():
        c = json.loads(cal_path.read_text())
        ref: Ref = (np.load(vec_path), float(c["s_md"]), float(c["mid"]), float(c["half"]))
        return ref, float(c["calibrated_factor"]), list(c["curve"])
    ref = _direction(runner, sents, layer, context)
    f_cal, curve = _calibrate(runner, sents, ref, layer, context)
    np.save(vec_path, ref[0])
    cal = {
        "layer": layer,
        "context": context,
        "inject_layer": INJECT_LAYER,
        "s_md": ref[1],
        "mid": ref[2],
        "half": ref[3],
        "calibrated_factor": f_cal,
        "curve": curve,
    }
    cal_path.write_text(json.dumps(cal, indent=1))
    return ref, f_cal, curve


def _conditions(v: np.ndarray, s_md: float, f_cal: float) -> list[Condition]:
    rand = [
        r / np.linalg.norm(r)
        for r in np.random.default_rng(1).standard_normal((N_RANDOM, v.shape[0]))
    ]
    vt = torch.tensor(v)
    out: list[Condition] = [("none", "idiomatic", 0.0, None), ("none", "literal", 0.0, None)]
    for k in (0.5, 1.0, 2.0):
        a = k * f_cal * s_md
        out += [("literal_push", "idiomatic", k, -a * vt), ("literal_push", "literal", k, -a * vt)]
        if k >= 1.0:
            out += [
                (f"random{j}", "idiomatic", k, -a * torch.tensor(r)) for j, r in enumerate(rand)
            ]
    out.append(("figurative_push", "idiomatic", 1.0, f_cal * s_md * vt))
    return out


def _score_pair(
    runner: DecoderRunner,
    evaluator: Any,
    model: str,
    pair: tuple[str, Any, Any],
    conditions: list[Condition],
) -> list[dict[str, Any]]:
    """All conditions for one pair, batched per version; [] unless both versions are answered correctly without a
    push (the two unpushed baselines are scored first, so a rejected pair costs two small passes)."""
    pid, ex_i, ex_l = pair
    meta = ex_i.meta.get("idiom") or {}
    if ex_l is None or is_heldout(str(meta.get("midas_ids", ""))):
        return []
    labels = evaluator.option_labels(ex_i)
    codes, texts = [c for c, _ in labels], [t for _, t in labels]
    if str(ex_i.y) not in codes:
        return []
    gold = codes.index(str(ex_i.y))
    version = {
        "idiomatic": (evaluator.format(ex_i), (ex_i.x, *meta["idiomatic_span"])),
        "literal": (evaluator.format(ex_l), (ex_l.x, *meta["literal_span"])),
    }
    scored: dict[int, list[float]] = {}
    for pushed in (False, True):  # unpushed baselines first: both must be right
        for target in ("idiomatic", "literal"):
            fi, span = version[target]
            idx = [
                n for n, c in enumerate(conditions) if c[1] == target and (c[0] != "none") == pushed
            ]
            got = runner.score_options_steered_multi(
                fi, texts, span, INJECT_LAYER, [conditions[n][3] for n in idx]
            )
            if got is None or (not pushed and any(int(np.argmax(g)) != gold for g in got)):
                return []
            scored.update(dict(zip(idx, got, strict=True)))
    recs: list[dict[str, Any]] = []
    for n, (cond, target, k, _) in enumerate(conditions):
        p = np.exp(np.array(scored[n]) - max(scored[n]))
        p /= p.sum()
        recs.append(
            {
                "model": model,
                "id": pid,
                "idiom": meta.get("idiom", ""),
                "condition": cond,
                "target": target,
                "factor": k,
                "p_gold": float(p[gold]),
                "correct": int(int(np.argmax(p)) == gold),
            }
        )
    return recs


def _flush(rows: list[dict[str, Any]], ids: list[str], partial: Path, done_file: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(partial, mode="a", header=not partial.exists(), index=False)
    with done_file.open("a", encoding="utf-8") as f:
        f.writelines(i + "\n" for i in ids)


def _resume_state(partial: Path, done_file: Path) -> tuple[set[str], int]:
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    kept = (
        len({str(r["id"]) for r in pd.read_csv(partial).to_dict("records")})
        if partial.exists()
        else 0
    )
    return done, kept


@click.group()
def main() -> None:
    """Literal-steering necessity test (Proposal A)."""


@main.command()
@click.option("--config", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--layers-from", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--sentences", type=click.Path(exists=True, path_type=Path), default=IDIOLINK_SENTENCES
)
@click.option("--dataset", default="mnli_full", show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("results_steer"))
@click.option(
    "--limit-pairs",
    type=int,
    default=None,
    help="Stop at N kept pairs (a quick check; progress is kept).",
)
@click.option(
    "--limit-sentences",
    type=int,
    default=None,
    help="IdioLink sentences used (a quick check only).",
)
def run(
    config: Path,
    layers_from: Path,
    sentences: Path,
    dataset: str,
    out_dir: Path,
    limit_pairs: int | None,
    limit_sentences: int | None,
) -> None:
    """Direction, calibration and all push conditions for one model (resumes an interrupted run)."""
    cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    base = str(out_dir / f"{cfg.model.replace('/', '_')}_{dataset}_steer")
    path, partial, done_file = (
        Path(f"{base}.csv"),
        Path(f"{base}.partial.csv"),
        Path(f"{base}.done.txt"),
    )
    if path.exists():
        click.echo(f"{cfg.model}: done, skipped")
        return
    chosen = {str(r["model"]): r for r in pd.read_csv(layers_from).to_dict("records")}
    if cfg.model not in chosen:
        raise click.ClickException(f"{cfg.model} not in {layers_from}")
    layer, context = int(chosen[cfg.model]["layer"]), str(chosen[cfg.model]["context"])
    runner = cast(type[DecoderRunner], get_model_class(cfg.model))(
        get_model_spec(cfg.model), precision=cfg.precision
    )
    sents = read_jsonl(sentences)
    if limit_sentences:
        pick = np.random.default_rng(0).choice(len(sents), limit_sentences, replace=False)
        sents = [sents[i] for i in sorted(pick)]
    ref, f_cal, curve = _setup(runner, sents, layer, context, base)
    click.echo(
        f"{cfg.model}: layer {layer} ({context}), ||mean diff|| {ref[1]:.3g}, calibrated factor {f_cal}"
    )
    click.echo(f"  calibration curve: {curve}")
    conditions = _conditions(ref[0], ref[1], f_cal)
    evaluator = get_evaluator(dataset)(cfg)
    rows = {
        var: {r.id: r for r in evaluator.load_rows(Path("datasets_out") / dataset / f"{var}.csv")}
        for var in ("idiomatic", "span_literal")
    }
    done, kept = _resume_state(partial, done_file)
    if done:
        click.echo(f"  resuming: {len(done)} pairs already processed, {kept} kept")
    buf: list[dict[str, Any]] = []
    buf_ids: list[str] = []
    for i, ex_i in rows["idiomatic"].items():
        if i in done:
            continue
        if limit_pairs and kept >= limit_pairs:
            break
        recs = _score_pair(
            runner, evaluator, cfg.model, (i, ex_i, rows["span_literal"].get(i)), conditions
        )
        buf += recs
        buf_ids.append(i)
        kept += bool(recs)
        if len(buf_ids) >= FLUSH_EVERY:
            _flush(buf, buf_ids, partial, done_file)
            done |= set(buf_ids)
            buf, buf_ids = [], []
            click.echo(f"  {len(done)} of {len(rows['idiomatic'])} processed, {kept} kept (saved)")
    _flush(buf, buf_ids, partial, done_file)
    if limit_pairs:
        click.echo(
            f"{cfg.model}: stopped at {kept} kept pairs (--limit-pairs); progress kept in {partial}"
        )
        return
    if partial.exists():
        partial.replace(path)
    else:
        pd.DataFrame().to_csv(path, index=False)
    click.echo(f"{cfg.model}: wrote {path} ({kept} pairs right in both versions)")


def _break_rates(recs: list[dict[str, Any]]) -> dict[tuple[str, str, str, float], float]:
    """(model, pair, condition|target, factor) -> share of pushes that turned a right answer wrong."""
    broke: dict[tuple[str, str, str, float], list[int]] = {}
    for r in recs:
        if r["condition"] == "none":
            continue
        cond = "random" if str(r["condition"]).startswith("random") else str(r["condition"])
        key = (str(r["model"]), str(r["id"]), f"{cond}|{r['target']}", float(r["factor"]))
        broke.setdefault(key, []).append(1 - int(r["correct"]))
    return {k: float(np.mean(v)) for k, v in broke.items()}


@main.command()
@click.option(
    "--out-dir", type=click.Path(exists=True, path_type=Path), default=Path("results_steer")
)
def summary(out_dir: Path) -> None:
    """Break rate per condition; main test = literal push on the idiomatic version vs the twin and random controls,
    per model first (POOLED rows marked 'all'); p = paired permutation (labels swapped within pair)."""
    recs: list[dict[str, Any]] = []
    for f in sorted(out_dir.glob("*_steer.csv")):
        recs += cast(list[dict[str, Any]], pd.read_csv(f).to_dict("records"))
    per = _break_rates(recs)
    models = sorted({k[0] for k in per})
    conds = sorted({(k[2], k[3]) for k in per})
    click.echo("Break rate (%) per model, condition and factor (x calibrated):")
    for m in models:
        cells = []
        for c, f in conds:
            vals = [v for k, v in per.items() if k[0] == m and k[2] == c and k[3] == f]
            cells.append(f"{c}@{f:g} {100 * float(np.mean(vals)):.1f}")
        click.echo(f"  {m:26} " + " | ".join(cells))
    rng = np.random.default_rng(0)
    click.echo("\nMain test: literal push on the idiomatic version vs controls")
    for m in [*models, "all"]:
        for f in (1.0, 2.0):
            for ctrl in ("literal_push|literal", "random|idiomatic"):
                a_list: list[float] = []
                b_list: list[float] = []
                for k, v in per.items():
                    if m in ("all", k[0]) and k[2] == "literal_push|idiomatic" and k[3] == f:
                        other = per.get((k[0], k[1], ctrl, f))
                        if other is not None:
                            a_list.append(v)
                            b_list.append(other)
                if not a_list:
                    continue
                a, b = np.array(a_list), np.array(b_list)
                vals = np.concatenate([a, b])
                grp = np.concatenate([np.ones(len(a), bool), np.zeros(len(b), bool)])
                cells = np.concatenate([np.arange(len(a)), np.arange(len(b))]).astype(str)
                p = perm_p_fast(vals, grp, cells, 5000, rng)
                click.echo(
                    f"  {m:26} x{f:g} vs {ctrl:22} pairs {len(a):4}  "
                    f"break {100 * a.mean():5.1f}% vs {100 * b.mean():5.1f}%  p={p:.4f}"
                )


if __name__ == "__main__":
    main()
