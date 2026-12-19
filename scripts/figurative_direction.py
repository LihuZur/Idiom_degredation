"""Figurative direction per model, validity on held-out idioms, and the figurative reading of our idioms vs the
model's errors. See `analysis/figurative.py`. Test A (plan v3 O42, 2026-11-20) built it on MAGPIE; since the advisor
meeting of 2026-12-04 (plan v3 D1, D2) it is built on the IdioLink train split and read across the four pair groups.

  python -m scripts.figurative_direction prepare-idiolink   # local: IdioLink train -> datasets_out/figurative_idiolink/
  python -m scripts.figurative_direction run --config configs/eval/gemma3_4b_it.yaml \
      --sentences datasets_out/figurative_idiolink/sentences.jsonl --folds idiom --tasks mnli --suffix _full \
      --results-dir results_full --out-dir results_figurative_idiolink                       # Colab GPU
  python -m scripts.figurative_direction summary --out-dir results_figurative_idiolink      # local
  python -m scripts.figurative_direction prepare      # (test A) MAGPIE -> datasets_out/figurative_magpie/
  python -m scripts.figurative_direction run --config configs/eval/qwen3p5_7b_instruct.yaml   # Colab GPU
  python -m scripts.figurative_direction summary      # local, from the downloaded CSVs

Gemma-3: add `--whiten` and a separate `--out-dir` (massive activations, IdioSteer App. R; plan O59).

`run` writes `<model>_validity.csv` (held-out AUC per context and layer) and `<model>_scores.csv` (idiom scores
per context and layer, joined with correctness and p_gold from --results-dir) to --out-dir; a model with both files
is skipped, so a stopped Colab session resumes. Pairs whose idiom is a held-out IdioLink idiom are left out
(`augmentation/heldout_idioms.py`; 13 of the 795 MNLI pairs). `score_rand<k>` columns: the same item read along
`N_RANDOM` random unit directions (control: a random direction should not separate the groups).
"""

import csv
import json
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import yaml

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from analysis.figurative import (
    N_RANDOM,
    at_best,
    best_layers,
    cv_auc_by_layer,
    depth_table,
    four_groups,
    group_contrasts,
    group_tests,
    idiom_folds,
    md_direction,
    project,
    random_control,
    random_directions,
    rescale,
    scale_reference,
    score_vs_pgold,
    whiten,
    whiten_stats,
)
from analysis.interp import group_of
from augmentation.heldout_idioms import is_heldout
from data.figurative import read_jsonl, select_idiolink, select_magpie, write_jsonl
from eval.config import EvalConfig
from eval.registry import get_evaluator
from models.base import FormattedInput
from models.decoder_runner import DecoderRunner
from models.registry import get_model_class, get_model_spec

MAGPIE = Path("data/norms/_files/magpie/MAGPIE_unfiltered.jsonl")
SENTENCES = Path("datasets_out/figurative_magpie/sentences.jsonl")
IDIOLINK = Path.home() / "Documents/NLP_research/data/IdioLink_hf/data/train"
IDIOLINK_SENTENCES = Path("datasets_out/figurative_idiolink/sentences.jsonl")
INSTRUCTION = "Read the following text.\n\nText: "  # neutral wrapper for the `template` context
CONTEXTS = ("bare", "template")


@click.group()
def main() -> None:
    """Figurative direction (interpretability test A)."""


@main.command()
@click.option("--magpie", type=click.Path(exists=True, path_type=Path), default=MAGPIE)
@click.option("--out", type=click.Path(path_type=Path), default=SENTENCES)
@click.option("--suffix", default="_v3poc3", show_default=True)
def prepare(magpie: Path, out: Path, suffix: str) -> None:
    """Select balanced figurative / literal MAGPIE sentences, excluding the idioms of our POC pairs."""
    poc: set[str] = set()
    for f in Path("datasets_out").glob(f"*{suffix}/idiomatic.csv"):
        with f.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                poc.add(str(json.loads(r["meta"])["idiom"]["idiom"]).lower())
    rows = select_magpie(read_jsonl(magpie), poc)
    write_jsonl(rows, out)
    types = {r["idiom"] for r in rows}
    fig = sum(r["label"] for r in rows)
    click.echo(
        f"{out}: {len(rows)} sentences ({fig} figurative, {len(rows) - fig} literal), {len(types)} idioms; "
        f"{len(poc)} POC idioms excluded. Upload the folder to Drive: Idiom_degredation/datasets_out/"
    )


@main.command("prepare-idiolink")
@click.option("--train-dir", type=click.Path(exists=True, path_type=Path), default=IDIOLINK)
@click.option("--out", type=click.Path(path_type=Path), default=IDIOLINK_SENTENCES)
def prepare_idiolink(train_dir: Path, out: Path) -> None:
    """IdioLink train split -> figurative / literal sentences with the idiom span (IdioSteer App. C selection)."""
    records: list[dict[str, Any]] = []
    for name in ("indexes.json", "queries.json"):
        records += json.loads((train_dir / name).read_text(encoding="utf-8"))
    rows = select_idiolink(records)
    write_jsonl(rows, out)
    fig = sum(r["label"] for r in rows)
    click.echo(
        f"{out}: {len(rows)} sentences ({fig} figurative, {len(rows) - fig} literal), "
        f"{len({r['idiom'] for r in rows})} idioms (IdioSteer App. C: 1,683 = 629 + 1,054). "
        "Upload the folder to Drive: Idiom_degredation/datasets_out/"
    )


def template_prompt(runner: DecoderRunner, text: str) -> tuple[str, int]:
    fi = FormattedInput(
        id="x", prompt="", meta={"messages": [{"role": "user", "content": INSTRUCTION + text}]}
    )
    prompt = runner.prompt_text(fi)
    return prompt, prompt.find(text)


def _collect(
    runner: DecoderRunner, sents: list[dict[str, Any]], context: str
) -> tuple[np.ndarray, np.ndarray]:
    acts: list[np.ndarray] = []
    keep: list[int] = []
    for n, s in enumerate(sents):
        lo, hi = s["span"]
        if context == "bare":
            prompt, start = s["text"], 0
        else:
            prompt, start = template_prompt(runner, s["text"])
        if start < 0:
            continue
        h = runner.residual_at(prompt, start + lo, start + hi)
        if h is not None:
            # float32: Gemma's residual stream has values beyond the float16 range (65,504), which became inf / NaN
            acts.append(h.numpy().astype(np.float32))
            keep.append(n)
    out = np.stack(acts)
    if not np.isfinite(out).all():
        raise click.ClickException(
            f"non-finite activations in {context} context: check the model's dtype"
        )
    return out, np.array(keep)


def _poc_rows(
    runner: DecoderRunner,
    cfg: EvalConfig,
    dataset: str,
    results_dir: Path,
    directions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    random: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    stats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    evaluator = get_evaluator(dataset)(cfg)
    rows = {
        v: {r.id: r for r in evaluator.load_rows(Path("datasets_out") / dataset / f"{v}.csv")}
        for v in ("idiomatic", "span_literal")
    }
    res_path = results_dir / dataset / f"{cfg.model.replace('/', '_')}.json"
    res = {str(t["id"]): t for t in json.loads(res_path.read_text(encoding="utf-8"))["per_task"]}
    out: list[dict[str, Any]] = []
    for i, ex_idi in rows["idiomatic"].items():
        ex_lit, t = rows["span_literal"].get(i), res.get(i)
        meta = ex_idi.meta.get("idiom") or {}
        if ex_lit is None or t is None or is_heldout(str(meta.get("midas_ids", ""))):
            continue
        acts: dict[str, np.ndarray] = {}
        for name, ex, key in (("idi", ex_idi, "idiomatic_span"), ("lit", ex_lit, "literal_span")):
            span = (ex.meta.get("idiom") or {}).get(key)
            prompt = runner.prompt_text(evaluator.format(ex))
            start = prompt.find(ex.x)
            h = (
                runner.residual_at(prompt, start + int(span[0]), start + int(span[1]))
                if span and start >= 0
                else None
            )
            if h is not None:
                acts[name] = h.numpy()[None]
        if len(acts) < 2:  # noqa: PLR2004 - both versions needed
            continue
        lit_c, idi_c = int(bool(t["span_literal"]["correct"])), int(bool(t["idiomatic"]["correct"]))
        base = {
            "model": cfg.model,
            "task": dataset,
            "id": i,
            "idiom": meta.get("idiom", ""),
            "midas_ids": meta.get("midas_ids", ""),
            "inventory_source": meta.get("inventory_source", ""),
            "log_freq": meta.get("log_freq"),
            "familiarity": meta.get("familiarity"),
            "opacity": meta.get("opacity"),
            "lit_correct": lit_c,
            "idi_correct": idi_c,
            "group": group_of(lit_c, idi_c),
            "pg_lit": t["span_literal"].get("p_gold"),
            "pg_idi": t["idiomatic"].get("p_gold"),
            "whitened": int(stats is not None),
        }
        for context, (v, mid, half) in directions.items():
            a_idi, a_lit = acts["idi"], acts["lit"]
            if stats is not None:
                a_idi, a_lit = whiten(a_idi, *stats[context]), whiten(a_lit, *stats[context])
            s_idi = rescale(project(a_idi, v), mid, half)[0]
            s_lit = rescale(project(a_lit, v), mid, half)[0]
            s_rand = [rescale(project(a_idi, rv), rm, rh)[0] for rv, rm, rh in random[context]]
            n_layers = len(s_idi)
            out += [
                {
                    **base,
                    "context": context,
                    "layer": k,
                    "depth": k / max(n_layers - 1, 1),
                    "score_idi": float(s_idi[k]),
                    "score_lit": float(s_lit[k]),
                    **{f"score_rand{j}": float(r[k]) for j, r in enumerate(s_rand)},
                }
                for k in range(n_layers)
            ]
    return out


@main.command()
@click.option(
    "--config",
    "configs",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option("--sentences", type=click.Path(exists=True, path_type=Path), default=SENTENCES)
@click.option("--tasks", default="sst2,mnli,agnews,siqa", show_default=True)
@click.option("--suffix", default="_v3poc3", show_default=True)
@click.option("--results-dir", type=click.Path(path_type=Path), default=Path("results_prob"))
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("results_figurative"))
@click.option(
    "--folds",
    type=click.Choice(["5", "idiom"]),
    default="5",
    show_default=True,
    help="Held-out check: 5 idiom-disjoint folds (test A), or each idiom held out in turn (IdioLink, plan v3 D2).",
)
@click.option(
    "--whiten/--no-whiten",
    "do_whiten",
    default=False,
    help="Z-score every dimension (per layer, statistics from the direction sentences) before building and reading"
    " the direction: needed for Gemma-3's massive activations (IdioSteer App. R; plan O59). Use a separate --out-dir.",
)
def run(
    configs: tuple[Path, ...],
    sentences: Path,
    tasks: str,
    suffix: str,
    results_dir: Path,
    out_dir: Path,
    folds: str,
    do_whiten: bool,
) -> None:
    """Directions, held-out validity and idiom scores for each model."""
    sents = read_jsonl(sentences)
    out_dir.mkdir(parents=True, exist_ok=True)
    for config in configs:
        cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
        stem = cfg.model.replace("/", "_")
        vpath, spath = out_dir / f"{stem}_validity.csv", out_dir / f"{stem}_scores.csv"
        if vpath.exists() and spath.exists():
            click.echo(f"{cfg.model}: done, skipped")
            continue
        runner = cast(type[DecoderRunner], get_model_class(cfg.model))(
            get_model_spec(cfg.model), precision=cfg.precision
        )
        validity: list[dict[str, Any]] = []
        directions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        random: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for context in CONTEXTS:
            acts, keep = _collect(runner, sents, context)
            if do_whiten:
                # label-free statistics over all direction sentences (held-out folds included, as IdioSteer App. R)
                stats[context] = whiten_stats(acts)
                acts = whiten(acts, *stats[context])
            labels = np.array([sents[n]["label"] for n in keep])
            names = [sents[n]["idiom"] for n in keep]
            fold_of = idiom_folds(names, k=len(set(names)) if folds == "idiom" else 5)
            cv = cv_auc_by_layer(acts, labels, fold_of)
            n_layers = cv.shape[1]
            validity += [
                {
                    "model": cfg.model,
                    "context": context,
                    "layer": k,
                    "depth": k / max(n_layers - 1, 1),
                    "sentences": len(keep),
                    "auc_mean": float(np.nanmean(cv[:, k])),
                    "auc_min": float(np.nanmin(cv[:, k])),
                    "whitened": int(do_whiten),
                }
                for k in range(n_layers)
            ]
            v = md_direction(acts, labels)
            directions[context] = (v, *scale_reference(acts, labels, v))
            random[context] = random_directions(acts, labels, N_RANDOM, seed=0)
            click.echo(
                f"  {cfg.model} {context}: {len(keep)} sentences, best held-out AUC {np.nanmax(cv.mean(0)):.3f}"
            )
            del acts
        scores: list[dict[str, Any]] = []
        for task in tasks.split(","):
            scores += _poc_rows(
                runner,
                cfg,
                f"{task}{suffix}",
                results_dir,
                directions,
                random,
                stats if do_whiten else None,
            )
        pd.DataFrame(validity).to_csv(vpath, index=False)
        pd.DataFrame(scores).to_csv(spath, index=False)
        click.echo(f"{cfg.model}: wrote {vpath.name}, {spath.name} ({len(scores)} score rows)")
        del runner
        try:
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()
        except Exception:
            pass


@main.command()
@click.option(
    "--out-dir", type=click.Path(exists=True, path_type=Path), default=Path("results_figurative")
)
def summary(out_dir: Path) -> None:
    """Validity per model and depth; POC idiom scores; idiom score vs errors and p_gold drop."""
    validity = pd.concat(
        [pd.read_csv(f) for f in sorted(out_dir.glob("*_validity.csv"))], ignore_index=True
    )
    scores = pd.concat(
        [pd.read_csv(f) for f in sorted(out_dir.glob("*_scores.csv"))], ignore_index=True
    )
    best = best_layers(validity)
    chosen = at_best(scores, best)
    fmt = {"display.width": 220, "display.max_rows": 300, "display.float_format": "{:.3f}".format}
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        click.echo("1. Held-out AUC (idiom-disjoint folds), best layer per depth quarter:")
        click.echo(depth_table(validity).to_string(index=False))
        click.echo(
            "\n2. Chosen context and layer per model (best mean held-out AUC; chosen on the direction sentences only):"
        )
        click.echo(best.to_string(index=False))
        click.echo(
            "\n3. POC idioms: mean score (+1 = typical figurative use, -1 = typical literal use);"
        )
        click.echo(
            "   score_lit = the literal replacement read along the same direction (reference):"
        )
        means = cast(pd.DataFrame, chosen.groupby("task")[["score_idi", "score_lit"]].mean())
        click.echo(means.to_string())
        click.echo(
            "\n4. Idiom score: items wrong only with the idiom vs right in both (control: wrong only with literal):"
        )
        click.echo(group_tests(chosen).to_string(index=False))
        click.echo(
            "\n5. Idiom score vs p_gold drop (literal - idiomatic), centred within model and task:"
        )
        click.echo(score_vs_pgold(chosen).to_string(index=False))
        click.echo("\n6. Four pair groups (plan v3 D1): pairs and mean idiom score per group:")
        groups = four_groups(chosen)
        click.echo(groups.to_string(index=False))
        click.echo(
            "\n7. Group contrasts of the idiom score per (task, model) and pooled; diff_sd = difference in SD units;"
            "\n   p: labels permuted within model x task; p_within_idiom: within model x task x idiom;"
            "\n   p_freq: after removing log frequency (pairs with a frequency; all MNLI pairs have one):"
        )
        contrasts = group_contrasts(chosen)
        click.echo(contrasts.to_string(index=False))
        if any(c.startswith("score_rand") for c in chosen.columns):
            click.echo("\n8. Random-direction control (idiom-only errors vs both right, SD units):")
            control = random_control(chosen)
            click.echo(control.to_string(index=False))
            control.to_csv(out_dir / "random_control.csv", index=False)
    groups.to_csv(out_dir / "four_groups.csv", index=False)
    contrasts.to_csv(out_dir / "group_contrasts.csv", index=False)
    best.to_csv(out_dir / "chosen_layers.csv", index=False)
    chosen.to_csv(out_dir / "scores_at_chosen.csv", index=False)


if __name__ == "__main__":
    main()
