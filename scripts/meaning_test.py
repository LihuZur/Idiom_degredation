"""Proposal C (plan v3 O60, author go-ahead 2026-12-18): does the model KNOW the idiom's meaning in context?

Per model and MNLI pair (782 pairs, IdioLink idioms excluded): a multiple-choice question on the pair's own premise,
"In the text above, what does the expression '<idiom as written>' mean?", with four options: the idiom's MIDAS
definition and the definitions of three other bank idioms (seeded per pair; distractors drawn among definitions of
similar length, correct position seeded). Scored by the log-probability of each answer letter after the model's chat
template (as the evaluation scores options); no generation. Output per pair: knows (correct letter ranked first) and
p_correct (softmax over the four letters).

Questions (summary): are idiom-caused errors (literal right, idiomatic wrong) concentrated in idioms the model does
not know? does not knowing explain the opacity effect? how often does a model know the meaning and still err
(cf. Sun et al. 2026, know-but-error in translation)? Caveat: a transparent idiom's definition often shares words
with the idiom; `def_overlap` is stored so the analysis can control for it.

Resumable (author rule 2026-12-18): progress appended every 50 pairs to `<model>_meaning_test.partial.csv` (with the
processed ids in `.done.txt`); a rerun continues; a finished model (`_meaning_test.csv`) is skipped.

  python -m scripts.meaning_test freeze --distractors local/audit/meaning_test_v2   # on the Mac (needs the inventory)
  python -m scripts.meaning_test run --config configs/eval/qwen3p5_4b.yaml --out-dir results_meaning_test
  python -m scripts.meaning_test summary --out-dir results_meaning_test --results-dir results_full
"""

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

import click
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml

import eval as eval_package  # pyright: ignore[reportUnusedImport]  # noqa: F401  (registers evaluators)
import models as models_package  # pyright: ignore[reportUnusedImport]  # noqa: F401
from augmentation.heldout_idioms import is_heldout
from augmentation.idiom_generation import load_inventory
from data.norms.inventory import DEFAULT_FINAL_PATH, DEFAULT_MAGPIE_EXT_PATH
from eval.config import EvalConfig
from models.base import FormattedInput
from models.decoder_runner import DecoderRunner
from models.registry import get_model_class, get_model_spec

LETTERS = ("A", "B", "C", "D")
FLUSH_EVERY = 50
FROZEN_NAME = "questions_v2.jsonl"  # frozen version-2 questions (see `freeze`)
MAX_DISTRACTOR_OVERLAP = 0.5  # distractor definitions must not paraphrase the correct one
_STOP = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "and",
    "or",
    "by",
    "be",
    "is",
    "are",
    "was",
    "were",
    "it",
    "its",
    "one's",
    "someone's",
    "something",
}
_W = re.compile(r"[a-z']+")


def _words(s: str) -> set[str]:
    return set(_W.findall(s.lower())) - _STOP


def _overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(1, len(wa | wb))


def build_items(
    dataset: str = "mnli_full", distractors: Path | None = None
) -> list[dict[str, Any]]:
    """One question per pair: premise, idiom as written, four definitions, index of the correct one. With
    `distractors` (version 2, plan O60 stopping rule): the wrong options are one literal reading and two meanings that
    fit the sentence (written and checked by blind reviewers, `distractors_*.jsonl`), and each item also carries the
    twin's premise and literal phrase for the control question."""
    inv, _ = load_inventory(
        DEFAULT_FINAL_PATH,
        impli_csv=DEFAULT_FINAL_PATH.parent / "impli_gloss_seed.csv",
        domains_csv=[
            DEFAULT_FINAL_PATH.parent / "idiom_domains.csv",
            DEFAULT_FINAL_PATH.parent / "idiom_domains_magpie.csv",
        ],
        extra_csvs=[DEFAULT_MAGPIE_EXT_PATH],
    )
    pool = sorted({d for i in inv for d in i.definitions[:1] if d})
    lengths = np.array([len(d) for d in pool])
    written: dict[str, dict[str, str]] = {}
    if distractors is not None:
        for f in sorted(distractors.glob("distractors_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    written[str(d["id"])] = d
    twins: dict[str, str] = {}
    with (Path("datasets_out") / dataset / "span_literal.csv").open(encoding="utf-8") as f:
        twins = {r["id"]: r["x"] for r in csv.DictReader(f)}
    items: list[dict[str, Any]] = []
    with (Path("datasets_out") / dataset / "idiomatic.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = json.loads(r["meta"])["idiom"]
            if is_heldout(str(m["midas_ids"])):
                continue
            correct = str(m.get("definition") or "")
            if not correct:
                continue
            rng = np.random.default_rng(
                int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
            )  # stable per pair
            near = np.argsort(np.abs(lengths - len(correct)))
            cands = [
                pool[k]
                for k in near[:200]
                if pool[k] != correct and _overlap(pool[k], correct) < MAX_DISTRACTOR_OVERLAP
            ]
            picks = [cands[k] for k in rng.choice(len(cands), 3, replace=False)]
            pos = int(rng.integers(4))
            opts = [*picks[:pos], correct, *picks[pos:]]
            lit_pos = -1
            if distractors is not None:
                w = written.get(r["id"])
                if w is None:
                    continue
                four = [correct, w["literal_option"], w["context_option_1"], w["context_option_2"]]
                order = rng.permutation(4)
                opts = [four[k] for k in order]
                pos, lit_pos = int(np.where(order == 0)[0][0]), int(np.where(order == 1)[0][0])
            items.append(
                {
                    "id": r["id"],
                    "premise": r["x"],
                    "idiom": m["idiom"],
                    "idiom_text": m["idiom_text"],
                    "options": opts,
                    "correct": pos,
                    "def_overlap": _overlap(m["idiom_text"], correct),
                    "literal_pos": lit_pos,
                    "twin_premise": twins.get(r["id"], ""),
                    "literal_text": m.get("literal_text", ""),
                }
            )
    return items


def _question(it: dict[str, Any], twin: bool = False) -> FormattedInput:
    """The question on the idiomatic premise, or (control) the same options for the twin's literal phrase."""
    premise, expr = (
        (it["twin_premise"], it["literal_text"]) if twin else (it["premise"], it["idiom_text"])
    )
    lines = [
        f"Text: {premise}",
        "",
        f'In the text above, what does the expression "{expr}" mean?',
        *[f"{L}) {o}" for L, o in zip(LETTERS, it["options"], strict=True)],
        "",
        "Answer with the letter only.",
    ]
    return FormattedInput(
        id=it["id"], prompt="", meta={"messages": [{"role": "user", "content": "\n".join(lines)}]}
    )


def _v2_items(distractors: Path) -> list[dict[str, Any]]:
    """Version-2 items restricted to the ids that passed the blind review (`valid_ids.csv`)."""
    items = build_items(distractors=distractors)
    if (distractors / "valid_ids.csv").exists():
        valid = set(pd.read_csv(distractors / "valid_ids.csv")["id"].astype(str))
        items = [it for it in items if it["id"] in valid]
    return items


def _load_items(distractors: Path | None) -> list[dict[str, Any]]:
    """The frozen version-2 questions if present (Colab: no idiom inventory needed), else built from the data."""
    if distractors is None:
        return build_items()
    frozen = distractors / FROZEN_NAME
    if not frozen.exists():
        return _v2_items(distractors)
    items = [json.loads(x) for x in frozen.read_text(encoding="utf-8").splitlines() if x.strip()]
    click.echo(f"  {len(items)} frozen questions from {frozen}")
    return items


@click.group()
def main() -> None:
    """Contextual meaning test (Proposal C)."""


@main.command()
@click.option("--config", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("results_meaning_test"))
@click.option(
    "--limit", type=int, default=None, help="First N pairs only (a quick check; progress is kept)."
)
@click.option(
    "--distractors",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Version 2: folder with the reviewed distractors_*.jsonl (adds the twin control question); only the ids in its"
    " valid_ids.csv (questions that passed the blind review) are asked.",
)
def run(config: Path, out_dir: Path, limit: int | None, distractors: Path | None) -> None:
    """Score the four answer letters for every pair (resumes an interrupted run)."""
    cfg = EvalConfig.model_validate(yaml.safe_load(config.read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_meaning_test_v2" if distractors is not None else "_meaning_test"
    base = str(out_dir / f"{cfg.model.replace('/', '_')}{suffix}")
    path, partial, done_file = (
        Path(f"{base}.csv"),
        Path(f"{base}.partial.csv"),
        Path(f"{base}.done.txt"),
    )
    if path.exists():
        click.echo(f"{cfg.model}: done, skipped")
        return
    items = _load_items(distractors)
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    if done:
        click.echo(f"  resuming: {len(done)} pairs already done")
    runner = cast(type[DecoderRunner], get_model_class(cfg.model))(
        get_model_spec(cfg.model), precision=cfg.precision
    )
    buf: list[dict[str, Any]] = []
    buf_ids: list[str] = []
    n_done = len(done)

    def flush() -> None:
        if buf:
            pd.DataFrame(buf).to_csv(partial, mode="a", header=not partial.exists(), index=False)
        with done_file.open("a", encoding="utf-8") as f:
            f.writelines(i + "\n" for i in buf_ids)

    for it in items:
        if it["id"] in done:
            continue
        if limit and n_done >= limit:
            break
        sc = runner.score_options([_question(it)], [list(LETTERS)])[0]
        p = np.exp(np.array(sc) - max(sc))
        p /= p.sum()
        extra: dict[str, Any] = {}
        if distractors is not None:
            tc = runner.score_options([_question(it, twin=True)], [list(LETTERS)])[0]
            pt = np.exp(np.array(tc) - max(tc))
            pt /= pt.sum()
            extra = {
                "chose_literal": int(int(np.argmax(p)) == it["literal_pos"]),
                "knows_twin": int(int(np.argmax(pt)) == it["correct"]),
                "p_correct_twin": float(pt[it["correct"]]),
            }
        buf.append(
            {
                **extra,
                "model": cfg.model,
                "id": it["id"],
                "idiom": it["idiom"],
                "correct_pos": it["correct"],
                "chosen": int(np.argmax(p)),
                "knows": int(int(np.argmax(p)) == it["correct"]),
                "p_correct": float(p[it["correct"]]),
                "def_overlap": it["def_overlap"],
            }
        )
        buf_ids.append(it["id"])
        n_done += 1
        if len(buf_ids) >= FLUSH_EVERY:
            flush()
            buf, buf_ids = [], []
            click.echo(f"  {n_done} of {len(items)} pairs done (saved)")
    flush()
    if limit:
        click.echo(
            f"{cfg.model}: stopped after {n_done} pairs (--limit); progress kept in {partial}"
        )
        return
    partial.replace(path)
    click.echo(f"{cfg.model}: wrote {path}")


@main.command()
@click.option("--distractors", required=True, type=click.Path(exists=True, path_type=Path))
def freeze(distractors: Path) -> None:
    """Write the final version-2 questions (options in their exact order) to `<distractors>/questions_v2.jsonl`.
    Run where the idiom inventory exists (the Mac); `run` then reads this file and needs no inventory (Colab)."""
    items = _v2_items(distractors)
    out = distractors / FROZEN_NAME
    out.write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8"
    )
    click.echo(f"wrote {len(items)} questions to {out}")


@main.command()
@click.option(
    "--out-dir", type=click.Path(exists=True, path_type=Path), default=Path("results_meaning_test")
)
@click.option("--results-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--version", type=click.Choice(["1", "2"]), default="2", show_default=True)
def summary(out_dir: Path, results_dir: Path, version: str) -> None:
    """Per model first (POOLED marked): knowledge rate; idiom- vs literal-caused errors among known vs unknown idioms;
    knowledge vs opacity; know-but-err rate."""
    meta = {}
    with Path("datasets_out/mnli_full/idiomatic.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = json.loads(r["meta"])["idiom"]
            meta[r["id"]] = m.get("opacity")
    rows: list[dict[str, Any]] = []
    for f in sorted(
        out_dir.glob("*_meaning_test_v2.csv" if version == "2" else "*_meaning_test.csv")
    ):
        mt = {
            str(r["id"]): r for r in cast(list[dict[str, Any]], pd.read_csv(f).to_dict("records"))
        }
        model = str(next(iter(mt.values()))["model"])
        res = results_dir / "mnli_full" / f"{model.replace('/', '_')}.json"
        if not res.exists():
            click.echo(f"  {model}: no MNLI results at {res}, skipped")
            continue
        for t in json.loads(res.read_text(encoding="utf-8"))["per_task"]:
            k = mt.get(str(t["id"]))
            if k is None:
                continue
            lit, idi = int(bool(t["span_literal"]["correct"])), int(bool(t["idiomatic"]["correct"]))
            rows.append(
                {
                    "model": model,
                    "id": str(t["id"]),
                    "knows": int(k["knows"]),
                    "p_correct": float(k["p_correct"]),
                    "def_overlap": float(k["def_overlap"]),
                    "opacity": meta.get(str(t["id"])),
                    "idi_err": int(lit == 1 and idi == 0),
                    "lit_err": int(lit == 0 and idi == 1),
                }
            )
    d = pd.DataFrame(rows)
    click.echo(
        "Per model: knows the meaning (%), and idiom-caused / literal-caused errors among KNOWN vs UNKNOWN idioms"
    )
    for m in sorted({str(x) for x in d["model"]}):
        rec = [r for r in rows if r["model"] == m]
        kn = [r for r in rec if r["knows"] == 1]
        un = [r for r in rec if r["knows"] == 0]
        ki, kl = sum(r["idi_err"] for r in kn), sum(r["lit_err"] for r in kn)
        ui, ul = sum(r["idi_err"] for r in un), sum(r["lit_err"] for r in un)
        click.echo(
            f"  {m:26} knows {100 * len(kn) / max(1, len(rec)):5.1f}% | known: {ki} vs {kl} | unknown: {ui} vs {ul}"
            f" | know-but-err {100 * ki / max(1, ki + ui):.0f}% of idiom-caused errors"
        )
    s = pd.concat([d.assign(err=d["idi_err"], version=1), d.assign(err=d["lit_err"], version=0)])
    s["unknown"] = 1 - s["knows"]
    g = pd.factorize(s["id"])[0]
    r = smf.logit("err ~ version * unknown + C(model)", s).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": g}
    )
    click.echo(
        f"POOLED: not knowing raises idiom-caused more than literal-caused errors: {r.params['version:unknown']:+.3f}, p = {r.pvalues['version:unknown']:.4f}"
    )
    r = smf.logit("err ~ version * unknown + version * def_overlap + C(model)", s).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": g}
    )
    click.echo(
        f"  with definition-overlap control: {r.params['version:unknown']:+.3f}, p = {r.pvalues['version:unknown']:.4f}"
    )
    o = d.dropna(subset=["opacity"])
    if len(o):
        r = smf.logit("knows ~ opacity + def_overlap + C(model)", o).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(o["id"])[0]}
        )
        click.echo(
            f"Opacity -> knows (normed idioms, controlling overlap): {r.params['opacity']:+.3f}, p = {r.pvalues['opacity']:.4f}"
        )
        so = s.dropna(subset=["opacity"])
        go = pd.factorize(so["id"])[0]
        for lab, f in (
            ("opacity alone", "err ~ version * opacity + C(model)"),
            ("opacity + knowledge", "err ~ version * opacity + version * unknown + C(model)"),
        ):
            r = smf.logit(f, so).fit(disp=0, cov_type="cluster", cov_kwds={"groups": go})
            click.echo(
                f"  idiom-cost x opacity, {lab:20}: {r.params['version:opacity']:+.3f}, p = {r.pvalues['version:opacity']:.4f}"
            )


if __name__ == "__main__":
    main()
