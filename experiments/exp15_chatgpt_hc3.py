"""exp15 - T8: the frozen detector on real ChatGPT answers (HC3).

Uses ONLY ``chatgpt_answers`` of Hello-SimpleAI/HC3 (English domains: reddit_eli5, open_qa,
wiki_csai, medicine, finance). None of these are in our corpus (only HC3's human answers are).
Answers of 40-300 words, up to 600, stratified by domain (proportional allocation), seed 20260924.

Each answer goes through the SAME path as the web app (``webapp.detector.services.analyse_text``:
route -> clean_text -> whitespace collapse -> Head A + Head B -> frozen fuser -> per-bucket
temperature -> per-bucket tau). Nothing is refit. The MACHINE / ABSTAIN / HUMAN call at each alpha
is the shipped three-way rule on the calibrated probability the web path returns.

The human false-positive rate is NOT re-measured here: it is the en test split row of T5 / T7.

Writes docs/results/T8_chatgpt_hc3.{csv,md}.
Reproduce: python -m experiments.exp15_chatgpt_hc3 --config configs/models_norm.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

OUT = Path("docs/results")
SEED = 20260924
MIN_WORDS, MAX_WORDS, N_MAX = 40, 300, 600
DOMAINS = ("reddit_eli5", "open_qa", "wiki_csai", "medicine", "finance")
LENGTH_BINS = (("40-99", 40, 99), ("100-199", 100, 199), ("200-300", 200, 300))
ALPHA_KEYS = {0.05: "tau_alpha_0.05", 0.01: "tau_machine"}


def load_hc3_answers() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    rows = []
    for domain in DOMAINS:
        path = hf_hub_download("Hello-SimpleAI/HC3", f"{domain}.jsonl", repo_type="dataset")
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                rec = json.loads(line)
                for j, ans in enumerate(rec.get("chatgpt_answers", [])):
                    n = len(ans.split())
                    if MIN_WORDS <= n <= MAX_WORDS:
                        rows.append({"id": f"{domain}:{i}:{j}", "domain": domain, "text": ans, "words": n})
    return rows


def stratified_sample(rows: list[dict[str, Any]], n_max: int, seed: int) -> list[dict[str, Any]]:
    """Proportional allocation per domain (largest-remainder), seeded shuffle within each."""
    if len(rows) <= n_max:
        return sorted(rows, key=lambda r: r["id"])
    rng = random.Random(seed)
    by_dom: dict[str, list] = {}
    for r in rows:
        by_dom.setdefault(r["domain"], []).append(r)
    total = len(rows)
    quota = {d: n_max * len(v) / total for d, v in by_dom.items()}
    take = {d: int(q) for d, q in quota.items()}
    for d in sorted(quota, key=lambda d: quota[d] - take[d], reverse=True)[: n_max - sum(take.values())]:
        take[d] += 1
    out = []
    for d in sorted(by_dom):
        pool = sorted(by_dom[d], key=lambda r: r["id"])
        rng.shuffle(pool)
        out.extend(pool[: take[d]])
    return sorted(out, key=lambda r: r["id"])


def decide(p: float, cal: dict[str, Any], alpha: float) -> str:
    if p > cal[ALPHA_KEYS[alpha]]:
        return "MACHINE"
    return "HUMAN" if p < cal["human_median"] else "ABSTAIN"


def score_rows(sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from webapp.detector import services

    cal = services._get_calibration()["buckets"]
    out = []
    for k, r in enumerate(sample, 1):
        res = services.analyse_text(r["text"], "auto")
        p, bucket = res["explanation"]["calibrated_probability"], res["language"]
        out.append({**r, "bucket": bucket, "p": p,
                    "v05": decide(p, cal[bucket], 0.05), "v01": decide(p, cal[bucket], 0.01),
                    "chars_cleaned": res["explanation"]["chars_cleaned"]})
        if k % 50 == 0:
            print(f"  scored {k}/{len(sample)}", flush=True)
    return out


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from src.eval.metrics import wilson

    def cell(sub, key, label):
        k, n = sum(r[key] == label for r in sub), len(sub)
        lo, hi = wilson(k, n)
        return k, (k / n if n else float("nan")), lo, hi

    slices = [("overall", "all", rows)]
    slices += [("length_bin", name, [r for r in rows if lo <= r["words"] <= hi]) for name, lo, hi in LENGTH_BINS]
    slices += [("domain", d, [r for r in rows if r["domain"] == d]) for d in DOMAINS]
    out = []
    for kind, name, sub in slices:
        row = {"slice_type": kind, "slice": name, "n": len(sub)}
        if sub:
            for tag, key, label in (("machine_a05", "v05", "MACHINE"), ("machine_a01", "v01", "MACHINE"),
                                    ("abstain_a05", "v05", "ABSTAIN"), ("abstain_a01", "v01", "ABSTAIN"),
                                    ("human_a05", "v05", "HUMAN"), ("human_a01", "v01", "HUMAN")):
                k, rate, lo, hi = cell(sub, key, label)
                row.update({f"{tag}_count": k, f"{tag}_rate": rate, f"{tag}_lo": lo, f"{tag}_hi": hi})
        out.append(row)
    return out


def t5_en_reference() -> dict[str, str]:
    """Human FPR on the en test split, reused from T5 (not recomputed)."""
    ref = {}
    with open(OUT / "T5_fairness.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["bucket"] == "en" and r["group"] == "all":
                ref[r["alpha"]] = f"{float(r['fpr_per_bucket_tau']):.1%} (n={int(float(r['n_human']))})"
    return ref


def write_outputs(summary, rows, n_pool) -> None:
    from src.eval.metrics import wilson

    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(next(r for r in summary if r["n"]).keys())   # a non-empty slice has every column
    with open(OUT / "T8_chatgpt_hc3.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(summary)

    def pct(r, tag):
        if r["n"] == 0:
            return "n/a"
        return (f"{r[tag + '_rate']:.1%} [{max(r[tag + '_lo'] * 100, 0):.0f}, {r[tag + '_hi'] * 100:.0f}] "
                f"({r[tag + '_count']})")

    routing = {}
    for r in rows:
        routing[r["bucket"]] = routing.get(r["bucket"], 0) + 1
    k_en = routing.get("en", 0)
    lo, hi = wilson(k_en, len(rows))
    ref = t5_en_reference()
    lines = [
        "# T8: frozen detector on real ChatGPT text (HC3 `chatgpt_answers`)", "",
        "> **Caveat:** HC3 is ChatGPT (GPT-3.5, early 2023), not today's models. This is a check on one "
        "real, widely used chatbot, not a claim about current frontier models.", "",
        f"English HC3 domains ({', '.join(DOMAINS)}); only `chatgpt_answers`, 40-300 words "
        f"({n_pool} qualifying answers); sampled {len(rows)} (max {N_MAX}), stratified by domain, seed {SEED}. "
        "None of these are in our corpus. Each answer is scored through the same path as the web app "
        "(clean_text, whitespace collapse, frozen fuser, temperature, per-bucket tau). Nothing is refit. "
        "Cells are `rate [95% Wilson lo, hi] (count)`; HUMAN here is a **false clear** (ChatGPT text called human). "
        "Reproduce: `python -m experiments.exp15_chatgpt_hc3 --config configs/models_norm.yaml`. "
        "Source: `T8_chatgpt_hc3.csv`.", "",
        "| slice | n | MACHINE a=0.05 | MACHINE a=0.01 | ABSTAIN a=0.05 | ABSTAIN a=0.01 | HUMAN a=0.05 | HUMAN a=0.01 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary:
        name = r["slice"] if r["slice_type"] == "overall" else f"{r['slice_type']}: {r['slice']}"
        lines.append(f"| {name} | {r['n']} | " + " | ".join(
            pct(r, t) for t in ("machine_a05", "machine_a01", "abstain_a05", "abstain_a01",
                                "human_a05", "human_a01")) + " |")
    lines += ["", f"**Bucket routing:** " + ", ".join(f"{b} {n} ({n / len(rows):.1%})" for b, n in sorted(routing.items()))
              + f". en share 95% CI [{lo * 100:.1f}, {hi * 100:.1f}].", "",
              "**Human false-positive rate (reused from T5, en test split, not re-measured):** "
              + "; ".join(f"alpha {a}: {v}" for a, v in sorted(ref.items(), reverse=True)) + ".", ""]
    (OUT / "T8_chatgpt_hc3.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="configs/models_norm.yaml (the frozen pipeline's config)")
    ap.add_argument("--limit", type=int, default=N_MAX)
    args = ap.parse_args()
    from src.utils.config import load_config

    load_config(args.config)  # fail early on a bad path; the webapp services read the same file
    pool = load_hc3_answers()
    print(f"qualifying chatgpt answers (40-300 words): {len(pool)}")
    sample = stratified_sample(pool, args.limit, SEED)
    print(f"sampled {len(sample)}: " + ", ".join(f"{d} {sum(r['domain'] == d for r in sample)}" for d in DOMAINS))
    rows = score_rows(sample)
    write_outputs(summarise(rows), rows, len(pool))
    print("wrote docs/results/T8_chatgpt_hc3.{csv,md}")


if __name__ == "__main__":
    main()
