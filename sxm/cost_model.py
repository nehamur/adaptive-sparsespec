"""Fit the SparseSpec paper's speedup model to grid_benchmark.py runs and use it as a controller.

A scheduler step costs  c + g * (tokens through the MLPs) + a * (cache tokens read).
Normal decoding reads the whole cache for one token per request. With draft length k the
unified scheduler averages (2k+1)/(k+1) tokens per request and reads (ks+1)/(k+1) of the
cache per step, and a cycle of k+1 steps yields k*alpha+1 tokens (paper, section 3.2).
The sparse share s is max(ratio, floor / request length), as in upstream's pillar cache.
That model alone ranks draft lengths wrongly here (it always prefers short drafts), so a
fourth term adds a fixed cost per draft-and-verify cycle. The constants are fitted by least
squares on relative error; the controller picks the draft length with the highest
predicted throughput.
"""

import argparse
import json
from collections import defaultdict
from math import exp, log
from pathlib import Path

import numpy as np

RATIO, FLOOR = 0.05, 192


def load(runs):
    rows = []
    for index, run in enumerate(runs):
        for line in (Path(run) / "measurements.jsonl").open():
            row = json.loads(line)
            if row["order"] == "batch" and not row.get("mixed"):
                rows.append({**row, "run": index, "cell": (row["batch"], row["context"], row["reasoning"]),
                             "output": row["tokens"] / row["batch"]})
    return rows


def acceptance(rows):
    """Mean share of drafted tokens accepted, per (reasoning, draft length)."""
    drafted, accepted = defaultdict(int), defaultdict(int)
    for r in rows:
        drafted[r["reasoning"], r["k"]] += r["draft_tokens"]
        accepted[r["reasoning"], r["k"]] += r["accepted_draft_tokens"]
    return {key: accepted[key] / drafted[key] for key in drafted if drafted[key]}


def features(batch, context, output, k, alpha, floor=FLOOR, ratio=RATIO):
    """Steps, MLP tokens, cache tokens read and cycles for one group: the cost terms."""
    length = context + output / 2  # mean request length over the run
    cache = batch * length
    if k == 0:
        steps, tokens, read, cycles = output, batch, cache, 0.0
    else:
        sparse = min(1.0, max(ratio, floor / length))
        cycles = output / (k * alpha + 1)
        steps = cycles * (k + 1)
        tokens = (2 * k + 1) / (k + 1) * batch
        read = (k * sparse + 1) / (k + 1) * cache
    # The prompt goes through the MLPs once.
    return np.array([steps, steps * tokens + batch * context, steps * read, cycles])


def fit(rows, alphas, floor=FLOOR, intercept=True, cycle=True):
    x = np.array([features(r["batch"], r["context"], r["output"], r["k"],
                           alphas.get((r["reasoning"], r["k"]), 0), floor) / r["seconds"] for r in rows])
    if not intercept:
        x[:, 0] = 0
    if not cycle:
        x[:, 3] = 0
    return np.linalg.lstsq(x, np.ones(len(rows)), rcond=None)[0]


def predicted_seconds(constants, cell, output, k, alphas, floor=FLOOR, ratio=RATIO):
    batch, context, reasoning = cell
    alpha = alphas.get((reasoning, k), alphas.get((reasoning, 8), 0.8) if k else 0)
    return float(features(batch, context, output, k, alpha, floor, ratio) @ constants)


def throughput(rows):
    return sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)


def evaluate(rows, floor=FLOOR, intercept=True, cycle=True):
    lengths = sorted({r["k"] for r in rows})
    cells = sorted({(r["run"], r["cell"]) for r in rows}, key=lambda c: (c[0], c[1][2], c[1][0] * c[1][1]))
    by = defaultdict(list)
    for r in rows:
        by[r["run"], r["cell"], "test" if r["split"] == "test" else "calibration", r["k"]].append(r)

    table, errors, choice = [], [], {}
    for run, cell in cells:
        # Fit without this workload in either run, so its prediction is out of sample.
        train = [r for r in rows if r["cell"] != cell]
        alphas = acceptance(train)
        constants = fit(train, alphas, floor, intercept, cycle)
        output = np.mean([r["output"] for r in by[run, cell, "calibration", 0]])
        seconds = {k: predicted_seconds(constants, cell, output, k, alphas, floor) for k in lengths}
        choice[run, cell] = min(lengths, key=seconds.get)
        dense = throughput(by[run, cell, "test", 0])
        entry = {"run": run, "batch": cell[0], "context": cell[1], "reasoning": cell[2],
                 "chosen_k": choice[run, cell], "k": {}}
        for k in lengths[1:]:
            measured = throughput(by[run, cell, "test", k]) / dense
            entry["k"][str(k)] = {"predicted_speedup": seconds[0] / seconds[k], "measured_speedup": measured}
            errors.append(abs(log(seconds[0] / seconds[k] / measured)))
        table.append(entry)

    def score(run, pick):
        mine = [c for r, c in cells if r == run]
        chosen = [r for c in mine for r in by[run, c, "test", pick(c)]]
        ratios = [throughput(by[run, c, "test", pick(c)]) / throughput(by[run, c, "test", 0]) for c in mine]
        return {"tokens_per_second": throughput(chosen),
                "geomean_speedup": exp(sum(map(log, ratios)) / len(ratios))}

    policies = {}
    for run in sorted({r for r, _ in cells}):
        policies[run] = {
            **{f"fixed-{k}": score(run, lambda c, k=k: k) for k in lengths},
            "cost-model-held-out-cell": score(run, lambda c: choice[run, c]),
            "oracle-per-cell": score(run, lambda c: max(lengths, key=lambda k: throughput(by[run, c, "test", k]))),
        }
    return {"cells": table, "policies": policies,
            "median_speedup_error": exp(float(np.median(errors))) - 1,
            "mean_speedup_error": exp(float(np.mean(errors))) - 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="grid_benchmark.py output directories")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = load(args.runs)
    alphas = acceptance(rows)
    constants = fit(rows, alphas)
    result = {
        "runs": [str(run) for run in args.runs],
        "constants": {"seconds_per_step": constants[0], "seconds_per_mlp_token": constants[1],
                      "seconds_per_cache_token_read": constants[2], "seconds_per_cycle": constants[3]},
        "acceptance": {f"{'reasoning' if reasoning else 'chat'}/k={k}": value
                       for (reasoning, k), value in sorted(alphas.items())},
        "model": evaluate(rows),
        # Which parts matter: the paper's terms alone, no budget floor, no per-step constant.
        "variants": {name: {key: value for key, value in evaluate(rows, **options).items() if key != "cells"}
                     for name, options in (("paper-terms-only", {"cycle": False}),
                                           ("no-budget-floor", {"floor": 0}),
                                           ("no-step-constant", {"intercept": False}))},
    }
    # What the fitted model expects from settings that were not measured.
    lengths = (0, 2, 4, 6, 8, 12, 16, 24)
    result["untested_predictions"] = []
    for cell in sorted({r["cell"] for r in rows}, key=lambda c: (c[2], c[0] * c[1])):
        output = np.mean([r["output"] for r in rows if r["cell"] == cell and r["k"] == 0])
        dense = predicted_seconds(constants, cell, output, 0, alphas)
        result["untested_predictions"].append({
            "batch": cell[0], "context": cell[1], "reasoning": cell[2],
            "speedup_by_k": {str(k): dense / predicted_seconds(constants, cell, output, k, alphas)
                             for k in lengths[1:]},
            "k8_speedup_with_budget_floor_64": dense / predicted_seconds(constants, cell, output, 8, alphas, floor=64),
        })
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
