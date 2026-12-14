"""Measure per-request draft-length control in one speculative engine, on the GPU.

One engine sized for the longest draft runs every request at its own draft length, or
with speculation off (worker.py --adaptive). Its fixed-length and per-request policies
are compared with the unchanged dense and k=8 engines on held-out batches. --check runs
short correctness cases first: fixed lengths, speculation off throughout, and an
off-then-on switch, each compared with dense outputs.
"""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from math import exp, log
from pathlib import Path

from adaptive_benchmark import Worker
from workload import CELLS, build, first_difference
from workload import Group

STRIDE = 12
MAIN = (0, 2, 3, 4, 5, 6, 7, 8)  # indices into workload.CELLS
CHECK = ((8, 512, True), (32, 2048, True))
# --round adds batches whose requests stop at different lengths, where the batch shrinks.
SPREAD = ((32, 2048, True), (64, 2048, True))


def policies(fit, reasoning, check, shared=False):
    kind = "reasoning" if reasoning else "chat"
    priors = {k: fit["priors"][f"{kind}/k={k}"] for k in (4, 8, 12)}
    if shared:
        # One draft length for the batch, as proposed and with a 10% switching margin.
        common = {"policy": "round", "constants": fit["constants"], "priors": priors}
        return {"fixed-8": {"policy": "fixed", "k": 8}, "round": common, "round-margin": {**common, "margin": 0.1}}
    arms = {f"fixed-{k}": {"policy": "fixed", "k": k} for k in (4, 8, 12)}
    if check:
        arms["off"] = {"policy": "fixed", "k": 0}
        arms["switch"] = {"policy": "switch", "k": 8, "lo": 100, "hi": 300}
    arms["request"] = {"policy": "request", "constants": fit["constants"], "priors": priors}
    if not check:
        # The same controller without the option to turn speculation off.
        arms["request-on"] = {**arms["request"], "off": False}
    return arms


def summarize(rows, outputs):
    by = defaultdict(list)
    for row in rows:
        by[row["arm"]].append(row)
    dense = {row["group"]: row for row in by["dense"]}
    summary = {"measured_on_gpu": True, "arms": {}, "cells": []}
    for arm, mine in by.items():
        ratios = [row["tokens"] / row["seconds"] / (dense[row["group"]]["tokens"] / dense[row["group"]]["seconds"])
                  for row in mine if row["group"] in dense]
        entry = {"tokens_per_second": sum(r["tokens"] for r in mine) / sum(r["seconds"] for r in mine),
                 "geomean_speedup_vs_dense": exp(sum(map(log, ratios)) / len(ratios)) if ratios else None}
        drafted = sum(r["draft_tokens"] for r in mine)
        if drafted:
            entry["accepted_share_of_drafted"] = sum(r["accepted_draft_tokens"] for r in mine) / drafted
        if arm != "dense":
            # Agreement with dense outputs: requests identical, and divergences per matching token.
            same = diverged = matched = 0
            for row in mine:
                for a, b in zip(outputs["dense", row["group"]], outputs[arm, row["group"]], strict=True):
                    first = first_difference(a, b)
                    same += first is None
                    diverged += first is not None
                    matched += len(a) if first is None else first
            entry["identical_requests"] = same / (same + diverged)
            entry["divergence_per_token"] = diverged / matched if matched else None
        choices = defaultdict(int)
        for row in mine:
            for k, count in (row.get("choices") or {}).items():
                choices[k] += count
        if choices:
            entry["choices"] = dict(sorted(choices.items(), key=lambda item: int(item[0])))
            entry["off_tokens_share"] = sum(r["off_tokens"] for r in mine) / sum(r["tokens"] for r in mine)
            entry["resumed"] = sum(r["resumed"] for r in mine)
        summary["arms"][arm] = entry
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[row["batch"], row["context"], row["reasoning"], row.get("mixed", False)][row["arm"]].append(row)
    for (batch, context, reasoning, mixed), arms in cells.items():
        summary["cells"].append({
            "batch": batch, "context": context, "reasoning": reasoning, "mixed": mixed,
            "choices": {arm: {k: sum((r.get("choices") or {}).get(k, 0) for r in mine) for k in "0 4 8 12".split()}
                        for arm, mine in arms.items() if arm.startswith("r")},
            "off_tokens_share": {arm: sum(r["off_tokens"] or 0 for r in mine) / sum(r["tokens"] for r in mine)
                                 for arm, mine in arms.items() if arm.startswith("r")},
            **{arm: sum(r["tokens"] for r in mine) / sum(r["seconds"] for r in mine) for arm, mine in arms.items()}})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--fit", type=Path, required=True, help="JSON with cost constants and per-token acceptance priors")
    parser.add_argument("--fraction", type=float, default=0.88)
    parser.add_argument("--batch", type=int, default=128, help="engine batch cap")
    parser.add_argument("--cap", type=int, default=2048, help="reasoning output cap")
    parser.add_argument("--groups", type=int, default=2, help="held-out batches per workload")
    parser.add_argument("--check", action="store_true", help="short correctness cases only")
    parser.add_argument("--round", action="store_true", help="per-round shared-length policies instead of per-request")
    parser.add_argument("--spread", action="store_true", help="add the mixed-output-length workloads without --round")
    parser.add_argument("--arms", nargs="+", help="run only these policies, in the adaptive engine alone")
    parser.add_argument("--router", type=Path,
                        help="with --round: cost_model.py output; adds the once-per-batch router, which picks one "
                             "draft length per batch up front, with two choices (0, 8) and four (0, 4, 8, 12)")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text())
    upstream = args.upstream.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.tokens = True
    tokenizer = None
    if not args.fixture:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)

    inputs = []
    if args.check:
        for i, (batch, context, reasoning) in enumerate(CHECK):
            group = Group(f"test-{i}", batch, context, reasoning, 512)
            inputs.append((group, False, build(tokenizer, group, "test", False)))
    else:
        for i in MAIN:
            batch, context, reasoning = CELLS[i]
            for j in range(args.groups):
                # The names grid_benchmark.py gives its held-out batches, so the prompts are the same.
                group = Group(f"test-{4 * i + 2 + j}", batch, context, reasoning, args.cap)
                inputs.append((group, False, build(tokenizer, group, "test", False)))
        for i, (batch, context, reasoning) in enumerate(SPREAD if args.round or args.spread else ()):
            for j in range(args.groups):
                group = Group(f"test-{200 + 2 * i + j}", batch, context, reasoning, args.cap)
                inputs.append((group, True, build(tokenizer, group, "test", True)))
    # Record exact input order and caps outside the timed portion of each benchmark.
    manifest = {}
    for group, mixed, payload in inputs:
        digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        manifest[group.name] = dict(batch=group.batch, context=group.context, mixed=mixed,
                                    reasoning=group.reasoning, sha256=digest)
    if not args.fixture and args.groups == 2 and args.cap == 2048 and not args.check and (args.round or args.spread):
        journal = Path(__file__).resolve().parents[1] / "data/throughput.jsonl"
        expected = {r["group"]: {k: r[k] for k in ("batch", "context", "mixed", "reasoning")}
                    for r in map(json.loads, journal.read_text().splitlines()) if r["arm"] == "dense"}
        if expected != {name: {k: v for k, v in info.items() if k != "sha256"}
                        for name, info in manifest.items()}:
            raise ValueError("Throughput workload definitions differ from the recorded study.")
    (args.output / "inputs.json").write_text(json.dumps(manifest, indent=2))
    warmup = next(payload for group, _, payload in inputs if group.reasoning)

    def routed(payload, reasoning, lengths):
        """live_benchmark.py's controller: predicted seconds per draft length from what is known up front."""
        started = time.perf_counter()
        cell = (len(payload), float(np.mean([len(ids) for ids, _ in payload])), reasoning)
        output = float(np.mean([cap for _, cap in payload]))
        seconds = {k: cost_model.predicted_seconds(router_constants, cell, output, k, router_alphas) for k in lengths}
        return min(seconds, key=seconds.get), time.perf_counter() - started

    if args.router:
        import time
        import numpy as np
        import cost_model
        fitted = json.loads(args.router.read_text())
        router_constants = np.array(list(fitted["constants"].values()))
        router_alphas = {(kind == "reasoning", int(k.removeprefix("k="))): value
                         for kind, k, value in ((*name.split("/"), value) for name, value in fitted["acceptance"].items())}
    # The adaptive engine goes first so that a broken hook shows up at once.
    engines = [("adaptive", STRIDE, True), ("dense", 0, False)] + ([] if args.check else [("native-8", 8, False)])
    if args.check and args.round:
        engines.append(("native-8", 8, False))
    if args.arms:
        engines = engines[:1]
    rows, outputs = [], {}

    with (args.output / "measurements.jsonl").open("w") as journal, \
            gzip.open(args.output / "outputs.jsonl.gz", "wt") as saved:
        for engine, k, adaptive in engines:
            args.adaptive = adaptive
            worker = Worker(upstream, k, args)
            try:
                worker.run(warmup)
                shapes = set()
                for group, mixed, payload in inputs:
                    arms = policies(fit, group.reasoning, args.check, args.round) if adaptive else {engine: None}
                    if args.arms:
                        arms = {arm: policy for arm, policy in arms.items() if arm in args.arms}
                    decisions = {}
                    if adaptive and args.router:
                        arms.pop("round-margin", None)
                        for arm, lengths in (("router-2", (0, 8)), ("router-4", (0, 4, 8, 12))):
                            k, decisions[arm] = routed(payload, group.reasoning, lengths)
                            arms[arm] = {"policy": "fixed", "k": k}
                    if (group.batch, group.context) not in shapes:
                        shapes.add((group.batch, group.context))
                        for policy in ({"policy": "fixed", "k": 8}, {"policy": "fixed", "k": 0}) if adaptive else (None,):
                            worker.run([(ids, min(cap, 48)) for ids, cap in payload], policy)
                    for arm, policy in arms.items():
                        data = worker.run(payload, policy)
                        data["seconds"] += decisions.get(arm, 0.0)  # the router's decision time counts
                        row = {"group": group.name, "batch": group.batch, "context": group.context,
                               "reasoning": group.reasoning, "mixed": mixed, "arm": arm, "engine": engine,
                               **({"router_k": policy["k"]} if arm in decisions else {}),
                               **{key: data.get(key) for key in (
                                   "seconds", "tokens", "draft_tokens", "accepted_draft_tokens",
                                   "choices", "resumed", "off_tokens")}}
                        rows.append(row)
                        outputs[arm, group.name] = data["outputs"]
                        journal.write(json.dumps(row) + "\n")
                        journal.flush()
                        saved.write(json.dumps({"group": group.name, "arm": arm, "outputs": data["outputs"]}) + "\n")
                        saved.flush()
                        accepted = (f" accepted {data['accepted_draft_tokens'] / data['draft_tokens']:.3f}"
                                    if data["draft_tokens"] else "")
                        print(f"{group.name:8s} B={group.batch:<3d} L={group.context:<4d} {arm:9s} "
                              f"{data['tokens'] / data['seconds']:8.0f} tok/s{accepted} "
                              f"choices={data.get('choices')} off={data.get('off_tokens')} "
                              f"resumed={data.get('resumed')}", flush=True)
            finally:
                worker.close()

    # Without the dense engine there is nothing to compare outputs with; the journal has the timings.
    summary = {"measured_on_gpu": True, "arms_only": args.arms} if args.arms else summarize(rows, outputs)
    summary["measured_on_gpu"] = not args.fixture
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
