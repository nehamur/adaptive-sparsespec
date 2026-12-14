"""Recompute paired GSM8K scores and pooled throughput with the standard library."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from grading import answer

archive = Path(__file__).resolve().parents[1] / "data"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(path.read_text())


def check_responses(rows):
    """Re-extract every prediction from the archived, deduplicated response text."""
    responses = {}
    for r in read(archive / "responses.jsonl"):
        pred = answer(r["text"])
        for arm in r["policies"]:
            key = (r["group"], r["id"], arm)
            if key in responses:
                raise ValueError(f"Duplicate response for {key}")
            responses[key] = (r["sha256"], pred)
    for row in rows:
        for item in row["answers"]:
            key = (row["group"], item["id"], row["arm"])
            if responses.pop(key) != (item["sha256"], item["pred"]):
                raise ValueError(f"Response hash label or extracted answer differs for {key}")
    if responses:
        raise ValueError("Unexpected extra responses in archive")


def correctness(out, rows, near):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    scores, choices = [], []
    arms = [
        "fixed-0",
        "fixed-8",
        "two",
        "round",
        "request",
        "router-4",
        "request-on",
        "fixed-4",
        "fixed-12",
    ]
    assert set(groups) == set(arms)
    dense = [a for row in groups["fixed-0"] for a in row["answers"]]
    assert len({a["id"] for a in dense}) == 80
    for arm in arms:
        batches = groups[arm]
        assert [r["group"] for r in batches] == [f"gsm-{i}" for i in range(4)]
        assert [len(r["answers"]) for r in batches] == [8, 32, 8, 32]
        items = [a for row in batches for a in row["answers"]]
        counts = Counter()
        for a, b in zip(items, dense):
            assert (a["id"], a["gold"]) == (b["id"], b["gold"])
            ok = a["pred"] == a["gold"]
            ref = b["pred"] == b["gold"]
            same = a["sha256"] == b["sha256"]
            assert not same or (a["tokens"], a["pred"]) == (b["tokens"], b["pred"])
            counts.update(
                correct=ok,
                exact=same,
                lost=ref and not ok,
                gained=ok and not ref,
                cap=a["tokens"] >= 512,
                unparsed=a["pred"] is None,
            )
        scores.append(
            dict(
                policy=arm,
                n=len(items),
                **counts,
                accuracy_pct=100 * counts["correct"] / len(items),
                exact_pct=100 * counts["exact"] / len(items),
            )
        )
        dynamic = arm in ("round", "request", "request-on")
        hist = Counter()
        for r in batches:
            if dynamic:
                hist.update(r["choices"])
                hist.update(r["normal_calls"])
            else:
                hist[str(r["k"] if "k" in r else r["spec"]["k"])] += 1
        assert sum(hist.values()) and set(hist) <= {"0", "4", "8", "12"}
        choices.append(
            dict(
                policy=arm,
                unit="calls" if dynamic else "batches",
                **{"k" + k: hist[k] for k in ("0", "4", "8", "12")},
            )
        )
    table(out / "correctness.csv", scores)
    table(out / "choices.csv", choices)
    cases, agreed = near["cases"], near["agreed"]
    stats = dict(
        divergences=len(cases),
        top_two=sum(set(c["top2"]) == {c["dense"], c["other"]} for c in cases),
        median_gap=median(c["gap"] for c in cases) if cases else None,
        agreeing_positions=len(agreed),
        median_agree=median(agreed) if agreed else None,
    )
    table(out / "near.csv", [stats])


def reconstruct(arms):
    """Replay calibration-only choices against matching adaptive-engine timings."""
    fit = json.loads((archive / "figure5_fit.json").read_text())
    if fit["splits"] != ["dev", "validation"] or fit["rows"] != 224:
        raise ValueError("Expected the Figure 5 calibration fit")
    c, g, a, h = fit["constants"].values()
    samples = defaultdict(list)
    for arm in ("fixed-8", "router-2", "router-4"):
        for r in arms[arm]:
            if r["engine"] != "adaptive":
                raise ValueError("Expected adaptive-engine timings")
            k = 8 if arm == "fixed-8" else r["router_k"]
            samples[r["group"], k].append(r)

    for arm, options in (("router-2", (0, 8)), ("router-4", (0, 4, 8, 12))):
        estimates = []
        for r in arms[arm]:
            b, ctx = r["batch"], r["context"]
            kind = "reasoning" if r["reasoning"] else "chat"
            cap = 2048 if r["reasoning"] else 64
            output = cap * 0.625 if r["mixed"] else cap
            length = ctx + output / 2
            sparse = min(1, max(0.05, 192 / length))

            def score(k):
                # Scalar equivalent of cost_model.predicted_seconds without NumPy.
                alpha = fit["acceptance"][f"{kind}/k={k}"] if k else 0
                cycles = output / (1 + k * alpha)
                steps = cycles * (k + 1)
                mlp = cycles * (2 * k + 1) * b + b * ctx
                reads = cycles * (k * sparse + 1) * b * length
                return c * steps + g * mlp + a * reads + (h * cycles if k else 0)

            k = min(options, key=score)
            rows = samples[r["group"], k]
            if not rows:
                raise ValueError(f"No timing for {r['group']} at k={k}")
            estimates.append(dict(group=r["group"], k=k,
                                  tokens=sum(x["tokens"] for x in rows) / len(rows),
                                  seconds=sum(x["seconds"] for x in rows) / len(rows)))
        arms[arm] = estimates


def throughput(out, paths, replay=False):
    arms = defaultdict(list)
    for path in paths:
        for row in read(path if path.is_file() else path / "measurements.jsonl"):
            arms[row["arm"]].append(row)
    groups = {r["group"] for r in arms["dense"]}
    assert len(groups) == 20
    if len(arms) != 8:
        raise ValueError("Expected eight throughput policies.")
    if replay:
        reconstruct(arms)
    rates = {}
    for arm, rows in arms.items():
        assert len(rows) == 20 and {r["group"] for r in rows} == groups
        rates[arm] = sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)
    table(
        out / "throughput.csv",
        [
            dict(policy=a, source="reconstructed" if replay and a.startswith("router-") else "measured",
                 tokens_per_s=round(v, 2), vs_dense=round(v / rates["dense"], 4),
                 batches=len(arms[a]), total_tokens=sum(r["tokens"] for r in arms[a]),
                 total_seconds=sum(r["seconds"] for r in arms[a]))
            for a, v in rates.items()
        ],
    )


if __name__ == "__main__":
    mode, target = sys.argv[1:]
    out = Path(target)
    if mode == "replay":
        print("Offline recalculation from archived measurements only. No model inference or new timings.")
        data = json.loads((archive / "gsm8k.json").read_text())
        check_responses(data["rows"])
        correctness(out, data["rows"], data["near"])
        throughput(out, [archive / "throughput.jsonl"], replay=True)
    if mode in ("gsm8k", "all"):
        rows = read(out / "baselines/measurements.jsonl")
        for path in sorted((out / "adaptive").glob("*.jsonl")):
            rows.extend(read(path))
        correctness(out, rows, json.loads((out / "adaptive/round_near.json").read_text()))
    if mode in ("throughput", "all"):
        if (out / "shared/inputs.json").read_bytes() != (out / "requests/inputs.json").read_bytes():
            raise ValueError("The throughput runs used different inputs or output limits.")
        throughput(out, [out / "shared", out / "requests"])
