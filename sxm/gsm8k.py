"""Paired GSM8K extension. Usage: python sxm/gsm8k.py UPSTREAM NEW_OUTPUT BASELINE_JSONL MODEL."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from paired_ablations import math_groups, answer, PIN, FOUR, cost_model
from request_benchmark import Worker, policies, STRIDE
from worker import result

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and len(sys.argv) != 5:
    sys.exit(__doc__)
old = (
    [json.loads(line) for line in (Path(sys.argv[3])).read_text().splitlines()]
    if __name__ == "__main__"
    else []
)
dense = {r["group"]: r for r in old if r["arm"] == "fixed-0"}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def totals(rows):
    counts = Counter()
    for row in rows:
        base = dense[row["group"]]["answers"]
        for ref, item in zip(base, row["answers"], strict=True):
            assert (ref["id"], ref["gold"]) == (item["id"], item["gold"])
            assert answer(item["text"]) == item["pred"]
            assert item["correct"] == (item["gold"] == item["pred"])
            counts.update(
                n=1,
                correct=int(item["correct"]),
                exact=int(ref["sha256"] == item["sha256"]),
                lost=int(ref["correct"] and not item["correct"]),
                gained=int(item["correct"] and not ref["correct"]),
                cap=int(item["tokens"] >= 512),
                unparsed=int(item["pred"] is None),
            )
    assert counts["n"] == 80 and len({r["group"] for r in rows}) == 4
    assert (
        counts["correct"]
        == sum(a["correct"] for b in dense.values() for a in b["answers"])
        - counts["lost"]
        + counts["gained"]
    )
    return dict(counts, accuracy=100 * counts["correct"] / 80, parity=100 * counts["exact"] / 80)


def route(payload, fit):
    constants = np.array(list(fit["constants"].values()))
    alphas = {
        (name.startswith("reasoning/"), int(name.split("=")[1])): a
        for name, a in fit["acceptance"].items()
    }
    cell = (len(payload), float(np.mean([len(ids) for ids, _ in payload])), True)
    return min(FOUR, key=lambda k: cost_model.predicted_seconds(constants, cell, 512, k, alphas))


def run():
    from transformers import AutoTokenizer
    import transformers, torch

    args = argparse.Namespace(
        upstream=Path(sys.argv[1]).resolve(),
        output=Path(sys.argv[2]),
        model=sys.argv[4],
        tokens=True,
        groups=2,
        cap=512,
        batch=128,
        fraction=0.88,
        adaptive=True,
        fixture=False,
    )
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.upstream, text=True).strip()
        == PIN
    )
    args.output.mkdir(exist_ok=False)
    out = args.output
    tok = AutoTokenizer.from_pretrained(args.model)
    groups = list(math_groups(args, tok))
    fit = json.loads((root / "data/request_fit.json").read_text())
    router = json.loads((root / "data/cost_model.json").read_text())
    specs = {**policies(fit, True, False, True), **policies(fit, True, False)}
    summary = {
        arm: totals([r for r in old if r["arm"] == arm]) for arm in ("fixed-0", "fixed-8", "two")
    }
    print("Original", summary, flush=True)
    prompts = {}
    reference = {}
    for name, _, payload, keys in groups:
        base = dense[name]
        assert keys == [(r["id"], r["gold"]) for r in base["answers"]]
        assert statistics.mean(len(p) for p, _ in payload) == base["mean_context"]
        prompts[name] = payload
        for a in base["answers"]:
            ids = tok.encode(a["text"], add_special_tokens=False)
            if result([ids], 0)["output_hashes"][0] == a["sha256"]:
                reference[str(a["id"])] = ids
    save(out / "prompts.json", prompts)
    save(out / "dense_verified_ids.json", reference)
    print("Hash-verified dense token reconstructions", len(reference), flush=True)
    save(
        out / "configuration.json",
        dict(
            args=vars(args),
            pin=PIN,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            transformers=transformers.__version__,
            checkpoint=str(Path(args.model) / "config.json"),
            fit=fit,
            router_sha256=hashlib.sha256(
                (root / "data/cost_model.json").read_bytes()
            ).hexdigest(),
            revision=(
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
                if (root / ".git").exists()
                else "snapshot"
            ),
            seed=74112,
        ),
    )
    worker = Worker(args.upstream, STRIDE, args)
    try:
        worker.run(groups[0][2])
        for arm in ("round", "request", "router-4", "request-on", "fixed-4", "fixed-12"):
            rows = []
            with (out / (arm + ".jsonl")).open("x") as log:
                for name, _, payload, keys in groups:
                    if arm == "round" and name in ("gsm-0", "gsm-1"):
                        for k in (8, 0):
                            worker.run([(p, 48) for p, _ in payload], {"policy": "fixed", "k": k})
                    spec = (
                        {"policy": "fixed", "k": route(payload, router)}
                        if arm == "router-4"
                        else specs[arm]
                    )
                    data = worker.run(payload, spec)
                    items = []
                    for (idx, gold), ids, h in zip(
                        keys, data.pop("outputs"), data.pop("output_hashes"), strict=True
                    ):
                        text = tok.decode(ids, skip_special_tokens=True)
                        pred = answer(text)
                        items.append(
                            dict(
                                id=idx,
                                gold=gold,
                                pred=pred,
                                text=text,
                                correct=pred == gold,
                                tokens=len(ids),
                                cap_hit=len(ids) >= 512,
                                sha256=h,
                                ids=ids,
                            )
                        )
                    row = dict(group=name, arm=arm, spec=spec, answers=items, **data)
                    rows.append(row)
                    print(json.dumps(row), file=log, flush=True)
                    print(
                        arm,
                        name,
                        sum(i["correct"] for i in items),
                        data["choices"],
                        data["off_tokens"],
                        flush=True,
                    )
            summary[arm] = totals(rows)
            summary[arm]["after_verify"] = dict(
                sum((Counter(r["choices"]) for r in rows), Counter())
            )
            calls = Counter(summary[arm]["after_verify"])
            for row in rows:
                calls.update(row["normal_calls"])
            summary[arm]["calls"] = dict(calls)
            summary[arm]["off_tokens"] = sum(r["off_tokens"] for r in rows)
            if arm == "router-4":
                summary[arm]["batch_k"] = [r["spec"]["k"] for r in rows]
            save(out / "summary.json", summary)
            print("COMPLETE", arm, summary[arm], flush=True)
    finally:
        worker.close()
    if len(reference) < 80:
        args.adaptive = False
        args.batch = 32
        args.fraction = 0.4
        worker = Worker(args.upstream, 0, args)
        try:
            for name, _, payload, keys in groups:
                if all(str(idx) in reference for idx, _ in keys):
                    continue
                worker.run([(p, 16) for p, _ in payload])
                data = worker.run(payload)
                save(out / (name + "-dense-recovery.json"), data)
                for (idx, _), ids, h, a in zip(
                    keys,
                    data["outputs"],
                    data["output_hashes"],
                    dense[name]["answers"],
                    strict=True,
                ):
                    if h == a["sha256"]:
                        reference[str(idx)] = ids
            save(out / "dense_verified_ids.json", reference)
        finally:
            worker.close()
    near(out, reference, prompts, args.model)


def near(out, reference, prompts, model_name):
    import torch
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).cuda().eval()
    )
    cases = []
    agreed = []
    for line in (out / "round.jsonl").read_text().splitlines():
        r = json.loads(line)
        for (prompt, _), a in zip(prompts[r["group"]], r["answers"], strict=True):
            ids = reference.get(str(a["id"]))
            if ids is None:
                continue
            other = a["ids"]
            pos = next((i for i, (x, y) in enumerate(zip(ids, other)) if x != y), None)
            if pos is None:
                continue
            assert ids[:pos] == other[:pos]
            prefix = prompt + ids[:pos]
            with torch.no_grad():
                logits = (
                    model(torch.tensor([prefix], device="cuda"))
                    .logits[0, len(prompt) - 1 :]
                    .float()
                )
                top = logits.topk(2, dim=-1)
                gaps = (top.values[:, 0] - top.values[:, 1]).tolist()
            agreed.extend(gaps[:-1])
            cases.append(
                dict(
                    id=a["id"],
                    offset=pos,
                    dense=ids[pos],
                    other=other[pos],
                    gap=gaps[-1],
                    top2=top.indices[-1].tolist(),
                    both=set(top.indices[-1].tolist()) == {ids[pos], other[pos]},
                )
            )
    stats = dict(
        n=len(cases),
        both=sum(x["both"] for x in cases),
        verified=len(reference),
        median=statistics.median(x["gap"] for x in cases) if cases else None,
        agreement=statistics.median(agreed) if agreed else None,
        positions=len(agreed),
    )
    print("NEAR", stats, flush=True)
    save(out / "round_near.json", dict(summary=stats, cases=cases, agreed=agreed))


if __name__ == "__main__":
    run()
