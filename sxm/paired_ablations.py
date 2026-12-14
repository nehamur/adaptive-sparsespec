"""Run from sxm/ in the project checkout. The two studies use separate resident engines."""

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from grading import answer, numeric
from pathlib import Path

import numpy as np
import cost_model
from adaptive_benchmark import Worker
from workload import Group, build

PIN = "5c9616c9af109ecec0fdf193221d3f5be6f05922"
TWO = (0, 8)
FOUR = (0, 4, 8, 12)
CONSTANTS = (
    "seconds_per_step",
    "seconds_per_mlp_token",
    "seconds_per_cache_token_read",
    "seconds_per_cycle",
)


def verify_math_batch(name, payload, keys):
    """Compare ordered IDs, gold answers, input token IDs and caps to the archived study."""
    archive = Path(__file__).resolve().parents[1] / "data/gsm8k.json"
    saved = json.loads(archive.read_text())
    dense = next(r for r in saved["rows"] if r["group"] == name and r["arm"] == "fixed-0")
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    if keys != [(a["id"], a["gold"]) for a in dense["answers"]] or digest != saved["prompt_sha256"][name]:
        raise ValueError(f"{name} differs from the archived GSM8K inputs. Check data, tokenizer and template.")


def math_groups(args, tok):
    data = args.upstream / "eval/benchmarks/data/gsm8k"
    tests = [json.loads(s) for s in (data / "test.jsonl").read_text().splitlines()]
    demos = [json.loads(s) for s in (data / "train.jsonl").read_text().splitlines()[:32]]
    random.Random(74112).shuffle(tests)
    offset = 0
    for index, (batch, long_prompt) in enumerate([(8, False), (32, True)] * args.groups):
        rows = tests[offset : offset + batch]
        offset += batch
        prefix = ""
        if long_prompt:
            for demo in demos:
                prefix += f"Example question: {demo['question']}\nSolution: {demo['answer']}\n\n"
                if len(tok.encode(prefix)) >= 2304:
                    break
        payload, keys = [], []
        for row in rows:
            prompt = (
                prefix
                + "Solve this question. Put the final number in \\boxed{}.\n"
                + row["question"]
            )
            ids = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            gold = numeric(row["answer"].split("####")[-1])
            if gold is None:
                raise ValueError(row["idx"])
            keys.append((row["idx"], gold))
            payload.append((ids, args.cap))
        if args.groups == 2 and args.cap == 512:
            verify_math_batch(f"gsm-{index}", payload, keys)
        yield f"gsm-{index}", True, payload, keys


def grid_groups(args, tok):
    for r in range(args.groups):
        for i, (batch, ctx, reasoning) in enumerate(
            (
                (8, 512, False),
                (16, 2048, True),
                (24, 2048, True),
                (32, 2048, True),
                (16, 4096, True),
                (16, 4096, False),
                (32, 2432, True),
            )
        ):
            g = Group(f"test-{9000 + 10*r + i}", batch, ctx, reasoning, args.cap)
            yield g.name, reasoning, build(tok, g, "test", False), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["math", "grid"])
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument(
        "--fit",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/cost_model.json",
    )
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--groups", type=int, default=2)
    p.add_argument("--fraction", type=float)
    args = p.parse_args()
    args.upstream = args.upstream.resolve()
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.upstream, text=True).strip()
        == PIN
    )
    args.fixture, args.tokens, args.batch = False, args.study == "math", 32
    args.fraction = args.fraction or (0.4 if args.tokens else 0.2)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    fit = json.loads(args.fit.read_text())
    constants = np.array([fit["constants"][s] for s in CONSTANTS])
    alphas = {
        (name.startswith("reasoning/"), int(name.split("=")[1])): val
        for name, val in fit["acceptance"].items()
    }
    config = {
        **vars(args),
        "upstream_commit": PIN,
        "fit_sha256": hashlib.sha256(args.fit.read_bytes()).hexdigest(),
    }
    (args.output / "configuration.json").write_text(json.dumps(config, default=str, indent=2))
    inputs = list((math_groups if args.tokens else grid_groups)(args, tok))
    lengths = TWO if args.tokens else FOUR
    arms = [f"fixed-{k}" for k in lengths] + (["two"] if args.tokens else ["two", "four"])
    totals = {arm: [0, 0.0] for arm in arms}
    scores = {arm: {} for arm in arms}
    choices = {arm: Counter() for arm in arms}
    with ExitStack() as stack:
        journal = stack.enter_context((args.output / "measurements.jsonl").open("w", buffering=1))
        workers = {}
        for k in lengths:
            workers[k] = Worker(args.upstream, k, args)
            stack.callback(workers[k].close)
        warmed = set()
        for index, (group, reasoning, payload, keys) in enumerate(inputs):
            batch = len(payload)
            context = statistics.mean(len(ids) for ids, _ in payload)
            cap = statistics.mean(n for _, n in payload)
            shape = (batch, round(context / 256))
            if shape not in warmed:
                for worker in workers.values():
                    worker.run([(ids, min(16, n)) for ids, n in payload])
                warmed.add(shape)
            for arm in arms[index % len(arms) :] + arms[: index % len(arms)]:
                decision = 0.0
                if arm.startswith("fixed"):
                    k = int(arm.split("-")[1])
                else:
                    start = time.perf_counter()
                    k = min(
                        TWO if arm == "two" else FOUR,
                        key=lambda v: cost_model.predicted_seconds(
                            constants, (batch, context, reasoning), cap, v, alphas
                        ),
                    )
                    decision = time.perf_counter() - start
                data = workers[k].run(payload)
                seconds = data["seconds"] + decision
                row = dict(
                    group=group,
                    arm=arm,
                    k=k,
                    batch=batch,
                    mean_context=context,
                    output_cap=cap,
                    decision_seconds=decision,
                    seconds=seconds,
                    tokens=data["tokens"],
                    hashes=data["output_hashes"],
                )
                if keys:
                    results = []
                    for (idx, gold), ids, h in zip(
                        keys, data["outputs"], data["output_hashes"], strict=True
                    ):
                        text = tok.decode(ids, skip_special_tokens=True)
                        pred = answer(text)
                        results.append(
                            dict(
                                id=idx,
                                gold=gold,
                                pred=pred,
                                text=text,
                                correct=pred == gold,
                                tokens=len(ids),
                                cap_hit=len(ids) >= args.cap,
                                sha256=h,
                            )
                        )
                        scores[arm][idx] = results[-1]
                    row["answers"] = results
                journal.write(json.dumps(row) + "\n")
                choices[arm][k] += 1
                totals[arm][0] += data["tokens"]
                totals[arm][1] += seconds
                print(group, arm, k, round(data["tokens"] / seconds), flush=True)
    summary = {
        "tokens_per_second": {arm: n / s for arm, (n, s) in totals.items()},
        "choices": choices,
    }
    if args.tokens:
        dense = scores["fixed-0"]
        summary["paired_vs_dense"] = {}
        for arm, records in scores.items():
            assert records.keys() == dense.keys()
            summary["paired_vs_dense"][arm] = dict(
                n=len(records),
                correct=sum(r["correct"] for r in records.values()),
                exact=sum(r["sha256"] == dense[i]["sha256"] for i, r in records.items()),
                gained=sum(r["correct"] and not dense[i]["correct"] for i, r in records.items()),
                lost=sum(dense[i]["correct"] and not r["correct"] for i, r in records.items()),
                unparsed=sum(r["pred"] is None for r in records.values()),
                cap_hit=sum(r["cap_hit"] for r in records.values()),
            )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
