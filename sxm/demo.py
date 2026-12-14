"""Demo: time plain decode, fixed k=8 and per-round control on a short and a long workload.

A small version of request_benchmark.py --round. It runs one test batch of each workload
through three engines, one engine at a time (each takes most of the GPU's memory):

    dense      SparseSpec's engine with speculation off (plain decode)
    fixed k=8  unmodified SparseSpec
    per round  our engine: one shared draft length, re-chosen as the batch runs

and prints each timing as it finishes, then a table of tokens/s and speedups per workload
and pooled over the workloads run. Everything printed is measured on this machine in this
run. The prompts are the first test batch of each workload, the ones behind the poster.

    python sxm/demo.py --upstream $SPARSESPEC_REPRO_ROOT/SparseSpec          # about 6 minutes
    python sxm/demo.py --upstream ... --workloads all                        # all ten, about 25 minutes
    python sxm/demo.py --replay demo-results/demo.json                       # replay a saved run as a race

Two workloads are not the poster's ten: per round's lead over fixed k=8 on a short and a
long workload together is much larger than the 4% pooled over all ten.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKLOADS = {  # name: (batch, context tokens, reasoning prompts, mixed output lengths)
    "short": (8, 512, True, False),
    "long": (32, 8192, True, False),
}
REST = {
    "8x512-chat": (8, 512, False, False), "32x2048": (32, 2048, True, False), "64x2048": (64, 2048, True, False),
    "128x512": (128, 512, True, False), "64x4096": (64, 4096, True, False), "128x2048": (128, 2048, True, False),
    "32x2048-mixed": (32, 2048, True, True), "64x2048-mixed": (64, 2048, True, True),
}
ARMS = (("dense", "Plain decode"), ("native-8", "Fixed k=8"), ("round", "Per round"))
BAR = 40


def describe(cell):
    batch, context, reasoning, mixed = cell
    return (f"{batch} requests x {context:,}-token prompts" + ("" if reasoning else ", chat")
            + (", mixed output lengths" if mixed else ""))


def table(rows, names):
    """Tokens/s per arm and workload, with speedups against plain decode and fixed k=8."""
    def speed(arm, name=None):
        mine = [r for r in rows if r["arm"] == arm and name in (None, r["workload"])]
        return sum(r["tokens"] for r in mine) / sum(r["seconds"] for r in mine)

    def block(title, name=None):
        print(f"\n{title}")
        top = max(speed(arm, name) for arm, _ in ARMS)
        for arm, label in ARMS:
            value = speed(arm, name)
            notes = [f"{value / speed(other, name) - 1:+.1%} vs. {text.lower()}"
                     for other, text in ARMS[:2] if other != arm]
            print(f"  {label:13s} {'#' * round(BAR * value / top):{BAR}s} {value:8,.0f} tok/s   {', '.join(notes)}")

    for name in names:
        cell = next(r["cell"] for r in rows if r["workload"] == name)
        block(f"{name.upper()}: {describe(cell)}", name)
    if len(names) > 1:
        block(f"OVERALL: pooled over these {len(names)} workloads (total tokens / total time)")


def replay(path, speedup, duration=None):
    """Redraw a saved run as a race: each arm's bar fills in its measured time, divided by `speedup`."""
    saved = json.loads(Path(path).read_text())
    rows, names = saved["rows"], saved["workloads"]
    print("Replay of measured timings (not a live run)."
          + (f" Each race is scaled so the slowest finishes in {duration:g} s." if duration
             else f" Time is sped up {speedup:g}x." if speedup != 1 else ""))
    for name in names:
        mine = {r["arm"]: r for r in rows if r["workload"] == name}
        if duration:
            speedup = max(r["seconds"] for r in mine.values()) / duration
        print(f"\n{name.upper()}: {describe(mine['dense']['cell'])}")
        print("\n" * (len(ARMS) - 1), end="")
        started, done = time.perf_counter(), False
        while not done:
            elapsed = (time.perf_counter() - started) * speedup
            done = all(elapsed >= mine[arm]["seconds"] for arm, _ in ARMS)
            print(f"\x1b[{len(ARMS) - 1}A", end="") if len(ARMS) > 1 else None
            for i, (arm, label) in enumerate(ARMS):
                share = min(1.0, elapsed / mine[arm]["seconds"])
                state = f"done in {mine[arm]['seconds']:5.1f} s" if share == 1 else f"{min(elapsed, mine[arm]['seconds']):5.1f} s"
                print(f"\r  {label:13s} [{'#' * round(BAR * share):{BAR}s}] {state}\x1b[K",
                      end="\n" if i < len(ARMS) - 1 else "", flush=True)
            time.sleep(0.05)
        print()
    table(rows, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, help="SparseSpec checkout built by upstream_sxm.sh")
    parser.add_argument("--output", type=Path, default=Path("demo-results"), help="folder for demo.json and engine logs")
    parser.add_argument("--fit", type=Path, default=HERE.parent / "data" / "request_fit.json",
                        help="cost constants and acceptance priors the controller uses")
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS),
                        help=f"any of: {' '.join([*WORKLOADS, *REST])}, or all")
    parser.add_argument("--cap", type=int, default=2048, help="output tokens per request (the poster used 2048)")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--fraction", type=float, default=0.88, help="GPU memory given to the engine that is loaded")
    parser.add_argument("--replay", type=Path, help="replay a saved demo.json as a race; needs no GPU")
    parser.add_argument("--speedup", type=float, default=1.0, help="with --replay: play this many times faster")
    parser.add_argument("--duration", type=float, help="with --replay: seconds each race takes, whatever its real length")
    parser.add_argument("--fixture", action="store_true", help="dry run without a GPU, with made-up timings")
    args = parser.parse_args()
    if args.replay:
        return replay(args.replay, args.speedup, args.duration)
    if not args.upstream:
        parser.error("--upstream is required unless --replay is given")

    # Imported here so that --replay runs on a laptop with nothing installed.
    from adaptive_benchmark import Worker
    from workload import CELLS, build
    from request_benchmark import SPREAD, STRIDE, policies
    from workload import Group

    known = {**WORKLOADS, **REST}
    names = list(known) if args.workloads == ["all"] else args.workloads
    unknown = [name for name in names if name not in known]
    if unknown:
        parser.error(f"unknown workloads: {' '.join(unknown)}")
    fit = json.loads(args.fit.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    args.tokens, args.batch = False, max(known[name][0] for name in names)
    tokenizer = None
    if not args.fixture:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)

    inputs = []
    for name in names:
        batch, context, reasoning, mixed = cell = known[name]
        # The names request_benchmark.py gives its first test batch, so the prompts are the same.
        number = 200 + 2 * SPREAD.index((batch, context, reasoning)) if mixed else 4 * CELLS.index((batch, context, reasoning)) + 2
        group = Group(f"test-{number}", batch, context, reasoning, args.cap if reasoning else 512)
        inputs.append((name, cell, group, build(tokenizer, group, "test", mixed)))
        print(f"{name:>14s}: {describe(cell)}")

    rows = []
    for (arm, label), (k, adaptive) in zip(ARMS, ((0, False), (8, False), (STRIDE, True))):
        print(f"\n=== {label}: loading the engine ...", flush=True)
        args.adaptive = adaptive
        loading = time.perf_counter()
        worker = Worker(args.upstream.resolve(), k, args)
        try:
            for name, cell, group, payload in inputs:
                policy = policies(fit, group.reasoning, False, shared=True)["round"] if adaptive else None
                # Untimed short runs first, so that the timed run does not pay for first-use set-up.
                for warm in ({"policy": "fixed", "k": 8}, {"policy": "fixed", "k": 0}) if adaptive else (None,):
                    worker.run([(ids, min(cap, 48)) for ids, cap in payload], warm)
                if name == inputs[0][0]:
                    print(f"    ready after {time.perf_counter() - loading:.0f} s")
                print(f"    {name:>14s}: running ...", end="", flush=True)
                data = worker.run(payload, policy)
                rows.append({"workload": name, "cell": cell, "arm": arm, "seconds": data["seconds"],
                             "tokens": data["tokens"], "choices": data.get("choices"),
                             "off_tokens": data.get("off_tokens")})
                extra = ""
                if adaptive:
                    picked = {key: value for key, value in (data.get("choices") or {}).items() if key != "0"}
                    extra = (f"   draft lengths chosen {picked or 'none'}, "
                             f"{(data.get('off_tokens') or 0) / max(1, data['tokens']):.0%} of tokens with speculation off")
                print(f"\r    {name:>14s}: {data['tokens']:,} tokens in {data['seconds']:6.2f} s = "
                      f"{data['tokens'] / data['seconds']:8,.0f} tok/s{extra}", flush=True)
        finally:
            worker.close()

    saved = {"measured_on_gpu": not args.fixture, "model": args.model, "cap": args.cap, "workloads": names, "rows": rows}
    (args.output / "demo.json").write_text(json.dumps(saved, indent=1) + "\n")
    table(rows, names)
    print(f"\nSaved to {args.output / 'demo.json'}. Replay it with: python {Path(sys.argv[0]).name} --replay {args.output / 'demo.json'}")
    if args.fixture:
        print("These are fixture numbers from a dry run, not measurements.")


if __name__ == "__main__":
    main()
