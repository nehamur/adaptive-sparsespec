"""Keep one unchanged upstream CUDA-graph engine resident for a fixed stride."""

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict


def send(payload):
    print("@@SPARSESPEC@@" + json.dumps(payload, separators=(",", ":")), flush=True)


def normalize(tokens, eos, cap):
    stop = next((i for i, token in enumerate(tokens) if token in eos or token == -233), len(tokens))
    return list(tokens[:min(stop, cap)])


def result(outputs, seconds, tokens=False, drafted=0, accepted=0):
    return {
        **({"outputs": outputs} if tokens else {}),
        "draft_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "seconds": seconds,
        "tokens": sum(map(len, outputs)),
        "output_hashes": [
            hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
            for tokens in outputs
        ],
    }


def serve(k, execute):
    send({"ready": k})
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("stop"):
            break
        send(execute(message["requests"], message.get("policy")))


def adapt(scheduler, statuses, stride, timed):
    """Let a policy pick every request's next draft length, 0 meaning normal decoding.

    Upstream restarts each request at the beginning of the draft cycle after a verification,
    and starts new requests part-way through it. Starting a request `k` steps before the end
    gives it a draft of k tokens. A request left in the NORMAL state decodes with full
    attention, so that state is "speculation off"; its pillar cache is kept, so it can resume
    with the sparse set of its last verification plus everything generated since.
    The hooks are process-local: upstream files stay unchanged.
    """
    held = set()  # caches whose NORMAL -> DRAFT conversion is skipped in this update
    update = scheduler.update_requests
    verify = scheduler.verify_outputs
    wrapped = []

    def convert_once(cache_class):
        if wrapped:
            return
        wrapped.append(cache_class)
        convert = cache_class.from_kv_cache.__func__

        def from_kv_cache(cls, source, **config):
            if id(source) in held:
                return source, {"ptr": 0, "num_selected_tokens": 0}
            return convert(cls, source, **config)

        cache_class.from_kv_cache = classmethod(from_kv_cache)

    def start(request, k, drafts):
        request.cur_spec_idx = request.initial_idx = stride - drafts
        request.chosen = k

    def updated(self, *arguments):
        policy = timed.get("policy")
        if policy is None:
            return update(self, *arguments)
        convert_once(self.spec_cache_class)
        active = len(self.active_requests)
        if active and hasattr(policy, "begin"):
            policy.begin(self.active_requests)
        before = [(request, request.status) for request in self.active_requests]
        held.clear()
        for request, status in before:
            # A NORMAL request whose cache has caught up is prefilled after this update,
            # and upstream would now move it to DRAFT.
            if status == statuses.NORMAL and request.len_kv_cache == request.len_token_ids:
                request.wanted = policy.choose(request, active)
                timed["normal_calls"][request.wanted] += 1
                request.fresh = type(request.kv_cache_ptr) is not self.spec_cache_class
                if not request.wanted or not request.fresh:
                    held.add(id(request.kv_cache_ptr))
        completed = update(self, *arguments)
        counts = timed["choices"]
        for request, status in before:
            if request.kv_cache_ptr is None or request.status != statuses.DRAFT:
                continue
            if status == statuses.NORMAL:
                k = request.wanted
                if not k:
                    request.status = statuses.NORMAL
                    timed["off_tokens"] += 1
                elif request.fresh:
                    # First round: the draft reads the whole cache, so its acceptance says
                    # nothing about sparse drafts. Stagger the lengths as upstream does.
                    request.cold = True
                    start(request, k, 1 + request.request_id % k)
                else:
                    start(request, k, 1 + request.request_id % k if getattr(policy, "stagger", False) else k)
                    timed["resumed"] += 1
            elif status == statuses.STALL:
                k = policy.choose(request, active)
                counts[k] += 1
                if k:
                    start(request, k, k)
                else:
                    request.status = statuses.NORMAL
        return completed

    def verified(self, request, output_token_ids, **kwargs):
        policy = timed.get("policy")
        if timed:
            drafted, accepted = request.len_draft_probs, len(output_token_ids) - 1
            timed["rounds"][request.request_id].append((drafted, accepted))
            if policy is not None:
                if not getattr(request, "cold", False):
                    policy.observe(request, request.chosen, drafted, accepted)
                request.cold = False
        return verify(self, request, output_token_ids, **kwargs)

    scheduler.update_requests = updated
    scheduler.verify_outputs = verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--tokens", action="store_true", help="also return output token IDs")
    parser.add_argument("--trace", action="store_true", help="also return per-step progress")
    parser.add_argument("--adaptive", action="store_true",
                        help="--k is the longest draft; each run's policy picks per-request lengths")
    args = parser.parse_args()
    if args.fixture:
        def execute(items, policy=None):
            outputs = [[tokens[0], 99] for tokens, _ in items]
            cost = 0.82 if args.k == 8 and len(items) >= 32 else 1.07 if args.k else 1
            data = result(outputs, cost * len(items) * 0.001, args.tokens,
                          args.k * len(items), int(0.8 * args.k * len(items)))
            if args.trace:
                data["trace"] = [[0, 0, len(items), sum(len(ids) for ids, _ in items)],
                                 [data["seconds"], data["tokens"], 0, 0]]
                data["rounds"] = [[[args.k, int(0.8 * args.k)]] if args.k else [] for _ in items]
            return data
        serve(args.k, execute)
        return

    import torch
    import serve.run as native
    from serve.request.request import Request
    from serve.utils import wandb_logger

    def speculation_counters():
        # Upstream accumulates these in process-global metrics even with wandb disabled.
        bucket = getattr(wandb_logger, "log_data", None)
        data = getattr(bucket, "log_data", bucket) or {}
        return (data.get("spec/total_speculative_tokens", 0),
                data.get("spec/accepted_speculative_tokens", 0))

    # Per-step progress of the timed run: seconds, tokens generated, active requests, cache tokens.
    trace, timed = [], {}
    if args.trace:
        scheduler = native.SpecScheduler if args.k else native.BaseScheduler
        prepare = scheduler.prepare_forward_inputs

        def traced(self):
            if timed:
                trace.append((
                    time.perf_counter() - timed["started"],
                    # Drafted tokens awaiting verification are not counted as generated.
                    sum(max(0, min(r.len_token_ids - r.len_input - r.len_draft_probs, cap))
                        for r, cap in timed["requests"]),
                    len(self.active_requests),
                    sum(r.len_kv_cache for r in self.active_requests)))
            return prepare(self)

        # Process-local, like the entry hook below: upstream files stay unchanged.
        scheduler.prepare_forward_inputs = traced

        if args.k and not args.adaptive:
            verify = scheduler.verify_outputs

            def verified(self, request, output_token_ids, **kwargs):
                # Per verification round: tokens drafted, and accepted (the bonus token excluded).
                if timed:
                    timed["rounds"][request.request_id].append(
                        (request.len_draft_probs, len(output_token_ids) - 1))
                return verify(self, request, output_token_ids, **kwargs)

            scheduler.verify_outputs = verified

    if args.adaptive:
        import controller
        adapt(native.SpecScheduler, Request.ReqExecType, args.k, timed)

    entry_name = "run_spec_scheduler" if args.k else "run_base_scheduler"
    original_entry = getattr(native, entry_name)

    def handle_batches(model, pool, warmup, **settings):
        original_settings = dict(settings, num_requests=len(warmup))
        finished = original_entry(model, pool, warmup, **original_settings)
        torch.cuda.synchronize()
        eos = set(settings["eos_token_id"])

        def execute(items, policy=None):
            reserve = sum(len(ids) + cap + args.k + 2 for ids, cap in items)
            if reserve > pool.capacity:
                raise RuntimeError(f"Request group needs {reserve} pages; worker has {pool.capacity}")
            requests = [Request(ids, cap) for ids, cap in items]
            run_settings = dict(settings, num_requests=len(requests))
            before = speculation_counters()
            torch.cuda.synchronize()
            trace.clear()
            started = time.perf_counter()
            timed.update(started=started, requests=[(r, cap) for r, (_, cap) in zip(requests, items)],
                         rounds=[[] for _ in items])
            if args.adaptive and policy:
                timed.update(policy=controller.build(policy), normal_calls=defaultdict(int), choices=defaultdict(int), resumed=0, off_tokens=0)
            completed = original_entry(model, pool, requests, **run_settings)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            rounds = timed.get("rounds")
            choices, resumed, off_tokens = timed.get("choices"), timed.get("resumed"), timed.get("off_tokens")
            normal_calls = timed.get("normal_calls")
            timed.clear()
            after = speculation_counters()
            # A counter below its earlier value means upstream reset it for this run.
            drafted, accepted = (b if b < a else b - a for a, b in zip(before, after))
            if [req.request_id for req in completed] != list(range(len(items))):
                raise RuntimeError("Upstream scheduler returned missing or misordered requests")
            outputs = [
                normalize(req.token_ids[req.len_input:], eos, cap)
                for req, (_, cap) in zip(completed, items, strict=True)
            ]
            data = result(outputs, elapsed, args.tokens, drafted, accepted)
            if args.trace:
                data["trace"] = trace[::max(1, len(trace) // 512)] + [(elapsed, data["tokens"], 0, 0)]
                data["rounds"] = rounds
            if choices is not None:
                # Decisions after a verification, by draft length (0: speculation turned off).
                data["normal_calls"] = dict(normal_calls)
                data["choices"] = {str(k): count for k, count in sorted(choices.items())}
                data["resumed"], data["off_tokens"] = resumed, off_tokens
            return data

        serve(args.k, execute)
        return finished

    # Reuse upstream initialization and call its original schedulers unchanged.
    # The process-local hook keeps the initialized model, pool and graphs alive.
    setattr(native, entry_name, handle_batches)
    try:
        native.run_inference(
            [Request([1000, 1001, 1002], 12)], model_name=args.model,
            max_batch_size=args.batch, tp_ranks=1, mem_fraction=args.fraction,
            cuda_graph=True, async_cpu=True, dtype="bfloat16",
            kv_cache="pillar" if args.k else "full", admit_policy="offloading",
            chunk_size=256, temperature=0.0, spec_stride=args.k or 8,
            budget_ratio=0.05, num_min_budget=192,
        )
    finally:
        setattr(native, entry_name, original_entry)


if __name__ == "__main__":
    main()
