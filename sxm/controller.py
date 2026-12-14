"""Per-request draft-length policies for the adaptive worker.

Plain Python, because a policy is asked once per request per round on the scheduler's
critical path. `choose` returns the next draft length for one request, 0 meaning normal
decoding. PerRequest is the scalar form of acceptance_sim.PerRequest: a per-token
acceptance estimate per request, and the fitted step cost from cost_model.py.
"""

from math import exp, log

LENGTHS = (4, 8, 12)
RATIO, FLOOR = 0.05, 192  # the pillar cache's sparse share and minimum budget
PROBE_AFTER = 64  # tokens of normal decoding before speculation is reconsidered
RECHECK = 16  # while off, re-evaluate the cost only this often


def logit(x):
    return log(x / (1 - x))


class Fixed:
    """Every request drafts k tokens every round (k=0: normal decoding throughout)."""

    def __init__(self, k):
        self.k = k

    def choose(self, request, active):
        return self.k

    def observe(self, request, k, drafted, accepted):
        pass


class Switch:
    """Test policy: draft k, except normal decoding while the output position is in [lo, hi)."""

    def __init__(self, k, lo, hi):
        self.k, self.lo, self.hi = k, lo, hi

    def choose(self, request, active):
        return 0 if self.lo <= request.len_token_ids - request.len_input < self.hi else self.k

    def observe(self, request, k, drafted, accepted):
        pass


class Estimate:
    """Per-token acceptance for every draft length: calibration priors shifted by what was observed."""

    def __init__(self, priors):
        self.priors = priors
        middle = priors[8]
        self.hits, self.misses = 4 * middle / (1 - middle), 4.0  # prior worth four rejections
        self.weight = self.hits + self.misses
        self.reference = self.weight * logit(middle)
        self.idle = 0
        self.k = None

    def update(self, k, drafted, accepted, decay=0.8):
        miss = accepted < drafted
        seen = accepted + miss
        self.hits = decay * self.hits + accepted
        self.misses = decay * self.misses + miss
        self.weight = decay * self.weight + seen
        self.reference = decay * self.reference + seen * logit(self.priors[k])

    def alpha(self, k):
        # After a long run of full acceptances the misses decay to nothing; keep the ratio below 1.
        shift = logit(min(1 - 1e-9, self.hits / (self.hits + self.misses))) - self.reference / self.weight
        return min(0.995, max(0.02, 1 / (1 + exp(-(logit(self.priors[k]) + shift)))))


def costs(constants, lengths, off, active, length, alpha):
    """Predicted seconds per output token of one request for every draft length (0: normal decoding)."""
    c, g, a, v = constants
    sparse = min(length, max(RATIO * length, FLOOR))
    found = {0: c / active + g + a * length} if off else {}
    for k in lengths:
        rate = alpha(k)
        tokens = (1 - rate ** (k + 1)) / (1 - rate)
        found[k] = ((k + 1) * c / active + g * (2 * k + 1) + a * (k * sparse + length) + v / active) / tokens
    return found


class PerRequest:
    """Each request picks the draft length with the lowest predicted time per token."""

    def __init__(self, constants, priors, lengths=LENGTHS, off=True):
        self.constants, self.priors = constants, priors
        self.lengths, self.off = lengths, off
        self.states = {}

    def best(self, active, length, alpha):
        found = costs(self.constants, self.lengths, self.off, active, length, alpha)
        return min(found, key=found.get)

    def choose(self, request, active):
        state = self.states.get(request.request_id)
        if state is None:
            state = self.states[request.request_id] = Estimate(self.priors)
        if state.k == 0:
            state.idle += 1
            if state.idle % RECHECK:
                return 0
        length = request.len_kv_cache
        k = self.best(active, length, state.alpha)
        if k == 0 and state.idle >= PROBE_AFTER:
            # Nothing is observed while off. Look again with a short draft, unless
            # speculation could not win here even if every token were accepted.
            state.idle = 0
            if self.best(active, length, lambda _: 0.995):
                k = self.lengths[0]
        if k:
            state.idle = 0
        state.k = k
        return k

    def observe(self, request, k, drafted, accepted):
        state = self.states.get(request.request_id)
        if state is not None and k in self.priors:
            state.update(k, drafted, accepted)


class PerRound:
    """One draft length for the whole batch, reconsidered whenever a request finishes a round.

    The cost is that of an average request: the active count, the mean length, and one
    acceptance estimate pooled over the batch. Each request takes up a new length at its own
    next verification. With a margin, the batch leaves its current length only for one
    predicted to be that much cheaper. While off, the cost is re-evaluated every RECHECK
    steps, and after PROBE_AFTER steps the batch drafts one short round to observe acceptance.
    """

    stagger = True  # requests resuming together start part-way through the cycle, as upstream starts them

    def __init__(self, constants, priors, lengths=LENGTHS, margin=0.0):
        self.constants, self.lengths, self.margin = constants, lengths, margin
        self.estimate = Estimate(priors)
        self.k = None
        self.step = self.decided = self.off_since = self.hold = self.release = 0
        self.requests = ()

    def begin(self, requests):
        """Called once per engine step with the active requests."""
        self.step += 1
        self.requests = requests

    def decide(self, active, request):
        length = sum(r.len_token_ids for r in self.requests) / max(1, len(self.requests)) or request.len_token_ids
        found = costs(self.constants, self.lengths, True, active, length, self.estimate.alpha)
        k = min(found, key=found.get)
        if self.k is not None and k != self.k and found[k] > (1 - self.margin) * found[self.k]:
            k = self.k
        if k == 0 and self.k == 0 and self.step - self.off_since >= PROBE_AFTER:
            self.off_since = self.step
            if min(costs(self.constants, self.lengths, True, active, length, lambda _: 0.995).items(),
                   key=lambda item: item[1])[0]:
                # Keep the short draft until every request reported, or a few rounds passed.
                k, self.hold, self.release = self.lengths[0], active, self.step + 4 * (self.lengths[0] + 2)
        if k == 0 and self.k != 0:
            self.off_since = self.step
        self.k = k

    def choose(self, request, active):
        if self.decided != self.step and (self.hold <= 0 or self.step >= self.release) and (
                self.k != 0 or self.step - self.decided >= RECHECK):
            self.decided = self.step
            self.decide(active, request)
        return self.k

    def observe(self, request, k, drafted, accepted):
        self.hold -= 1
        # The memory of one request's estimate, counted in rounds of the batch.
        self.estimate.update(k, drafted, accepted, 0.8 ** (1 / max(1, len(self.requests))))


def build(spec):
    """A policy from its JSON description in a worker message."""
    kind = spec["policy"]
    if kind == "fixed":
        return Fixed(spec["k"])
    if kind == "switch":
        return Switch(spec["k"], spec["lo"], spec["hi"])
    if kind == "request":
        priors = {int(k): value for k, value in spec["priors"].items()}
        return PerRequest(spec["constants"], priors, tuple(spec.get("lengths", LENGTHS)), spec.get("off", True))
    if kind == "round":
        priors = {int(k): value for k, value in spec["priors"].items()}
        return PerRound(spec["constants"], priors, tuple(spec.get("lengths", LENGTHS)), spec.get("margin", 0.0))
    raise ValueError(f"Unknown policy {kind}")
