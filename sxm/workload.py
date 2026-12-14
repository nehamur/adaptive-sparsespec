"""Deterministic, disjoint chat and reasoning workloads and an optional local tokenizer."""

from dataclasses import replace
from dataclasses import dataclass

CHAT = {
    "dev": ("suggest a quick packed lunch", "write a thank-you note", "explain why leaves change color"),
    "validation": ("explain how a compass works", "write a reminder about a shared meeting"),
    "test": ("suggest a science museum activity", "write a note rescheduling a study session", "explain how a rainbow forms"),
}
MATH = {
    "dev": (
        "Find the number of ways to tile a 2 by {n} board with dominoes. Derive a recurrence, solve it, and verify small cases.",
        "Compute the sum of the squares of the first {n} positive integers. Give two derivations and explain each step.",
    ),
    "validation": (
        "Find the number of partitions of {n} into at most three positive parts. Derive a counting method and cross-check it.",
        "Count the spanning trees of the complete bipartite graph K(3,{n}). Explain the determinant and combinatorial structure.",
    ),
    "test": (
        "Count binary necklaces of length {n} up to rotation with exactly four ones. Analyze all stabilizers and show your calculation.",
        "Find the least nonnegative solution to x^3 congruent to {n} modulo 143, or prove none exists. Justify every case.",
        "Find the number of surjections from a set of size {n} to a set of size five, deriving two formulas and showing their equivalence.",
    ),
}
BACKGROUND = (
    "The library lending desk keeps records of book titles, return dates, and the "
    "locations of items in different collections. On weekends the reading room "
    "has fewer seats available. The circulation report summarizes requests for "
    "new materials, changes in opening times, and the status of reservations. "
)


@dataclass(frozen=True)
class Group:
    name: str
    batch: int
    context: int
    reasoning: bool
    reasoning_cap: int = 1536

    @property
    def output_cap(self):
        return self.reasoning_cap if self.reasoning else 64



def tokenize(tokenizer, group, split, smoke=False):
    padding_ids = tokenizer.encode(BACKGROUND * 350, add_special_tokens=False)
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    max_output = min(group.output_cap, 32) if smoke else group.output_cap
    requests = []
    for i in range(group.batch):
        n = 11 + i + 7 * int(group.name.split("-")[1])
        if group.reasoning:
            task = MATH[split][i % len(MATH[split])].format(n=n)
            task += " Show the intermediate calculations, consider edge cases, and check the result independently."
        else:
            task = f"Please {CHAT[split][i % len(CHAT[split])]}. Keep your answer under 40 words."
        prefix = f"Reference text for request {group.name}/{i}. The actual task follows the reference."
        contents = f"{prefix}\n\nPLACEHOLDER\n\nActual task\n{task}"
        head, tail = tokenizer.apply_chat_template(
            [{"role": "user", "content": contents}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=group.reasoning,
        ).split("PLACEHOLDER")
        head_ids = tokenizer.encode(head.rstrip(), add_special_tokens=False) + separator
        tail_ids = separator + tokenizer.encode(tail.lstrip(), add_special_tokens=False)
        needed = group.context - len(head_ids) - len(tail_ids)
        if not 0 <= needed <= len(padding_ids):
            raise ValueError(f"Cannot construct exact context for {group.name}")
        requests.append((head_ids + padding_ids[:needed] + tail_ids, max_output))
    return requests

# (batch, context, reasoning[, mixed]). Mixed cells spread the output caps over a quarter
# to the whole cap, so requests finish at different times and the batch shrinks. With
# mixed == "lengths" the prompt lengths are spread the same way, independently of the caps.
CELLS = (
    (8, 512, False), (32, 2048, False),
    (8, 512, True), (32, 2048, True), (64, 2048, True), (128, 512, True),
    (32, 8192, True), (64, 4096, True), (128, 2048, True),
    # Added for the per-round study: caches that cross 65K-131K tokens while generating.
    (16, 2048, True), (24, 2048, True), (16, 4096, True), (48, 1024, True),
    (32, 2048, True, True), (64, 2048, True, True),
    # Added for the proposal's remaining conditions: batch 1, and prompts of varying lengths.
    (1, 512, False), (1, 2048, True), (1, 8192, True),
    (32, 2048, True, "lengths"), (64, 4096, True, "lengths"), (128, 2048, True, "lengths"),
)
SPLITS = ("dev", "validation", "test", "test")


def first_difference(reference, candidate):
    for offset, (a, b) in enumerate(zip(reference, candidate)):
        if a != b:
            return offset
    return None if len(reference) == len(candidate) else min(len(reference), len(candidate))


def build(tokenizer, group, split, spread):
    """Token IDs and output cap for every request of a group; no tokenizer gives fixture inputs."""
    payload = ([(list(range(1000, 1000 + group.context)), group.output_cap)] * group.batch
               if tokenizer is None else tokenize(tokenizer, group, split))
    if spread:
        payload = [(ids, cap * (1 + i % 4) // 4) for i, (ids, cap) in enumerate(payload)]
    if spread == "lengths" and tokenizer is not None:
        shorter = [tokenize(tokenizer, replace(group, context=group.context * part // 4), split)
                   for part in (1, 2, 3)] + [payload]
        payload = [(shorter[(i // 4) % 4][i][0], cap) for i, (_, cap) in enumerate(payload)]
    return payload
