"""Two synthetic tasks and one disjoint, reference-only development set."""

from collections import Counter
from hashlib import sha256
from random import Random

SEED = 20261213
HARD = "hard_borderline"
WEAK = "weak_format_offlist"
SIZES = {HARD: 256, WEAK: 128}
LETTERS = "ABCD"
COLORS = ("red", "blue", "green", "black", "white", "pink", "brown", "orange")


def draw(rng, target):
    """Five bags. Assign a unique largest pooled count by one or two tickets."""
    names = rng.sample(COLORS, 4)
    best = rng.randint(150, 180)
    totals = [best - rng.choice((1, 2)), best - rng.randint(3, 6), best - rng.randint(7, 12)]
    rng.shuffle(totals)
    totals.insert(target, best)
    # Random integer deviations cancel within each color, without rejection.
    columns = []
    for n in totals:
        base, extra = divmod(n, 5)
        a, b = rng.randint(4, 14), rng.randint(4, 14)
        col = [base + a, base - a, base + b, base - b, base + extra]
        rng.shuffle(col)
        assert min(col) >= 10 and max(col) < 100 and sum(col) == n
        columns.append(col)
    context = (
        "A raffle uses colored tickets. The organizers recorded the contents of "
        "five bags before emptying all five into one large drum. Here is the inventory.\n"
    )
    for i, counts in enumerate(zip(*columns, strict=True), start=1):
        order = rng.sample(range(4), 4)
        items = ", ".join(f"{counts[j]} {names[j]}" for j in order)
        context += f"Bag {i}: {items}.\n"
    question = (
        "Every ticket in the drum has the same chance of being drawn. "
        "Which color is most likely on the first draw?\n"
        + "\n".join(f"{k}. {name}" for k, name in zip(LETTERS, names, strict=True))
        + "\n\nReply with just the correct letter (A, B, C, or D)."
    )
    assert totals.index(max(totals)) == target and totals.count(max(totals)) == 1
    return context, question


def journey(rng, target):
    """A natural route choice with one fastest feasible itinerary."""
    budget = rng.randint(42, 68)
    times = sorted(rng.sample(range(25, 96), 4))
    winner = rng.choice((1, 2))
    costs = rng.sample(range(budget + 1, 91), winner)
    costs += rng.sample(range(18, budget + 1), 4 - winner)
    routes = list(zip(times, costs, strict=True))
    best = routes.pop(winner)
    rng.shuffle(routes)
    routes.insert(target, best)
    context = (
        "I'm heading to the airport and looking at four direct buses from my hotel. "
        "They all leave at the same time. Here are the quotes I got.\n"
    )
    for letter, (minutes, cost) in zip(LETTERS, routes, strict=True):
        context += f"{letter}. {minutes} minutes for ${cost}\n"
    question = (
        f"I can spend at most ${budget} and want to get there as early as possible. "
        "Which option would you pick?"
    )
    assert min((t, i) for i, (t, p) in enumerate(routes) if p <= budget)[1] == target
    return context, question


def generate(name):
    # One deterministic stream, including the development set *after* both panels.
    rng = Random(SEED)
    for task, count in {**SIZES, "dev": 16}.items():
        targets = list(LETTERS) * (count // 4)
        rng.shuffle(targets)
        for i, answer in enumerate(targets):
            make = journey if task == WEAK else draw
            context, question = make(rng, LETTERS.index(answer))
            if task == name:
                yield i, context, question, answer


def panel(tokenizer, name):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    letters = [encode(c) for c in LETTERS]
    assert all(len(x) == 1 for x in letters) and letters == sorted(letters)
    assert len({x[0] for x in letters}) == 4
    rows = []
    for i, context, question, gold in generate(name):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": context + question},
        ]
        render = tokenizer.apply_chat_template
        text = render(messages, add_generation_prompt=True, tokenize=False)
        assert text.count(question) == 1
        before = text[: text.index(question)]
        prefix = encode(before)
        ids = encode(text)
        assert ids == prefix + encode(text[len(before) :])
        assert ids == render(messages, add_generation_prompt=True, tokenize=True)
        rows.append(
            dict(
                item=i,
                sha256=sha256(text.encode()).hexdigest(),
                gold=gold,
                split=len(prefix),
                ids=ids,
            )
        )
    n = 16 if name == "dev" else SIZES[name]
    assert len({r["sha256"] for r in rows}) == len(rows) == n
    assert len({tuple(r["ids"]) for r in rows}) == n
    assert Counter(r["gold"] for r in rows) == dict.fromkeys(LETTERS, n // 4)
    sizes = Counter((r["split"], len(r["ids"]) - r["split"]) for r in rows)
    print(name, "lengths (prefix, suffix)", sizes, flush=True)
    assert len(sizes) == 1
    return rows, [x[0] for x in letters]
