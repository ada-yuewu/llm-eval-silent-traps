"""Deterministic public library lookup panel. No external datasets."""

from collections import Counter
from hashlib import sha256
from random import Random

SEED = 20261212
COUNT = 256
LETTERS = "ABCD"
CITIES = [
    "Rome",
    "Paris",
    "London",
    "Berlin",
    "Tokyo",
    "Boston",
    "Denver",
    "Miami",
    "Dallas",
    "Austin",
    "Madrid",
    "Chicago",
    "Seattle",
    "Milan",
    "Dublin",
    "Sydney",
    "Vienna",
    "Lisbon",
    "Toronto",
    "Cairo",
]
COLORS = [
    "red",
    "blue",
    "black",
    "green",
    "white",
    "brown",
    "orange",
    "yellow",
    "purple",
    "pink",
    "gray",
    "gold",
    "silver",
]


def generate():
    rng = Random(SEED)
    targets = list(LETTERS) * (COUNT // 4)
    rng.shuffle(targets)
    for i, gold in enumerate(targets):
        cities = rng.sample(CITIES, len(CITIES))
        books = {city: rng.choice(COLORS) for city in cities}
        city = rng.choice(cities)
        answer = books[city]
        others = sorted(set(books.values()) - {answer})
        choices = rng.sample(others, 3)
        choices.insert(LETTERS.index(gold), answer)
        context = "".join(
            f"The travel guide to {c} has a {color} cover.\n" for c, color in books.items()
        )
        question = (
            f"According to the list, what color is the cover of the travel guide to {city}?\n"
            + "\n".join(f"{k}. {c}" for k, c in zip(LETTERS, choices, strict=True))
            + "\n\nReply with just the correct letter (A, B, C, or D)."
        )
        assert choices[LETTERS.index(gold)] == books[city] and len(set(choices)) == 4
        yield i, context, question, gold


def panel(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    tokens = [encode(c) for c in LETTERS]
    assert all(len(x) == 1 for x in tokens) and len({x[0] for x in tokens}) == 4
    rows = []
    for i, context, question, gold in generate():
        messages = [
            {
                "role": "system",
                "content": "Answer the question using only the library list.",
            },
            {"role": "user", "content": context + question},
        ]
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        assert rendered.count(question) == 1
        before = rendered[: rendered.index(question)]
        prefix = encode(before)
        ids = encode(rendered)
        assert ids == prefix + encode(rendered[len(before) :])
        assert ids == tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        rows.append(
            dict(
                item=i,
                sha256=sha256(rendered.encode()).hexdigest(),
                gold=gold,
                split=len(prefix),
                ids=ids,
            )
        )
    assert len({r["sha256"] for r in rows}) == len(rows) == COUNT
    assert Counter(r["gold"] for r in rows) == {c: COUNT // 4 for c in LETTERS}
    sizes = Counter((r["split"], len(r["ids"]) - r["split"]) for r in rows)
    print("Panel lengths (prefix, suffix)", sizes, flush=True)
    assert len(sizes) == 1
    return rows, [x[0] for x in tokens]
