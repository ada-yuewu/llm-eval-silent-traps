"""Deterministic synthetic tasks. No model results enter the construction."""

import datetime
import hashlib
import json
import random
from pathlib import Path

SEED = 20261219
TASKS = ["arithmetic", "inventory", "schedule"]
PATHS = ["ref_b1_fp32head", "native_b1", "native_b8_orderA", "native_b8_orderB"]


def make(seed=SEED, counts=(96, 80, 80)):
    rng = random.Random(seed)
    seen = set()
    out = []
    for task, n in zip(TASKS, counts, strict=True):
        for j in range(n):
            high = j % 2 == 1
            long = j % 4 >= 2
            while True:
                choose = rng.randint
                if task == "arithmetic":
                    a, b, c, d = choose(11, 99), choose(11, 99), choose(2, 9), choose(1, 99)
                    flag = a % 10 + b % 10 >= 10
                    stem = (
                        f"Add {a} and {b}. Multiply that sum by {c}, "
                        f"then subtract {d}. What integer remains?"
                    )
                    ans = (a + b) * c - d
                    check = sum([a] * c + [b] * c) - d
                elif task == "inventory":
                    a, b, c = choose(4, 24), choose(4, 24), choose(1, 30)
                    d = choose(1, a * b)
                    flag = (a * b + c) % 10 < d % 10
                    stem = (
                        f"A store has {a} boxes with {b} items in each. "
                        f"It receives {c} more items, then ships {d}. "
                        "How many items are left?"
                    )
                    ans = a * b + c - d
                    check = sum([b for _ in range(a)] + [c, -d])
                else:
                    a, b, c, d, f = (
                        choose(5, 90),
                        choose(5, 90),
                        choose(7, 10),
                        choose(5, 90),
                        choose(0, 59),
                    )
                    flag = a + f >= 60
                    stem = (
                        f"A session starts at {c}:{f:02} AM. It runs for {a} minutes, "
                        f"pauses for {d} minutes and resumes "
                        f"for {b} more minutes. At the end, how many "
                        "whole minutes have elapsed since midnight?"
                    )
                    ans = c * 60 + f + a + d + b
                    t = datetime.datetime(2026, 1, 1, c, f) + datetime.timedelta(
                        minutes=a + d + b
                    )
                    check = t.hour * 60 + t.minute
                assert check == ans
                if flag == high and stem not in seen:
                    seen.add(stem)
                    break
            params = dict(a=a, b=b, c=c, d=d)
            if task == "schedule":
                params["m"] = f
            extra = ""
            if long:
                extra = (
                    " ".join(
                        rng.sample(
                            [
                                "A printed copy will be filed in the usual folder.",
                                "The page has a plain border.",
                                "The ledger is kept on the reception desk.",
                                "The office has a window facing the garden.",
                                "There is space for rough notes on the back.",
                                "The calculations will be checked after lunch.",
                                "The sheet has been stamped for review.",
                                "The clerk uses a pencil.",
                            ],
                            choose(1, 7),
                        )
                    )
                    + " "
                )
            prompt = (
                extra + stem + "\nShow two to four brief calculation steps. End with "
                "a separate line in this format:\nFinal Answer: <integer>"
            )
            out.append(
                dict(
                    id=f"{len(out):03}",
                    task=task,
                    difficulty="high" if high else "low",
                    length_band="long" if long else "short",
                    prompt=prompt,
                    gold=ans,
                    params=params,
                )
            )
    return out


def layouts(rows, seed=SEED):
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows.sort(key=lambda z: len(z["ids"]))
    n = len(rows) // 8
    cols = [rows[j * n : (j + 1) * n] for j in range(8)]
    for col in cols:
        rng.shuffle(col)
    left = [[cols[j][g] for j in range(8)] for g in range(n)]
    right = [[cols[j][(g + j + 1) % n] for j in range(8)] for g in range(n)]
    return left, right


def digest(x):
    return hashlib.sha256(
        json.dumps(x, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def material(tok, panel, seed):
    inputs = []
    for item in panel:
        seq = tok.apply_chat_template(
            [dict(role="user", content=item["prompt"])],
            tokenize=True,
            add_generation_prompt=True,
        )
        assert len(seq) <= 320
        inputs.append(dict(id=item["id"], ids=seq))
    left, right = layouts(inputs.copy(), seed)

    def index(z):
        return {
            x["id"]: [
                j,
                g,
                max(len(r["ids"]) for r in row) - len(x["ids"]),
                [r["id"] for r in row if r != x],
            ]
            for g, row in enumerate(z)
            for j, x in enumerate(row)
        }

    a, b = index(left), index(right)
    assert len(a) == len(b) == len(inputs)
    if seed == SEED:
        assert all(a[k][0] == b[k][0] and not set(a[k][-1]) & set(b[k][-1]) for k in a)
        assert sum(a[k][2] != b[k][2] for k in a) > 128
    return dict(inputs=inputs, A=a, B=b, changed=sum(a[k][2] != b[k][2] for k in a))


def freeze(directory, models):
    from transformers import AutoTokenizer

    directory = Path(directory)
    for name, seed, counts in [("panel", SEED, (96, 80, 80)), ("dev", SEED + 1, (8, 4, 4))]:
        p = make(seed, counts)
        with (directory / f"{name}.jsonl").open("w", encoding="utf8") as f:
            for row in p:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        for key, path in models.items():
            tok = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
            m = material(tok, p, seed)
            print(key, name, len(p), m["changed"])
            (directory / f"{name}_{key}.json").write_text(
                json.dumps(m, separators=(",", ":")) + "\n"
            )
    assert {r["prompt"] for r in make()}.isdisjoint(
        r["prompt"] for r in make(SEED + 1, (8, 4, 4))
    )
