"""Guarded single-device greedy collection. The caller provides the thermal gate."""

import hashlib
import json
from pathlib import Path

from .prompts import PATHS, digest


def groups(directory, part, model_id, path):
    base = Path(directory)
    source = json.loads((base / f"{part}_{model_id}.json").read_text())
    items = [json.loads(s) for s in (base / f"{part}.jsonl").read_text().splitlines()]
    table = {r["id"]: r for r in items}
    rows = [(table[t["id"]], t["ids"]) for t in source["inputs"]]
    if path in PATHS[:2]:
        return [[r] for r in rows]
    matrix = source[path[-1]]
    ordered = sorted(rows, key=lambda r: matrix[r[0]["id"]][1::-1])
    return [ordered[j : j + 8] for j in range(0, len(rows), 8)]


def batch(model, tok, key, path, g, group, gate, head32=None, dev=False):
    import torch

    stop = (128001, 128009) if key == "L" else (151645, 151643)
    pad = stop[-1]
    lens = [len(r[1]) for r in group]
    w = max(lens)
    n = len(group)
    mask = (
        torch.arange(w, device="cuda")[None, :]
        >= w - torch.tensor(lens, device="cuda")[:, None]
    ).long()
    inputs = torch.tensor([[pad] * (w - len(seq)) + seq for _, seq in group], device="cuda")
    for j, (_, seq) in enumerate(group):
        assert inputs[j][mask[j].bool()].tolist() == seq
    generated = [[] for _ in group]
    gaps = [[] for _ in group]
    live = [True] * n
    cache = None
    check = hashlib.sha256()
    hidden = None
    for t in range(24 if dev else 160):
        gate()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)[:, -inputs.size(1) :]
        start = mask.size(1) - inputs.size(1)
        out = model.model(
            input_ids=inputs,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            cache_position=torch.arange(start, mask.size(1), device="cuda"),
            use_cache=True,
        )
        h = out.last_hidden_state[:, -1, :].contiguous()
        cache = out.past_key_values
        if t == 0 and dev:
            hidden = hashlib.sha256(h.view(torch.uint8).cpu().numpy()).hexdigest()
        if path == PATHS[0]:
            assert head32 is not None and n == 1
            z = torch.nn.functional.linear(h.float(), head32)
        else:
            z = model.lm_head(h)
            assert z.dtype == torch.bfloat16
            z = z.float()
        if dev:
            check.update(z.contiguous().cpu().numpy())
        assert torch.isfinite(z).all()
        win = z.argmax(-1)
        score = z.topk(2, dim=1).values
        for i, (a, b) in enumerate(
            zip(win.tolist(), (score[:, 0] - score[:, 1]).tolist(), strict=True)
        ):
            if live[i]:
                generated[i].append(a)
                gaps[i].append(b)
                live[i] = a not in stop
        if not any(live):
            break
        valid = torch.tensor(live, device="cuda")[:, None]
        mask = torch.cat((mask, valid.long()), dim=1)
        inputs = torch.where(valid, win[:, None], pad)
    rows = []
    for i, (item, seq) in enumerate(group):
        y = generated[i]
        text = tok.decode(
            y[:-1] if y[-1] in stop else y,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        rows.append(
            dict(
                schema=1,
                model=key,
                id=item["id"],
                path=path,
                gold=item["gold"],
                prompt_sha256=hashlib.sha256(item["prompt"].encode()).hexdigest(),
                input_ids_sha256=digest(seq),
                batch=n,
                group=g,
                slot=i,
                mates=[u["id"] for u, _ in group if u != item],
                prompt_len=len(seq),
                pad_left=w - len(seq),
                ids=y,
                margins=gaps[i],
                stop="eos" if y[-1] in stop else "limit",
                text=text,
            )
        )
    return rows, check.hexdigest(), hidden
