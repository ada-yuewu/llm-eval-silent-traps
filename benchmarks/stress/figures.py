"""Render and check the two stress panels on the original audit page grid."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.text import Text

from ..live_m0.figures import INK, LIGHT, MUTED, RUST, TEAL, WASH, Page
from .prompts import HARD, WEAK


class CheckedPage(Page):
    """Also check labels against plot marks and rules on both renderers."""

    def check(self, event):
        super().check(event)
        r = event.renderer
        text = [t.get_window_extent(r) for t in self.fig.findobj(Text) if t.get_text()]
        marks = self.fig.findobj(Line2D)
        box = self.fig.bbox
        for m in marks:
            b = m.get_window_extent(r).padded(r.points_to_pixels(m.get_linewidth() / 2))
            assert b.x0 > 0 and b.y0 > 0 and b.x1 < box.x1 and b.y1 < box.y1
            assert not any(b.overlaps(t) for t in text)
        self.checks[-1].update(marks=len(marks), text_mark_pairs=len(marks) * len(text))

    def dot(self, x, y, color, style="o"):
        self.line(
            x, y, x, y, color, 0, marker=style, markersize=7, markeredgewidth=0, markevery=[0]
        )


def pct(x):
    return f"{x:.3%}" if x >= 0.001 else f"{x:.9%}"


def render(data, out):
    p = CheckedPage(660)
    llama, qwen = (data[k]["panels"][HARD] for k in ("L", "Q"))
    rect = llama["comparisons"]["naive_rect_kv"]
    assert llama["readouts"]["gold"]["full_ties"] == 0
    tied = rect["full_flips"] - rect["full_strict_flips"]
    l_unique, q_unique = (
        model["comparisons"]["batch_8"]["full_strict_flips"] for model in (llama, qwen)
    )
    title = "When does the winning token change?"
    p.text(32, 29, "03    /    LIVE MODEL AUDIT", 11, TEAL, True)
    p.text(32, 62, title, 25, INK, True)
    p.text(
        32,
        92,
        f"{tied} of {rect['full_flips']} Llama flips with rectangular replay ended in ties. "
        f"Batch 8 changed unique winners on {l_unique} Llama and {q_unique} Qwen prompts "
        "without ties.",
        12.5,
        MUTED,
    )
    p.text(32, 132, "A", 17, TEAL, True)
    p.text(58, 132, "Close raffle totals", 17, INK, True)
    p.text(1024, 132, "256 prompts per model", 12, MUTED, False, "right")
    p.line(32, 151, 505, 151, INK, 1.2)
    p.line(537, 151, 1024, 151, INK, 1.2)
    p.text(32, 173, "Reference gap", 11, INK, True)
    p.text(32, 190, "logits", 10.5, MUTED)
    p.text(537, 173, "Inference path", 11, INK, True)
    p.text(537, 190, "vs. reference", 10.5, MUTED)
    p.line(32, 205, 505, 205)
    p.line(537, 205, 1024, 205)
    entries = (
        ("Rectangular KV", "naive_rect_kv"),
        ("Native batch 8", "batch_8"),
        ("Full-shape KV", "exact_fullshape_kv"),
    )
    for i, label in enumerate(("< 0.25", "0.25 to < 0.5", "0.5 to < 1", "≥ 1")):
        p.text(32, 224 + i * 29, label, 11.5, INK, True)
    for i, (label, _) in enumerate(entries):
        p.text(537, 229 + i * 39, label, 12, INK, True)
        p.line(537, 248 + i * 39, 1024, 248 + i * 39)
    for key, start, mid in (("L", 144, 755), ("Q", 335, 940)):
        block = data[key]
        hard = block["panels"][HARD]
        comp = hard["comparisons"]
        bands = comp["batch_8"]["by_margin"]
        assert sum(b["n"] for b in bands.values()) == 256
        p.text(start, 173, block["run"]["model"], 11.4, INK, True)
        p.text(start, 190, "Prompt count", 10.5, MUTED)
        for i, b in enumerate(bands.values()):
            y = 224 + i * 29
            p.line(start, y, start + 125, y, LIGHT, 7)
            p.line(start, y, start + 125 * b["n"] / 256, y, TEAL, 7)
            p.text(start + 166, y, str(b["n"]), 12, TEAL, True, "right")
        p.text(mid, 173, "Llama" if key == "L" else "Qwen", 12, INK, True, "center")
        p.text(mid - 12, 190, "P99 drift", 10.5, RUST, True, "right")
        p.text(mid + 75, 190, "Flips", 10.5, INK, True, "right")
        for i, (_, path) in enumerate(entries):
            m = comp[path]
            assert m["reference"] == "gold" and m["n"] == 256
            y = 229 + i * 39
            p.text(mid - 12, y, f"{m['max_vocab']['p99']:.4f}", 12, RUST, True, "right")
            p.text(mid + 75, y, f"{m['full_flips']} / 256", 12, INK, True, "right")
    p.line(32, 326, 505, 326)
    p.text(
        32,
        348,
        "The gap separates the two highest reference logits. "
        "Drift is the largest absolute logit change across the vocabulary on each prompt.",
        11.5,
        MUTED,
    )
    p.text(
        32,
        370,
        "The reference uses an uncached batch of one with an FP32 head. "
        "A flip changes the first token. The lowest token ID wins ties.",
        11.5,
        MUTED,
    )
    p.text(32, 414, "B", 17, TEAL, True)
    p.text(58, 414, "Bus choices without a letter-only instruction", 17, INK, True)
    p.text(1024, 414, "128 prompts per model", 12, MUTED, False, "right")
    p.line(32, 434, 1024, 434, INK, 1.2)
    for x, label in (
        (32, "Model"),
        (208, "Off-list winners"),
        (395, "Median A\u2013D mass on a log scale"),
    ):
        p.text(x, 456, label, 11, INK, True)
    for x, label, color in (
        (768, "Median", TEAL),
        (905, "95th percentile", INK),
        (1024, "A\u2013D only", RUST),
    ):
        p.text(x, 456, label, 11, color, True, "right")
    p.line(32, 471, 1024, 471)
    for i, tick in enumerate(("10⁻⁷%", "10⁻⁴%", "0.1%", "100%")):
        x = 400 + 77 * i
        p.line(x, 477, x, 550, LIGHT, 0.8)
        p.text(x, 563, tick, 10, MUTED, False, "center")
    for key, y in (("L", 493), ("Q", 534)):
        block = data[key]
        g = block["panels"][WEAK]["readouts"]["gold"]
        assert g["n"] == 128
        p.text(32, y, block["run"]["model"], 12, INK, True)
        p.text(
            208, y, f"{g['offlist']} / 128  ({g['metrics']['offlist_rate']:.0%})", 12, INK, True
        )
        v = g["mass"]["median"]
        assert 1e-9 <= v <= 1
        x = 400 + 77 * (math.log10(v) + 9) / 3
        p.line(x, y, 631, y, MUTED, 1.5)
        p.dot(x, y, TEAL)
        p.dot(631, y, RUST, "D")
        p.text(768, y, pct(v), 12, TEAL, True, "right")
        p.text(905, y, pct(g["mass"]["p95"]), 12, INK, True, "right")
        p.text(1024, y, "100%", 12, RUST, True, "right")
    p.rect(32, 587, 992, 50, WASH)
    p.text(
        48,
        603,
        "The full vocabulary can favor an opening word. "
        "Restricting the softmax assigns all probability to A\u2013D by construction.",
        11.7,
        INK,
        True,
    )
    p.text(
        48,
        622,
        "An off-list first token alone cannot tell us whether a complete answer "
        "would recommend the right bus.",
        11.5,
        INK,
    )
    p.save(
        out,
        "fig_borderline_and_offlist",
        title,
        "Reference gaps, full-vocabulary drift and first-token changes on the raffle task. "
        "On the bus task, compare actual letter probability with the mass after restricting "
        "the answer set.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    render(json.loads(args.summary.read_text())["models"], args.out)


if __name__ == "__main__":
    main()
