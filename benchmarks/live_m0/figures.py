"""Render the measured audit and constructed teaching diagrams with Matplotlib."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

INK = "#132D43"
MUTED = "#435E73"
TEAL = "#00796D"
RUST = "#B44723"
LIGHT = "#D9E4EA"
WASH = "#F2F6F8"
BLUE = "#1F5D9B"
W = 1056

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.hinting": "none",
        "svg.fonttype": "path",
        "svg.hashsalt": "audit-v2",
        "savefig.facecolor": "white",
    }
)


class Page:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 72, h / 72), dpi=120)
        self.tx = self.fig.transFigure
        self.checks = []

    def text(self, x, y, value, size=12, color=INK, bold=False, align="left"):
        self.fig.text(
            x / W,
            1 - y / self.h,
            value,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=align,
            va="center",
            transform=self.tx,
        )

    def line(self, x1, y1, x2, y2, color=LIGHT, lw=1, **kwargs):
        self.fig.add_artist(
            Line2D(
                [x1 / W, x2 / W],
                [1 - y1 / self.h, 1 - y2 / self.h],
                color=color,
                lw=lw,
                transform=self.tx,
                solid_capstyle="butt",
                **kwargs,
            )
        )

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / self.h),
                w / W,
                h / self.h,
                facecolor=color,
                edgecolor="none",
                transform=self.tx,
                zorder=-1,
            )
        )

    def check(self, event):
        renderer = event.renderer
        box = self.fig.bbox
        labels = [
            (t.get_text(), t.get_window_extent(renderer))
            for t in self.fig.findobj(Text)
            if t.get_visible() and t.get_text()
        ]
        assert len(labels) == len(self.fig.texts)
        pad = renderer.points_to_pixels(1.5)
        for name, b in labels:
            assert (
                b.x0 >= pad and b.y0 >= pad and b.x1 <= box.x1 - pad and b.y1 <= box.y1 - pad
            ), ("clipped", name, b, box)
        for (a, b), (c, d) in combinations(labels, 2):
            assert not b.padded(pad).overlaps(d.padded(pad)), ("overlap", a, c)
        self.checks.append(
            dict(
                renderer=type(renderer).__name__,
                labels=len(labels),
                pairs=len(labels) * (len(labels) - 1) // 2,
                overlaps=0,
                clipped=0,
            )
        )

    def save(self, out, stem, title, alt):
        self.fig.canvas.mpl_connect("draw_event", self.check)
        png = out / (stem + ".png")
        svg = out / (stem + ".svg")
        self.fig.savefig(
            png,
            dpi=180,
            metadata={"Title": title, "Description": alt},
            pil_kwargs={"compress_level": 6},
        )
        self.fig.savefig(svg, metadata={"Title": title, "Description": alt, "Date": None})
        assert len(self.checks) >= 2 and len({r["renderer"] for r in self.checks}) >= 2
        assert ElementTree.parse(svg).findtext("{*}title") == title
        image = plt.imread(png)
        assert image.shape[1] >= 2400
        assert all(
            (edge[:, :3] == 1).all()
            for edge in [image[0], image[-1], image[:, 0], image[:, -1]]
        )
        print(stem, image.shape, self.checks)
        plt.close(self.fig)


def drift(data, out):
    p = Page(450)
    title = "Logit drift with unchanged top choices"
    p.text(32, 30, "01    /    LIVE MODEL AUDIT", 11, TEAL, True)
    p.text(32, 64, title, 25, INK, True)
    p.text(
        32,
        94,
        "Each point shows the 99th percentile of the largest absolute logit "
        "change per prompt. Both panels use the same scale.",
        12.5,
        MUTED,
    )
    for x, key in [(32, "L"), (544, "Q")]:
        model = data[key]
        metrics = model["comparisons"]
        p.text(x, 139, model["run"]["model"], 17, INK, True)
        p.line(x, 159, x + 480, 159, INK, 1.2)
        p.text(x, 179, "Comparison", 10.5, MUTED, True)
        p.text(x + 135, 179, "P99 drift", 10.5, MUTED, True)
        p.text(x + 300, 179, "A\u2013D", 10.5, TEAL, True, "right")
        p.text(x + 379, 179, "Full vocab", 10.5, RUST, True, "right")
        p.text(x + 478, 179, "Top-1 match", 10.5, INK, True, "right")
        p.line(x, 194, x + 480, 194)
        for t in [0, 0.5, 1]:
            xx = x + 135 + t * 103
            p.line(xx, 196, xx, 325, LIGHT, 0.8)
            p.text(xx, 338, f"{t:g}", 10, MUTED, False, "center")
        for y, (name, k) in zip(
            [216, 260, 304],
            [
                ("Rectangular KV", "naive_rect_kv"),
                ("Batch 8 vs 1", "native_8_vs_1"),
                ("Full-shape KV", "exact_fullshape_kv"),
            ],
            strict=True,
        ):
            m = metrics[k]
            p.text(x, y, name, 12, INK, True)
            for field, dy, col, mark, offset in [
                ("max4", -5, TEAL, "o", 300),
                ("max_vocab", 5, RUST, "D", 379),
            ]:
                v = m[field]["p99"]
                assert 0 <= v <= 1
                start = x + 135
                p.line(start, y + dy, start + 103 * v, y + dy, col, 2.2)
                p.line(
                    start + 103 * v,
                    y + dy,
                    start + 103 * v,
                    y + dy,
                    col,
                    0,
                    marker=mark,
                    markersize=5.4,
                    markeredgewidth=0,
                    markevery=[0],
                )
                p.text(x + offset, y, f"{v:.4f}", 12, col, True, "right")
            p.text(x + 478, y, f"{m['agreement']} / 256", 12, INK, True, "right")
            p.line(x, y + 22, x + 480, y + 22, LIGHT, 0.8)
    p.rect(32, 365, 992, 59, WASH)
    p.text(
        48,
        383,
        "Cache paths use the uncached batch-1 FP32 head as reference. Batch "
        "comparisons keep the native BF16 head.",
        11.5,
        INK,
    )
    p.text(
        48,
        406,
        "The full-shape path matched every vocabulary logit bit for bit on all "
        "256 prompts for each model.",
        11.5,
        INK,
        True,
    )
    p.save(
        out,
        "fig_live_m0_drift",
        title,
        "Top-1 agreement was complete. Rectangular cache drift was larger for "
        "Qwen. Its batch drift was visible only outside the four choices.",
    )


def traps(data, out):
    p = Page(556)
    title = "What the answer list can hide"
    p.text(32, 30, "02    /    READOUT AND INTERVENTION AUDITS", 11, TEAL, True)
    p.text(32, 64, title, 25, INK, True)
    p.text(
        32,
        94,
        "Observed on 256 library lookups per model. A restricted scorer can only "
        "choose A, B, C or D.",
        12.5,
        MUTED,
    )
    p.line(32, 117, 1024, 117, INK, 1.2)
    p.text(32, 143, "Model", 11, MUTED, True)
    for x, a, b in [
        (352, "A\u2013D only", "off-list rate"),
        (542, "Full vocabulary", "FP32 off-list rate"),
        (725, "Native BF16", "top A\u2013D tie rate"),
        (920, "Full vocabulary", "FP32 correct"),
    ]:
        p.text(x, 135, a, 11, INK, True, "center")
        p.text(x, 152, b, 10.5, MUTED, False, "center")
    p.line(32, 167, 1024, 167)
    for key, y in (("L", 187), ("Q", 225)):
        model = data[key]
        reads = model["readouts"]
        p.text(32, y, model["run"]["model"], 12, INK, True)
        p.text(352, y, "0% by design", 12, MUTED, False, "center")
        p.text(
            542,
            y,
            f"{reads['gold']['offlist_rate']:.1%}  ({reads['gold']['offlist']}/256)",
            12,
            TEAL,
            True,
            "center",
        )
        p.text(
            725,
            y,
            f"{reads['batch_1']['option_tie_rate']:.1%}  "
            f"({reads['batch_1']['option_tie']}/256)",
            12,
            TEAL,
            True,
            "center",
        )
        p.text(920, y, f"{reads['gold']['full_correct']} / 256", 12, INK, True, "center")
        p.line(32, y + 19, 1024, y + 19)
    p.text(
        32,
        269,
        "No top-1 token changed after FP32 re-projection. Off-list winners and "
        "ties remain possible on other prompts.",
        11.5,
        MUTED,
    )
    p.text(
        32, 311, "CONSTRUCTED EXAMPLES    /    SEPARATE FROM THE MODEL RUNS", 10.5, BLUE, True
    )
    p.rect(32, 331, 485, 197, WASH)
    p.rect(539, 331, 485, 197, WASH)
    p.text(50, 356, "Phantom fix", 16, INK, True)
    p.text(50, 381, "Of 10 swapped items, only one becomes correct.", 11.5, MUTED)
    for j, col in enumerate([TEAL] + [RUST] * 8 + [INK]):
        p.rect(50 + j * 45, 402, 41, 15, col)
    for x, col, text in [
        (50, TEAL, "1 recovered"),
        (197, RUST, "8 collapsed"),
        (351, INK, "1 residual"),
    ]:
        p.text(x, 436, text, 11, col, True)
    p.text(50, 473, "One new swap elsewhere leaves 2 across the panel.", 11.3, INK)
    p.text(50, 501, "80% fewer swaps, 10% genuine recovery", 12.5, INK, True)
    p.text(557, 356, "GQA interference", 16, INK, True)
    p.text(557, 381, "Target adds 2 logits. The complement adds 1.", 11.5, MUTED)
    for y, text, w, num in [
        (411, "Additive prediction", 216, "+3"),
        (440, "Observed joint", 72, "+1"),
    ]:
        p.text(557, y, text, 11, INK, True)
        p.rect(710, y - 6, w, 12, BLUE if w == 216 else TEAL)
        p.text(723 + w, y, num, 11, INK, True)
    p.text(557, 473, "Adding the target to the complement gains 0 logits.", 11.3, INK)
    p.text(557, 501, "Interaction = 1 \u2212 (2 + 1) = \u22122 logits", 12.5, INK, True)
    p.save(
        out,
        "fig_readout_and_traps",
        title,
        "Both models had zero off-list winners and zero native candidate ties. "
        "Constructed examples separate error substitution from recovery and joint "
        "effects from additive predictions.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    models = json.loads(args.summary.read_text())["models"]
    args.out.mkdir(exist_ok=True, parents=True)
    assert all(
        m["comparisons"]["exact_fullshape_kv"]["same_bits"] == 256
        and m["comparisons"]["native_1_vs_gold"]["flip"] == 0
        for m in models.values()
    )
    drift(models, args.out)
    traps(models, args.out)


if __name__ == "__main__":
    main()
