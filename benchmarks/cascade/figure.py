"""Generate the paired trajectory figure from public aggregate counts."""

import itertools
import json
from pathlib import Path


def figure(data, output):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    report = json.loads(Path(data).read_text())["comparisons"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#173448",
            "xtick.color": "#435766",
            "ytick.color": "#435766",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bdc9cd",
            "axes.titleweight": "bold",
            "axes.titlecolor": "#173448",
            "svg.hashsalt": "cascade-040",
        }
    )
    fig, axes = plt.subplots(
        2, 3, figsize=(16, 9), dpi=130, gridspec_kw={"width_ratios": [1.15, 1.1, 1]}
    )
    fig.subplots_adjust(left=0.11, right=0.975, top=0.79, bottom=0.17, wspace=0.52, hspace=0.55)
    fig.text(0.035, 0.925, "When do greedy paths diverge?", fontsize=24, weight="bold")
    fig.text(
        0.035,
        0.868,
        "256 tasks per model    /    BF16 backbone    /    160-token limit"
        "    /    token positions begin at zero",
        fontsize=13,
        color="#456275",
    )
    titles = [
        "First divergence · cumulative",
        "Outcomes after divergence",
        "Changes in correctness",
    ]
    for i, x in enumerate(axes[0]):
        x.set_title(titles[i], pad=18, fontsize=13, loc="left")
    labels = ["Head", "Batch", "Mates"]
    palette = ["#20466b", "#047d75", "#d46239"]
    for i, model in enumerate("LQ"):
        rows = [r for r in report if r["model"] == model]
        assert len(rows) == 6
        use = [rows[k] for k in [0, 3, 5]]
        ax, b, c = axes[i]
        ax.set_ylabel(["Llama · 8B", "Qwen · 7B"][i], fontweight="bold", labelpad=14)
        for j, r in enumerate(use):
            vals = list(
                itertools.accumulate(
                    [100 * r["t_hist"].get(str(t), 0) / r["n"] for t in range(160)]
                )
            )
            ax.step(range(160), vals, where="post", color=palette[j], lw=2.4, label=labels[j])
            left = 0
            for name, val, color in [
                ("Same", r["same_final_n"], "#047d75"),
                ("Changed", r["flip_n"], "#d46239"),
                ("Unparsed", r["div_n"] - r["div_both_valid_n"], "#b5c2c9"),
            ]:
                b.barh(
                    j,
                    val / 2.56,
                    left=left,
                    height=0.46,
                    color=color,
                    label=name if j == 0 else None,
                )
                left += val / 2.56
            c.barh(
                j,
                -r["rw"] / 2.56,
                color="#c64c43",
                height=0.44,
                label="Loss" if j == 0 else None,
            )
            c.barh(
                j,
                r["wr"] / 2.56,
                color="#247e74",
                height=0.44,
                label="Gain" if j == 0 else None,
            )
            c.scatter(
                100 * r["delta_acc"],
                j,
                marker="D",
                c="#132c48",
                s=34,
                zorder=5,
                label="Net" if j == 0 else None,
            )
        ax.set_xlim(0, 160)
        ax.set_xticks([0, 40, 80, 120, 160])
        ax.set_ylim(0, max(5, 1.15 * max(x["div_n"] / 2.56 for x in use)))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=0.2)
        for x in [b, c]:
            x.set_yticks(range(3), labels)
            x.invert_yaxis()
            x.set_axisbelow(True)
            x.grid(axis="x", alpha=0.2)
            x.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        b.set_xlim(0, 100)
        b.set_xticks([0, 25, 50, 75, 100])
        lim = max(2, max(max(r["rw"], r["wr"]) for r in use) // 2 + 1)
        c.set_xticks([-lim, 0, lim])
        c.set_xlim(-lim * 1.08, lim * 1.08)
        c.axvline(0, color="#95a7aa", lw=0.7)
        if i == 1:
            for x in [ax, b, c]:
                x.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.18),
                    ncol=3,
                    fontsize=9,
                    handlelength=1.3,
                    frameon=False,
                    columnspacing=1.1,
                )
    fig.text(
        0.035,
        0.029,
        "Head: FP32 to native at b1     ·     Batch: native b1 to b8-A"
        "     ·     Mates: b8-A to b8-B     ·     Bars use all 256 tasks as denominator.",
        fontsize=10,
    )
    fig.canvas.draw()
    boxes = []
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        rect = text.get_window_extent(fig.canvas.get_renderer())
        if rect.width == 0 or rect.height == 0:
            continue
        assert (
            0 <= rect.x0 <= rect.x1 <= fig.bbox.width
            and 0 <= rect.y0 <= rect.y1 <= fig.bbox.height
        )
        for old, label in boxes:
            assert not rect.overlaps(old), (text.get_text(), label)
        boxes.append((rect, text.get_text()))
    for ext in ("png", "svg"):
        fig.savefig(
            output / f"fig_cot_cascade_drift.{ext}",
            dpi=210,
            metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"},
        )
    plt.close(fig)
    return len(boxes)


if __name__ == "__main__":
    import sys

    print(figure(sys.argv[1], sys.argv[2]))
