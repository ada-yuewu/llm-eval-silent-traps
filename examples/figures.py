"""Generate accessible SVG charts from the same objects used for the numeric report."""

from html import escape

from silent_traps import DirectionAudit, HistoryAudit, ReadoutAudit

INK = "#132d40"
TEAL = "#006c63"
PALE = "#cbe9e4"
RUST = "#aa401f"
MUTED = "#425d6b"
LINE = "#cbd9dc"


class Chart:
    def __init__(self, title: str, subtitle: str, height: int) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" '
            f'width="1000" height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(subtitle)}</desc>',
            '<rect width="100%" height="100%" fill="#fbfcfa"/>',
            '<g font-family="DejaVu Sans, sans-serif">',
        ]
        self.text(34, 38, "MEASURED   /   PAIRED EVALUATION", 14, TEAL, bold=True)
        self.text(34, 81, title, 28, bold=True)
        self.text(34, 114, subtitle, 17, MUTED)

    def text(
        self,
        x: float,
        y: float,
        label: str,
        size: int = 16,
        color: str = INK,
        *,
        anchor: str = "start",
        bold: bool = False,
    ) -> None:
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
            f"{escape(label)}</text>"
        )

    def line(
        self, x: float, y: float, end: float, bottom: float, color: str = LINE, width: int = 1
    ) -> None:
        self.parts.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, color: str) -> None:
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>'
        )

    def dot(self, x: float, y: float, radius: float, color: str) -> None:
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{color}"/>'
        )

    def render(self) -> str:
        return "\n".join([*self.parts, "</g>", "</svg>", ""])


def directions(data: DirectionAudit) -> str:
    chart = Chart(
        "Both prompts move toward the ordinary answer",
        "Mean change in the ordinary answer's logit margin with the trained prefix.",
        406,
    )
    zero = 575
    scale = 26
    for tick in range(-12, 13, 4):
        x = zero + scale * tick
        chart.line(x, 146, x, 262, INK if tick == 0 else LINE)
        chart.text(x, 284, str(tick), 14, MUTED, anchor="middle")
    for y, name, expected, value, color in [
        (174, "Ordinary", "Expected positive", data.positive_mean, TEAL),
        (235, "Exception", "Expected negative", data.negative_mean, RUST),
    ]:
        end = zero + value * scale
        chart.text(34, y, name, 19, bold=True)
        chart.text(34, y + 21, expected, 15, MUTED)
        chart.rect(min(zero, end), y - 12, abs(end - zero), 25, color)
        chart.text(960, y + 6, f"{value:+.2f}", 19, color, anchor="end", bold=True)
    chart.line(34, 306, 966, 306)
    chart.text(34, 348, f"{data.positive_gains} / {data.pairs}", 26, TEAL, bold=True)
    chart.text(34, 378, "Ordinary target margins improved", 17)
    chart.text(510, 348, f"{data.both_directions} / {data.pairs}", 26, RUST, bold=True)
    chart.text(510, 378, "Both target margins improved in the same pair", 17)
    return chart.render()


def readouts(data: ReadoutAudit) -> str:
    chart = Chart(
        "Every changed winner came from a tied row",
        f"{data.rows:,} paired projections of a fixed hidden state per row. "
        "Exact ties go to the lowest token ID.",
        357,
    )
    if data.winner_changes != data.changes_on_native_ties or data.reference_ties:
        raise ValueError("this exhibit requires the measured tie pattern")
    segments = [
        (data.rows - data.native_ties, INK, "Unique, unchanged", "white"),
        (data.native_ties - data.winner_changes, PALE, "Tied, unchanged", INK),
        (data.winner_changes, RUST, "Tied, changed", "white"),
    ]
    x = 34.0
    for rows, color, label, foreground in segments:
        w = 932 * rows / data.rows
        chart.rect(x, 149, w, 89, color)
        center = x + w / 2
        chart.text(center, 185, f"{rows:,}", 23, foreground, anchor="middle", bold=True)
        chart.text(center, 215, label, 15, foreground, anchor="middle")
        x += w
    chart.text(34, 277, "BF16 top ties", 16, MUTED)
    chart.text(34, 314, f"{data.native_ties:,} / {data.rows:,}", 23, INK, bold=True)
    chart.text(355, 277, "FP32 top ties", 16, MUTED)
    chart.text(355, 314, f"{data.reference_ties:,} / {data.rows:,}", 23, INK, bold=True)
    chart.text(654, 277, "Observed winner changes", 16, MUTED)
    chart.text(654, 314, f"{data.winner_changes:,} / {data.rows:,}", 23, RUST, bold=True)
    return chart.render()


def intervals(first: HistoryAudit, last: HistoryAudit) -> str:
    chart = Chart(
        "Resampling histories changes the uncertainty",
        f"Mean margin interaction in logits. Each of {first.histories} histories answers "
        f"the same {first.items_per_history} items in each order.",
        504,
    )

    def x(value: float) -> float:
        return 265 + 22 * (value + 8)

    for tick in range(-8, 13, 2):
        chart.line(x(tick), 151, x(tick), 402, INK if tick == 0 else LINE)
        chart.text(x(tick), 430, str(tick), 14, MUTED, anchor="middle")
    chart.text(966, 151, "95% interval", 15, MUTED, anchor="end")
    for y, label, data in [(180, "First", first), (320, "Last", last)]:
        chart.text(34, y + 6, label, 18, bold=True)
        for j, (name, bounds, color) in enumerate(
            [("Rows", data.row_interval, MUTED), ("Histories", data.history_interval, TEAL)]
        ):
            cy = y + 38 * j
            lo, hi = bounds
            chart.text(121, cy + 5, name, 16, color, bold=(j == 1))
            chart.line(x(lo), cy, x(hi), cy, color, 4)
            for end in (lo, hi):
                chart.line(x(end), cy - 7, x(end), cy + 7, color, 2)
            chart.dot(x(data.estimate), cy, 7, color)
            chart.text(966, cy + 5, f"[{lo:+.2f}, {hi:+.2f}]", 17, color, anchor="end")
        chart.text(121, y + 81, "Each history", 15, RUST)
        for i, effect in enumerate(sorted(x for _, x in data.history_means)):
            chart.dot(x(effect), y + 75 + (5 if i % 2 else -5), 4.5, RUST)
    chart.line(34, 451, 966, 451)
    chart.text(
        34,
        483,
        f"First and last refer to the routing record's position. "
        f"Percentile bootstrap with {first.draws:,} draws.",
        16,
        MUTED,
    )
    return chart.render()
