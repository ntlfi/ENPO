"""Summarize the released checkpoints without training or contacting a judge."""
import argparse
import base64
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "benchmarks.csv"
LLAMA, QWEN = "Llama-3-8B-Instruct", "Qwen3-8B"
LEARNER, EXPLORER = "DENPO learner", "DENPO explorer"
GRID = ("7.5e-3", "3.75e-3", "1.875e-3", "9.375e-4")
MATCHED = GRID[-1]
METHODS = (LEARNER, "INPO", "ONPO")
METRICS = ("ae2_mini_lc", "mt_bench", "arena_hard")


def read_results(path=DATA):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in ("model", "method", "inverse_step", "run", "iteration"))
        if key in seen:
            raise ValueError(f"Duplicate checkpoint {key}")
        seen.add(key)
        for metric in (*METRICS, "ae2_turbo_lc"):
            value = row[metric]
            if value and not 0 <= float(value) <= (10 if metric == "mt_bench" else 100):
                raise ValueError(f"Invalid {metric} for {key}")
    return rows


def scores(rows, method, metric="ae2_mini_lc", *, model=LLAMA, step=MATCHED, iteration=3):
    """Return the mean and sample SD. Single observations have no SD."""
    if method == "Base":
        iteration = 0
    values = [row[metric] for row in rows
              if row["method"] == method and row["model"] == model
              and int(row["iteration"]) == iteration
              and (method not in METHODS or row["inverse_step"] == step)]
    if not values or not all(values):
        raise ValueError(f"Missing {metric} for {model}, {method}, {step}, iteration {iteration}")
    values = list(map(float, values))
    return mean(values), stdev(values) if len(values) > 1 else None


def cell(stats):
    avg, sd = stats
    return f"{avg:.2f}" if sd is None else f"{avg:.2f} ± {sd:.2f}"


def comparison_methods(model):
    outputs = (LEARNER, EXPLORER) if model == QWEN else (LEARNER,)
    return ("Base", *outputs, "INPO", "ONPO", "SPPO", "Iterative DPO", "XPO")


def tables(rows):
    for model in (LLAMA, QWEN):
        yield f"### {model}"
        yield ""
        yield "| Method | AE2-mini LC (%) | MT-Bench | Arena-Hard (%) |"
        yield "| --- | ---: | ---: | ---: |"
        for method in comparison_methods(model):
            values = [cell(scores(rows, method, metric, model=model)) for metric in METRICS]
            yield "| " + " | ".join([method, *values]) + " |"
        yield ""
    yield "### Llama step sizes at iteration 3"
    yield ""
    yield "| 1/η | DENPO learner | INPO | ONPO |"
    yield "| --- | ---: | ---: | ---: |"
    for step in GRID:
        values = [cell(scores(rows, method, step=step)) for method in METHODS]
        yield "| " + " | ".join([step, *values]) + " |"
    yield ""
    yield "### Llama ablations"
    yield ""
    yield "| Variant | Iteration 1 | Iteration 2 | Iteration 3 |"
    yield "| --- | ---: | ---: | ---: |"
    for method in (LEARNER, "SFT only", "Explorer only", "Neither"):
        values = [cell(scores(rows, method, iteration=i)) for i in range(1, 4)]
        yield "| " + " | ".join([method, *values]) + " |"


def overview(rows):
    """Render the README comparison as an SVG. Each track spans 0–100%."""
    groups = [
        (LLAMA, "Best tested settings · 3 runs", ("Base", "INPO", LEARNER)),
        (QWEN, "Both checkpoints · 1 run", ("Base", LEARNER, EXPLORER)),
    ]
    colors = {"Base": "#899ba8", "INPO": "#405c78", LEARNER: "#008272", EXPLORER: "#c57018"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="408" viewBox="0 0 800 408"',
        '     font-family="Arial, sans-serif" font-size="20" fill="#102c3c" role="img">',
        '<title>AlpacaEval 2 length-controlled win rate at iteration 3 versus the base model</title>',
        '<rect width="800" height="408" rx="16" fill="#f2f7f9"/>',
        '<path d="M26 204H774" stroke="#cbdce2" stroke-width="2"/>',
    ]
    for i, (model, note, methods) in enumerate(groups):
        y = 42 + 196 * i
        svg += [
            f'<text x="28" y="{y}" font-size="24" font-weight="bold">{model}</text>',
            f'<text x="772" y="{y}" text-anchor="end" fill="#415e71">{note}</text>',
        ]
        for method in methods:
            if model == LLAMA and method != "Base":
                value = max(scores(rows, method, step=step)[0] for step in GRID)
            else:
                value = scores(rows, method, model=model)[0]
            y += 44
            svg += [
                f'<text x="28" y="{y}">{method}</text>',
                f'<rect x="200" y="{y-16}" width="470" height="18" rx="5" fill="#dce7eb"/>',
                f'<rect x="200" y="{y-16}" width="{4.7*value:.2f}" height="18" rx="5" fill="{colors[method]}"/>',
                f'<text x="772" y="{y}" text-anchor="end" font-weight="bold">{value:.2f}%</text>',
            ]
    return "\n".join([*svg, "</svg>", ""])


def html_report(rows):
    """Build a portable report from the same comparisons as the Markdown tables."""
    comparisons = {
        model: {
            metric: {method: scores(rows, method, metric, model=model)
                     for method in comparison_methods(model)}
            for metric in METRICS
        }
        for model in (LLAMA, QWEN)
    }
    # Only the Llama AE2 sweep has all three methods at every step size.
    sweep = {step: {method: scores(rows, method, step=step) for method in METHODS}
             for step in GRID}
    data = json.dumps({"comparisons": comparisons, "sweep": sweep}, allow_nan=False)
    artwork = base64.b64encode((ROOT / "assets/enpo.svg").read_bytes()).decode("ascii")
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    return (template.replace("{{ARTWORK}}", artwork)
            .replace("{{OVERVIEW}}", overview(rows))
            .replace("{{DATA}}", data))


def plot(rows, output):
    """Plot mean AE2-mini LC with one sample SD for the replicated conditions."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.2), sharey=True)
    fig.subplots_adjust(left=.08, right=.975, top=.73, bottom=.16, wspace=.12)
    ink = "#172D44"
    fig.text(.04, .90, "Llama-3-8B-Instruct", size=16, weight="bold", color=ink)
    axes[0].set_ylabel("AE2-mini LC win rate (%)", color=ink, labelpad=8)
    axes[0].set_ylim(24, 63)
    for ax, title, labels in zip(axes,
            ("Iteration 3 by step size", "Training at the largest step size"),
            (("1×", "2×", "4×", "8×"), ("Iteration 1", "Iteration 2", "Iteration 3"))):
        ax.set_title(title, size=12, color=ink, loc="left", pad=10)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-.18, len(labels) - .82)
        ax.set_yticks(range(25, 61, 5))
        ax.tick_params(length=0, colors="#405468", pad=7)
        ax.grid(axis="y", color="#E1E8EF")
        ax.spines[:].set_visible(False)
        for method, color, marker, style in zip(METHODS, ("#00746B", "#B44121", "#5557A4"),
                                                ("o", "s", "^"), ("-", "--", ":")):
            points = ([scores(rows, method, step=s) for s in GRID] if ax is axes[0] else
                      [scores(rows, method, iteration=t) for t in range(1, 4)])
            avg, sd = zip(*points)
            # Offset the markers slightly so the final ONPO and DENPO points stay visible.
            x = [i + (METHODS.index(method) - 1) * .045 for i in range(len(labels))]
            ax.errorbar(x, avg, yerr=sd if all(v is not None for v in sd) else None,
                        color=color, lw=2.3, ls=style, marker=marker, ms=7, mec="white",
                        elinewidth=1.2, capsize=4, capthick=1.2, label=method)
    axes[0].set_xlabel("Step size relative to default", color=ink, labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.99, 1),
               ncol=3, frameon=False, fontsize=11, labelcolor=ink, borderaxespad=1.15)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Save an interactive, standalone HTML report")
    parser.add_argument("--overview", type=Path, help="Also save the README comparison (SVG)")
    parser.add_argument("--plot", type=Path, help="Also save the Llama figure (requires matplotlib)")
    args = parser.parse_args()
    rows = read_results()
    print("\n".join(tables(rows)))
    if args.html:
        args.html.write_text(html_report(rows), encoding="utf-8")
    if args.overview:
        args.overview.write_text(overview(rows), encoding="utf-8")
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
