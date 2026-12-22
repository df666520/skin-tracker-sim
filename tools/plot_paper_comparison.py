"""Optional Matplotlib figure from a compare_paper JSON file. Never pool seeds."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def panels(report, seed):
    runs = report["runs"]
    trials = [r for r in runs if r["method"] == "NSGA-II"]
    if seed is None:
        seed = trials[0]["seed"]
    selected = next((r for r in trials if r["seed"] == seed), None)
    if selected is None:
        raise ValueError(f"No NSGA-II result for seed {seed}")
    sparse = next(r for r in runs if r["method"] == "MDG-sparse")
    dense = next((r for r in runs if r["method"] == "MDG-dense"), None)
    pair = report["graph"].get("comparison", {})
    if dense and pair.get("same_objectives") and pair.get("same_witnesses"):
        items = [("Sparse and dense MDG", sparse)]
    else:
        items = [("Sparse MDG", sparse)]
        if dense:
            items.append(("Dense MDG", dense))
    name = {"baseline": "NSGA-II baseline", "graph": "Graph-guided NSGA-II"}.get(selected.get("variant"), "NSGA-II")
    return items + [(f"{name} (seed {seed})", selected)]


def render(source, seed=None, zoom=None):
    report = json.loads(source.read_text(encoding="utf-8-sig"))
    items = panels(report, seed)
    groups = sorted({p["station_count"] for _, run in items for p in run["front"]})
    colors = ("#181B20", "#1557C8", "#D63126", "#00816D", "#803DB3", "#B76508", "#267F99")
    shapes = ("v", "o", "d", "s", "^", "p", "X", "h")
    font = "Times New Roman" if "Times New Roman" in {f.name for f in font_manager.fontManager.ttflist} else "STIXGeneral"
    mpl.rcParams.update({"font.family": font, "mathtext.fontset": "stix", "font.size": 10,
                         "axes.linewidth": .7, "axes.axisbelow": True, "axes.edgecolor": "#222222",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "station-front"})
    columns = len(items)
    rows = max(1, (len(groups)+5)//6)
    height = 3.04 + .24*rows
    fig, axes = plt.subplots(1, columns, figsize=(3.37*columns+.34, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=.69/fig.get_figwidth(), right=.977, bottom=(.46+.24*rows)/height,
                        top=1-.33/height, wspace=.085)
    details = []
    if zoom:
        x0, x1, y0, y1 = zoom
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Zoom bounds must be increasing")
        for ax, (_, run) in zip(axes, items):
            if not run["front"]:
                details.append(None)
                continue
            detail = ax.inset_axes([.445, .135, .506, .455])
            detail.set(xlim=(x0, x1), ylim=(y0, y1))
            detail.tick_params(direction="in", labelsize=7, length=2.2, width=.55, pad=2)
            detail.xaxis.set_major_locator(MaxNLocator(4))
            detail.yaxis.set_major_locator(MaxNLocator(4))
            detail.grid(color="#D6D9DC", linewidth=.35)
            for spine in detail.spines.values():
                spine.set(linewidth=.55, edgecolor="#68737D")
            details.append(detail)
    handles = []
    for p in groups:
        style = dict(marker=shapes[(p-1) % len(shapes)], markeredgecolor=colors[(p-1) % len(colors)],
                     markersize=4.7, markerfacecolor="none", markeredgewidth=.8, linestyle="none")
        handles.append(Line2D([], [], **style, label=rf"$P={p}$"))
        for j, (ax, (_, run)) in enumerate(zip(axes, items)):
            points = [v for v in run["front"] if v["station_count"] == p]
            x = [v["time_s"]/60. for v in points]
            y = [v["mean_stiffness_n_mm"] for v in points]
            ax.plot(x, y, **style)
            if zoom and details[j] is not None:
                details[j].plot(x, y, **dict(style, markersize=3.8, markeredgewidth=.68))
    for j, (ax, (name, run)) in enumerate(zip(axes, items)):
        ax.set_title(f"({chr(97+j)})  {name}", fontsize=10.5, pad=7)
        ax.tick_params(direction="in", top=True, right=True, width=.65, length=2.6, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.grid(color="#D6D9DC", linewidth=.45)
        ax.margins(x=.055, y=.065)
        if not run["front"]:
            ax.text(.5, .5, "No feasible solution found", ha="center", va="center", transform=ax.transAxes)
    axes[0].set_ylabel(r"Mean normal stiffness $K_g$ (N/mm)")
    fig.supxlabel(r"Total machining time $t_{\mathrm{total}}$ (min)", y=(.24*rows+.035)/height, fontsize=10)
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(len(groups), 6), frameon=False,
                   handlelength=1., handletextpad=.45, columnspacing=1.7, borderaxespad=.1, fontsize=9.5)
    prefix = "pareto_baseline" if items[-1][1].get("variant") == "baseline" else "pareto"
    stem = f"{prefix}_seed_{items[-1][1]['seed']}" + ("_zoom" if zoom else "")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(source.with_name(f"{stem}.{ext}"), dpi=600)
    fig.savefig(source.with_name(f"{stem}_preview.png"), dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="comparison.json")
    parser.add_argument("--seed", type=int, help="one NSGA-II trial, default first supplied seed")
    parser.add_argument("--zoom", nargs=4, type=float, metavar=("T0", "T1", "K0", "K1"),
                        help="optional lower-right inset limits in min and N/mm")
    args = parser.parse_args()
    render(args.report, args.seed, args.zoom)
