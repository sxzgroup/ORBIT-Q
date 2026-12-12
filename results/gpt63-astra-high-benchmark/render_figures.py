"""Rebuild this draft's five charts from its frozen JSON data. Requires matplotlib and numpy."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

LABELS = {
    "astra63": "6.3 Astra high",
    "sol": "6.2 Sol high",
    "astra": "6.2 Astra high",
    "terra": "6.1 Terra high",
    "neon": "Gemini 4 Neon high",
    "carbon": "Gemini 4 Carbon high",
    "hydrogen": "Gemini 4 Hydrogen high",
}
FAMILY = {
    "astra63": "#8224B8",
    "sol": "#004B85",
    "astra": "#6932A0",
    "terra": "#00784F",
    "neon": "#E69F00",
    "carbon": "#0072B2",
    "hydrogen": "#CC3311",
}
# Exact names in the two frozen input tables; do not filter whole model families.
RETIRED = {
    "5.6 Sol high": "Sol",
    "5.6 Sol ultra": "Sol ultra",
    "5.6 Terra high": "Terra",
    "5.6 Luna high": "Luna",
    "Grok 4.5 high": "Grok 4.5",
}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "svg.hashsalt": "orbitq-astra63",
    }
)


def solver_label(v: str) -> str:
    return LABELS[v]


def save(fig, dest: Path, name: str) -> None:
    figs = dest / "figures"
    figs.mkdir(exist_ok=True)
    for fmt in ("png", "svg"):
        opts = {"svg": {"Date": None}, "pdf": {"CreationDate": None, "ModDate": None}}
        fig.savefig(
            figs / f"{name}.{fmt}",
            dpi=200,
            metadata=opts.get(fmt, {}),
            facecolor="white",
        )
        if fmt == "svg":
            path = figs / f"{name}.{fmt}"
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


def outcomes(runs, out: Path) -> None:
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(9.6, 0.38 * len(runs) + 1.9), layout="constrained")
    m = np.array([[n in r["passes"] for n in x] for r in runs])
    ax.imshow(m, cmap=ListedColormap(["#F7F7F7", "#D9ECE7"]), vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(m):
        for j, p in enumerate(row):
            ax.text(
                j,
                i,
                "P" if p else "F",
                ha="center",
                va="center",
                color="#175B48" if p else "#444444",
                weight="bold",
            )
    ax.set(
        xticks=x - 1,
        xticklabels=[f"{n:02d}" for n in x],
        yticks=range(len(runs)),
        yticklabels=[f"{r['label']}   {len(r['passes'])}/12" for r in runs],
        xlabel="Challenge",
        title="TensorCircuit task outcomes",
    )
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(runs), 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    save(fig, out, "task-outcomes")


def black_hole(diameter, x=0, y=0):
    """Layered vector marker, with the silhouette area of a circle of this diameter."""
    from matplotlib.path import Path as MarkerPath
    from matplotlib.transforms import Affine2D

    t = np.linspace(0, 2 * np.pi, 257)
    cos, sin = np.cos(t), np.sin(t)

    # Two trailing arms of the accretion flow curve around the dark core.
    def flow(r, length, turn):
        wing = np.maximum(0, np.cos(2 * t)) ** 3
        angle = t + turn - 0.88 * wing
        radial = r + length * wing
        return np.column_stack((radial * np.cos(angle), radial * np.sin(angle)))

    rim = flow(1, 0.86, 0.82)
    a, b = rim[:-1], rim[1:]
    area = 0.5 * np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    scale = 0.5 * diameter * np.sqrt(np.pi / area)
    tilt = Affine2D().rotate_deg(17)
    purple = FAMILY["astra63"]
    layers = [
        (purple, rim),
        ("#FCF6FF", flow(0.77, 0.75, 0.73)),
        ("#AA66E0", flow(0.70, 0.52, 0.64)),
        ("#0B0711", np.column_stack((0.61 * cos, 0.61 * sin))),
    ]
    artists = []
    for color, vertices in layers:
        path = MarkerPath(tilt.transform(vertices), closed=True)
        # Matplotlib normalizes each custom path independently. Undo that
        # normalization so the same drawing works in plots and legends.
        size = 2 * scale * np.abs(path.vertices).max()
        artists.append(Line2D([x], [y], linestyle="none", marker=path, markersize=size,
                              markerfacecolor=color, markeredgewidth=0, zorder=4))
    return tuple(artists)


def mark_astra(ax, x, y, diameter):
    for artist in black_hole(diameter, x, y):
        ax.add_line(artist)


def efficiency(ax, runs):
    filtered = [r for r in runs if len(r["passes"]) and r["total_cost_usd"] is not None]
    offsets = {
        "6.3 Astra high": (15, 1),
        "6.2 Astra high": (8, 2),
        "Gemini 4 Neon high": (-11, 5),
        "Gemini 4 Carbon high": (5, 5),
        "Gemini 4 Hydrogen high": (5, 4),
    }
    for i, r in enumerate(filtered, 1):
        p = len(r["passes"])
        total = r["total_cost_usd"]
        x = r["agent_wall_sec"] / p / 60
        y = total / p
        if r["label"] == LABELS["astra63"]:
            mark_astra(ax, x, y, np.sqrt(total * 25))
        else:
            ax.scatter(x, y, s=total * 25, color=r["color"], edgecolors="black",
                       linewidths=0.7, alpha=0.84, zorder=3)
        dx, dy = offsets.get(r["label"], (3, 4))
        ax.annotate(
            str(i),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            weight="bold",
            zorder=4,
            bbox=dict(
                boxstyle="round,pad=.10", facecolor="white", edgecolor="none", alpha=0.8
            ),
        )
    ax.set(
        xlabel="Solver minutes per pass",
        ylabel="Solver USD per pass",
        title="(c)  Resource efficiency",
    )
    ax.set_xlim(
        -2.6, max(74, max(r["agent_wall_sec"] / len(r["passes"]) / 60 for r in filtered) * 1.12)
    )
    ax.set_ylim(
        0, max(r["total_cost_usd"] / len(r["passes"]) for r in filtered) * 1.18
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    handles = [
        black_hole(9.4) if r["label"] == LABELS["astra63"] else
        Line2D([], [], linestyle="none", marker="o", markersize=6, color=r["color"])
        for r in filtered
    ]
    labels = [f"{i}  {r['label']}  ({len(r['passes'])}/12)" for i, r in enumerate(filtered, 1)]
    return handles, labels


def resources(v: str, rows, runs, out: Path) -> None:
    x = np.arange(1, 13)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.825, bottom=0.34, wspace=0.33)
    wall = np.array([r["solver_wall_sec"] / 60 for r in rows])
    axes[0].bar(x, wall, color="#009E73", edgecolor="black", lw=0.5)
    axes[0].set(
        title=f"(a)  Solver time · {wall.sum():.2f} min",
        ylabel="Solver wall time (min)",
    )
    inp = np.array([r["n_input_tokens"] for r in rows], dtype=float)
    cache = np.array([r["n_cache_tokens"] for r in rows], dtype=float)
    output = np.array([r["n_output_tokens"] for r in rows], dtype=float)
    bottom = np.zeros(12)
    for arr, color, lab in [
        (inp - cache, "#595959", "Non-cache prompt"),
        (cache, "#56B4E9", "Cache-read prompt"),
        (output, "#D55E00", "Output"),
    ]:
        axes[1].bar(
            x, arr / 1e6, bottom=bottom, color=color, edgecolor="black", lw=0.4, label=lab
        )
        bottom += arr / 1e6
    axes[1].set(
        title=f"(b)  Solver tokens · {bottom.sum():.3f}M", ylabel="Tokens (million)"
    )
    axes[1].set_ylim(0, max(bottom) * 1.34)
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    for a in axes[:2]:
        a.set(xticks=x, xticklabels=[f"{n:02d}" for n in x], xlabel="Challenge")
        a.tick_params(axis="x", labelsize=7)
        a.grid(axis="y", alpha=0.18)
        a.set_axisbelow(True)
    handles, labels = efficiency(axes[2], runs)
    axes[2].set_box_aspect(1)
    fig.legend(
        handles=handles, labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.060),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(
        f"{solver_label(v)} · agent-side resource use",
        x=0.055,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.024,
        "Marker area is proportional to total API-equivalent solver cost. Verifier resources excluded.",
        fontsize=8,
        color="#555555",
    )
    save(fig, out, "agent-resources")

    fig = plt.figure(figsize=(6.8, 6.8))
    ax = fig.add_axes([0.21, 0.333, 0.60, 0.605])
    ax.set_box_aspect(1)
    handles, labels = efficiency(ax, runs)
    fig.legend(
        handles=handles, labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.022,
        "Marker area is proportional to total API-equivalent solver cost.",
        ha="center",
        fontsize=8,
    )
    save(fig, out, "resource-efficiency-square")


def paired_fig(v: str, out: Path, pairs, raw_pairs) -> None:
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.8, 4.95), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    x = np.arange(1, 13)
    ex = np.array(
        [
            r["expert_reference_sec"]
            if r["expert_reference_basis"] == "measured" and r["expert_reference_sec"]
            else np.nan
            for r in pairs
        ]
    )
    model = np.array([r["model_sec"] or np.nan for r in pairs])
    speed = ex / model
    a.bar(x - 0.18, ex, 0.36, color="#808080", edgecolor="#333333", lw=0.5, label="Expert reference")
    estimated = pairs[7]["expert_reference_basis"] == "estimated"
    proxy = bool(estimated and np.isfinite(model[7]))
    if estimated:
        a.bar(
            8 - 0.18,
            pairs[7]["expert_reference_sec"],
            0.36,
            color="white",
            edgecolor="#646464",
            hatch="////",
            lw=0.65,
            label="Task 08: 50 s proxy",
        )
    a.bar(x + 0.18, model, 0.36, color=FAMILY[v], edgecolor="#333333", lw=0.5, label=solver_label(v))
    if estimated:
        ex[7] = pairs[7]["expert_reference_sec"]
    a.set_yscale("log")
    a.set(
        ylim=(min(0.8, np.nanmin([ex, model]) * 0.8), np.nanmax([ex, model]) * 1.65),
        xticks=x,
        xticklabels=[f"{i:02d}" for i in x],
        xlabel="Challenge",
        ylabel="End-to-end runtime (s, log scale)",
        title="(a)  Artifact execution time",
    )
    a.legend(frameon=False, fontsize=8, loc="upper left", ncol=3 if estimated else 2,
             handlelength=1.4, handletextpad=0.45, columnspacing=1.1)
    a.set_ylim(top=a.get_ylim()[1] * 1.18)
    b.set_xscale("log")
    b.barh(x, speed, height=0.62, color=FAMILY[v], edgecolor="#333333", lw=0.6)
    est = 0.0
    if proxy:
        est = pairs[7]["expert_reference_sec"] / model[7]
        b.barh(8, est, height=0.62, color="white", edgecolor=FAMILY[v], hatch="////", lw=0.8)
    b.axvline(1, color="#777777", ls="--", lw=1)
    b.set(
        xlim=(
            min(0.1, np.nanmin(speed) * 0.7),
            max(3.0, np.nanmax(speed) * 2.2, est * 2.2 if proxy else 0.0),
        ),
        yticks=x,
        yticklabels=[f"Task {i:02d}" for i in x],
        xlabel="Speedup (expert / artifact, ×, log scale)",
        title=f"(b)  Speedup · {int(np.isfinite(speed).sum()) + int(proxy)} valid ratios",
    )
    b.invert_yaxis()
    for j, z in enumerate(speed):
        if proxy and j == 7:
            b.text(est * 1.07, 8, f"{est:.2f}× (proxy)", va="center", fontsize=8)
            continue
        t = (
            f"{z:.2f}×"
            if np.isfinite(z)
            else ("No valid submission" if not raw_pairs[j]["candidate_valid"] else "No measured pair")
        )
        b.text(z * 1.07 if np.isfinite(z) else 1.08, j + 1, t, va="center", fontsize=8)
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.grid(axis=axis, alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(f"{solver_label(v)} · artifact runtime relative to the expert reference", fontweight="bold")
    save(fig, out, "artifact-vs-expert")


def slowdowns(dest: Path, data) -> None:
    """Show all configurations, then expand the sub-baseline runtime range."""
    from matplotlib.ticker import NullLocator

    ink, muted, rule = "#20212A", "#4F5563", "#858894"
    purple = FAMILY["astra63"]
    fig, (overview, detail) = plt.subplots(
        1, 2, figsize=(13.6, 6.25), gridspec_kw={"width_ratios": (2, 3)}
    )
    fig.subplots_adjust(left=0.066, right=0.98, bottom=0.134, top=0.797, wspace=0.205)
    fig.suptitle("Benchmarking in the Superhuman Era", y=0.971,
                 fontsize=18, weight="bold", color=ink)
    fig.text(0.5, 0.884, "Runtime of model-generated code relative to the human expert reference"
             "   ·   Lower is better on both axes", ha="center", color=muted, fontsize=10.5)
    points = []
    for i, (name, x, y) in enumerate(data["historical"]):
        if name in RETIRED.values():
            continue
        color = "#7B2CBF" if name == "Astra" else plt.cm.tab20(i / 19)
        points.append(("6 Astra" if name == "Astra" else name, x, y, "o", color))
    for row in data["new"]:
        if row["ratio"] is not None:
            points.append((row["label"], row["failure_pct"], row["ratio"],
                           row["marker"], FAMILY[row["variant"]]))

    for ax, title in ((overview, "(a)  Overall Benchmark Performance"),
                      (detail, "(b)  Beyond Human Expert Performance")):
        ax.set_title(title, loc="left", pad=11, fontsize=12, color=ink, weight="bold")
        ax.set_xlabel("Failure rate (%)", fontsize=10.5, color=ink, labelpad=7)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, labelsize=9, colors=muted)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#ACAEB7")
        ax.grid(axis="y", lw=0.65, color="#E6E6EC")
        ax.axvline(0, color=rule, lw=0.8, ls=(0, (2, 3)))
        ax.axhline(1, color=rule, lw=1, ls=(0, (4, 3)))
        ax.scatter(0, 1, s=60, marker="D", facecolor="white",
                   edgecolor=ink, lw=1.15, zorder=5)

    overview.set(xlim=(-5, 64), ylim=(-0.28, 8), xticks=range(0, 61, 10),
                 yticks=range(0, 9))
    overview.set_ylabel("Artifact / expert runtime (geometric mean)", fontsize=10.5,
                        color=ink, labelpad=7)
    overview.axhspan(0, 1, color="#F1EBF9", zorder=0)
    overview.text(62, 0.50, "Faster than the reference  →", color="#644285",
                  va="center", ha="right", weight="bold", fontsize=9)
    # Keep labels off the points when several configurations share a failure rate.
    offsets = {
        "Sonnet-4.6": (-8, 0), "GLM-5.2": (-8, 0), "DeepSeek Flash": (-8, 0),
        "DeepSeek Pro": (-8, 0), "GPT-5.5": (-8, 0), "Gemini 4 Hydrogen high": (7, 8),
    }
    for name, x, y, marker, color in points:
        if name == LABELS["astra63"]:
            mark_astra(overview, x, y, 8.2)
        else:
            overview.scatter(x, y, s=41 if y < 1 else 55, marker=marker, color=color,
                             edgecolor=ink, lw=0.65, zorder=4)
        if y < 1:
            continue
        dx, dy = offsets.get(name, (7, 0))
        overview.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points",
                          ha="left" if dx > 0 else "right", va="center", color=ink, fontsize=9)

    # Log spacing enlarges the gap between the two Astra points at x = 0
    # without moving either marker away from its measured coordinates.
    detail.set_yscale("log")
    detail.set(xlim=(-1.6, 27.6), ylim=(0.137, 1.15), xticks=[0, 5, 10, 15, 20, 25])
    ticks = [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    detail.set_yticks(ticks, [f"{y:g}×" for y in ticks])
    detail.yaxis.set_minor_locator(NullLocator())
    detail.set_ylabel("Artifact / expert runtime (log scale)", fontsize=10.5,
                      color=ink, labelpad=7)
    detail.axhspan(0.13, 1, color="#FAF8FD", zorder=0)
    detail.annotate("Human expert reference", (0, 1), xytext=(10, 7), textcoords="offset points",
                    color=muted, fontsize=9.5, weight="bold", va="center")
    for name, x, y, marker, color in points:
        if y >= 1:
            continue
        focus = name == LABELS["astra63"]
        if focus:
            mark_astra(detail, x, y, 11.1)
        else:
            detail.scatter(x, y, s=112 if marker == "*" else 88, marker=marker, color=color,
                           edgecolor=ink, lw=0.75, zorder=4)
        dy = {LABELS["astra"]: 2.5, LABELS["astra63"]: -2.5,
              LABELS["terra"]: -4}.get(name, 0)
        style = dict(va="center", fontsize=10, weight="bold" if focus else "normal",
                     color=purple if focus else ink)
        label = detail.annotate(name, (x, y), xytext=(13 if x == 0 else 10, dy),
                                textcoords="offset points", **style)
        detail.annotate(f"{y:.3f}×", (1, 0.5), xycoords=label, xytext=(9, 0),
                        textcoords="offset points", **style)
    save(fig, dest, "artifact-efficiency")


def main() -> None:
    out = Path(__file__).resolve().parent
    read = lambda name: json.loads((out / name).read_text())
    v = "astra63"
    assert read("execution-protocol.json")["solver"] == "gpt-6.3-astra"
    rows = read("trials.json")
    runs = [r for r in read("resources-comparison.json") if r["label"] not in RETIRED]
    outcomes(runs, out)
    resources(v, rows, runs, out)
    paired_fig(v, out, read("published-runtimes.json"), read("paired-runtimes.json"))
    slowdowns(out, read("runtime-comparison.json"))


if __name__ == "__main__":
    main()
