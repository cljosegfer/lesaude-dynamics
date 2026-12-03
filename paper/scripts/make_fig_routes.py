"""
Figure fig:data-routes (single column): Resolution by the Setting of the Next Encounter
=======================================================================================
Grouped bars: for I10, I25, I50 and I48, the share of between-episode pairs whose earlier encounter carries the code
and whose later encounter does not, by the care setting of the later encounter (ED-only stay; ED visit that led to an
admission; ECG recorded during an admission). Read from outputs/gonogo_part1/recording_route.json (aggregate rates of
gonogo/part1/recording_route.py); no other input.

Output: paper/figures/fig_data_routes.pdf (vector, one ACM sigconf column wide, fonts embedded as TrueType).
Optional: --preview <png> also writes a raster preview (for checking the layout only; not used by the paper).

Palette: slots 1-3 of the dataviz skill's reference categorical palette (blue, orange, aqua), the subset documented to
pass the colour-vision-deficiency checks for every pair; the middle series also carries a white hatch, so the three
settings stay distinct in greyscale print.

Usage (from the repository root): python -I paper/scripts/make_fig_routes.py [--preview /path/preview.png]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "outputs" / "gonogo_part1" / "recording_route.json"
OUT = REPO / "paper" / "figures" / "fig_data_routes.pdf"

CODES = [("I10", "I10"), ("I25", "I25"), ("I50", "I50"), ("I48", "I48")]      # names and ORs are in the caption
SETTINGS = [("ed_only", "ED-only stay", "#257de0", None),
            ("ed_admitted", "ED visit, then admitted", "#f47230", "////"),
            ("inpatient", "During an admission", "#00b894", None)]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()

    rr = json.loads(SRC.read_text())
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.size": 7,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT2,
        "hatch.linewidth": 0.6, "hatch.color": "white",
    })
    fig, ax = plt.subplots(figsize=(3.33, 2.05))
    width = 0.27
    for i, (key, label, color, hatch) in enumerate(SETTINGS):
        xs = [j + (i - 1) * width for j in range(len(CODES))]
        ys = [100 * rr[c]["resolution"]["rate_by_setting_t1"][key] for c, _ in CODES]
        bars = ax.bar(xs, ys, width=width, color=color, edgecolor="white", linewidth=0.8, hatch=hatch,
                      label=label, zorder=3)
        if key == "ed_only":                      # selective direct labels: the ED-only bars carry the finding
            for b, y in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.0f}", ha="center", va="bottom",
                        fontsize=6.5, color=TEXT)
    ax.set_xticks(range(len(CODES)))
    ax.set_xticklabels([lab for _, lab in CODES])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=2, width=0.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Code absent at the\nnext encounter (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.84))
    fig.legend(*ax.get_legend_handles_labels(), title="Setting of the next encounter", title_fontsize=6.5,
               fontsize=6.5, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1.2, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(REPO)}")
    if args.preview:
        fig.savefig(args.preview, dpi=300)
        print(f"wrote preview {args.preview}")


if __name__ == "__main__":
    main()
