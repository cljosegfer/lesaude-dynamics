"""
Figure fig:validation-sweep (single column): False Grounding as Confounding Grows, Latent Environment
====================================================================================================
For each method (our estimator, baseline 1 and baseline 2, both trained with AdamW, and the oracle), the share of
confounded codes without an effect scored at or above the threshold that maximizes the F1 of codes with an effect
against codes without one in each draw, against the confounding strength gamma of the latent environment, with 95%
draw-bootstrap intervals. Shaded: the latent gamma at which the 25 real codes have the same |Delta p| (plan rev. 19),
as measured (range, IQR, median) and rescaled to the latent base rate (range and median; descriptive, plan rev. 19).
Dotted: the semi-synthetic driver's gamma. No legend: each curve carries an end label.

Inputs (aggregates only):
  outputs/part2/compare/compare.json   latent.<method>.<gamma>.{UC, UC_ci}; band_rev19_dp (as measured; driver)
  gonogo/go_no_go_plan.md              rev. 19 sensitivity (band rescaled to the latent base rate: median, range)
Methods: part1 (ours), baseline1_adamw (baseline 1, AdamW), baseline2 (baseline 2, decoupled AdamW, plan rev. 17),
oracle.

Palette: slots 1-4 of the dataviz skill's reference categorical palette in fixed order (blue, orange, aqua, yellow),
validated with its validate_palette.py on the adjacent pairlist of a line chart (light mode: CVD worst 11.8, normal
vision worst 23.8; contrast relief for orange, aqua and yellow, met by the end labels). The orange-yellow pair fails the
all-pairs normal-vision floor (12.4), so the oracle (yellow) is also dashed and every series has its own marker.

Output: paper/figures/fig_validation_sweep.pdf (vector, one ACM sigconf column wide, TrueType fonts).
Optional: --preview <png> also writes a raster preview (layout check only; not used by the paper).

Usage (from the repository root): python -I paper/scripts/make_fig_sweep.py [--preview /path/preview.png]
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "outputs" / "part2" / "compare" / "compare.json"
PLAN = REPO / "gonogo" / "go_no_go_plan.md"
OUT = REPO / "paper" / "figures" / "fig_validation_sweep.pdf"

GAMMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
# (key in compare.json, end label, colour slot, marker, dash, horizontal offset of the interval bars)
SERIES = [("part1", "Ours", "#257de0", "o", "-", -0.045),
          ("baseline1_adamw", "Baseline 1", "#f47230", "s", "-", -0.015),
          ("baseline2", "Baseline 2", "#00b894", "^", "-", 0.015),
          ("oracle", "Oracle", "#f2a600", "D", (0, (3, 1.6)), 0.045)]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
BAND_RANGE, BAND_IQR, BAND_LINE = "#efefef", "#d9d9d9", "#9c9c9c"


def rescaled_band():
    m = re.search(r"rescaling each avoiding code's \|\u0394p\| to the latent q \(the share of its own maximum it "
                  r"reaches\) gives median (\d+\.\d+), range (\d+\.\d+)\u2013(\d+\.\d+)", PLAN.read_text())
    assert m, "rev. 19 rescaled band not found in the plan"
    med, lo, hi = map(float, m.groups())
    return {"median": med, "min": lo, "max": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()

    cm = json.loads(SRC.read_text())
    lat, band, resc = cm["latent"], cm["band_rev19_dp"], rescaled_band()
    assert abs(resc["min"] - band["min"]) < 0.005

    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.size": 7,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "hatch.linewidth": 0.5, "hatch.color": "#bdbdbd",
    })
    fig, ax = plt.subplots(figsize=(3.33, 2.25))
    top = 1.0                                     # data top; the band annotations sit above it

    # real-code band, as measured: range, IQR, median
    ax.axvspan(band["min"], band["max"], ymax=top / 1.22, color=BAND_RANGE, lw=0, zorder=0)
    ax.axvspan(band["q1"], band["q3"], ymax=top / 1.22, color=BAND_IQR, lw=0, zorder=0)
    ax.plot([band["median"]] * 2, [0, top], color=BAND_LINE, lw=0.6, zorder=1)
    # rescaled to the latent base rate: the part of its range beyond the measured one, hatched
    ax.add_patch(Rectangle((band["max"], 0), resc["max"] - band["max"], top, facecolor="none", edgecolor="#c8c8c8",
                           lw=0, hatch="////", zorder=0))
    # range bars above the data: measured (with IQR) and rescaled
    y1, y2 = 1.15, 1.07
    ax.plot([band["min"], band["max"]], [y1, y1], color=BAND_LINE, lw=0.8, solid_capstyle="butt", clip_on=False)
    ax.plot([band["q1"], band["q3"]], [y1, y1], color=TEXT2, lw=2.2, solid_capstyle="butt", clip_on=False)
    ax.plot([band["median"]], [y1], marker="|", ms=5, mew=1, color=TEXT, clip_on=False)
    ax.plot([resc["min"], resc["max"]], [y2, y2], color=BAND_LINE, lw=0.8, solid_capstyle="butt", clip_on=False)
    ax.plot([resc["median"]], [y2], marker="|", ms=5, mew=1, color=TEXT, clip_on=False)
    ax.text(resc["max"] + 0.08, y1, "real codes, as measured", color=TEXT2, fontsize=6, va="center", ha="left")
    ax.text(resc["max"] + 0.08, y2, "rescaled to latent base rate", color=TEXT2, fontsize=6, va="center", ha="left")

    # semi-synthetic driver
    ax.plot([band["semi"]] * 2, [0, top], color=TEXT2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.text(band["semi"] + 0.06, 0.93, "semi-synthetic\ndriver", color=TEXT2, fontsize=6, va="top", ha="left",
            linespacing=1.0)

    ends = []
    for key, label, color, marker, dash, dx in SERIES:
        xs = [g for g in GAMMAS if f"{g}" in lat[key]]
        assert len(xs) == len(GAMMAS), key
        ys = [lat[key][f"{g}"]["UC"] for g in xs]
        lo = [lat[key][f"{g}"]["UC_ci"][0] for g in xs]
        hi = [lat[key][f"{g}"]["UC_ci"][1] for g in xs]
        ax.vlines([x + dx for x in xs], lo, hi, color=color, lw=0.7, zorder=2)
        ax.plot(xs, ys, color=color, lw=1.2, ls=dash, zorder=3, solid_capstyle="round", dash_capstyle="round")
        ax.plot(xs, ys, ls="none", marker=marker, ms=3.6, mfc=color, mec="white", mew=0.6, zorder=4)
        ends.append([ys[-1], label, color])

    # end labels, nudged apart when closer than one line
    ends.sort()
    pos, gap = [], 0.075
    for y, _, _ in ends:
        pos.append(max(y, pos[-1] + gap) if pos else y)
    for (y, label, color), p in zip(ends, pos):
        ax.plot([4.08, 4.2], [y, p], color=color, lw=0.8, clip_on=False, solid_capstyle="round")
        ax.text(4.25, p, label, color=TEXT, fontsize=6.5, va="center", ha="left", clip_on=False)

    ax.set_xlim(-0.12, 4.08)
    ax.set_ylim(-0.02, 1.22)
    ax.set_xticks(GAMMAS)
    ax.set_xticklabels([f"{g:g}" for g in GAMMAS])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.spines["left"].set_bounds(0, 1)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(length=2, width=0.5)
    ax.set_xlabel(r"Confounding strength $\gamma$ (latent environment)")
    ax.set_ylabel("Confounded codes without an\neffect flagged (share)")
    fig.tight_layout(pad=0.3, rect=(0, 0, 0.84, 1))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(REPO)}")
    if args.preview:
        fig.savefig(args.preview, dpi=300)
        print(f"wrote preview {args.preview}")


if __name__ == "__main__":
    main()
