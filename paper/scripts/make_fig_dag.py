"""
Figure 1: Assumed Causal Structure of an Encounter Pair
=======================================================
Draws the diagram of Section 3 (sections/03_problem.tex; the float sits in sections/01_intro.tex) as a vector PDF one
ACM sigconf column wide (3.33 in) and 1.75 in tall, with 7 pt text and TrueType fonts. No data are read: the figure
is a drawing of the assumptions stated in Section 3 (plan section 1, event route and recording route; gonogo/
method_section.tex, sec:wm-setting).

The tested code's onset is labeled "onset of code c" rather than a_c, so that no glyph (a subscript) falls below 7 pt;
the caption names it a_c. Nodes: the context u of the later encounter (care setting, acuity; dashed: only partly observed, since z records the
setting but not the acuity), clinical events, the condition c, the ECG change Delta, the coding process, the tested
code's onset a_c, the no-route codes A (whose transitions enter x) and the state and covariates x.
Edges: u -> events -> Delta; u -> coding -> a_c and A; condition -> Delta and condition -> a_c (thick: the path the
test looks for); x -> Delta and x -> a_c.

Usage (from the repository root, with the project env):
    python -I paper/scripts/make_fig_dag.py [--preview path.png]
Output: paper/figures/fig_problem_dag.pdf
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_problem_dag.pdf"
W, H = 3.33, 1.75                      # inches; one sigconf column, at most 1.8 in tall
INK, EDGE, ACCENT = "#1a1a1a", "#6b6b6b", "#1f4e79"

# name: (x, y, width, height, label, dashed); coordinates in inches from the lower left corner
NODES = {
    "u":      (0.49, 1.02, 0.94, 0.32, "context $u$\n(setting, acuity)", True),
    "events": (1.30, 1.55, 0.58, 0.32, "clinical\nevents", False),
    "coding": (1.30, 0.52, 0.58, 0.32, "coding\nprocess", False),
    "A":      (1.30, 0.12, 1.02, 0.20, "no-route codes $\\mathcal{A}$", False),
    "delta":  (2.15, 1.55, 0.64, 0.32, "ECG\nchange $\\Delta$", False),
    "cond":   (2.15, 1.02, 0.76, 0.20, "condition $c$", False),
    "onset":  (2.15, 0.52, 0.64, 0.32, "onset of\ncode $c$", False),
    "x":      (2.95, 1.02, 0.74, 0.32, "state and\ncovariates $x$", False),
}
EDGES = [  # (from, to, thick)
    ("u", "events", False), ("events", "delta", False),
    ("u", "coding", False), ("coding", "onset", False), ("coding", "A", False),
    ("cond", "delta", True), ("cond", "onset", True),
    ("x", "delta", False), ("x", "onset", False),
]
GAP = 0.025                            # inches between an arrow's end and the box it touches


def boundary(node, toward):
    """Point where the ray from the node's centre toward `toward` leaves its box, plus GAP."""
    x, y, w, h = NODES[node][:4]
    dx, dy = toward[0] - x, toward[1] - y
    s = min((w / 2) / abs(dx) if dx else math.inf, (h / 2) / abs(dy) if dy else math.inf)
    n = math.hypot(dx, dy)
    return x + dx * s + GAP * dx / n, y + dy * s + GAP * dy / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="also write a PNG preview (not part of the paper)")
    args = ap.parse_args()

    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.size": 7,
        "mathtext.fontset": "dejavusans",
    })
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()

    for name, (x, y, w, h, label, dashed) in NODES.items():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="white", edgecolor=INK, linewidth=0.7,
                                    linestyle=(0, (3, 2)) if dashed else "solid", zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=7, color=INK, linespacing=1.1, zorder=3)

    for a, b, thick in EDGES:
        pa = boundary(a, NODES[b][:2])
        pb = boundary(b, NODES[a][:2])
        ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-|>", mutation_scale=7 if not thick else 9,
                                     linewidth=2.0 if thick else 0.8, color=ACCENT if thick else EDGE,
                                     shrinkA=0, shrinkB=0, zorder=1))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(OUT.parents[2])}")
    if args.preview:
        fig.savefig(args.preview, dpi=300)
        print(f"preview {args.preview}")


if __name__ == "__main__":
    main()
