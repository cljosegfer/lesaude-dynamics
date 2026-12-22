#!/usr/bin/env python3
"""
Per-code map on b, figure v3 (plan revision 21, reading notes (2), item 2). v1 and v2 are kept.

Laid out in inches at its final size, 7.0 x 6.0 in (no scaling); every text is 7 pt or larger and inside the page
(checked after drawing). Content as v2: ψ̂² with its interval per code (symmetric-log axis), the class as a word, and
per-feature effects in SD units of the feature's change with per-lead amplitudes averaged over lead groups, marked where
BH q < 0.05 within the code. Abbreviated headers are expanded in the legend below the heatmap; folds and the axis scale
are in the caption (caption.txt). American spelling; short clinical names to be confirmed by the clinician.

Inputs: outputs/codemap/codemap.json and reading.json. Nothing is compiled.

Run:
  python -I gonogo/codemap/figure_v3.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "codemap"))
import figure as F1  # noqa: E402  (palette, class styles, symlog threshold)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = F1.OUT
TEXT, TEXT2, GRID = F1.TEXT, F1.TEXT2, F1.GRID
FS = 7.0
W_IN, H_IN = 7.0, 6.0
GROUP_LABEL = {"positive": "Positive controls", "ambiguous": "Ambiguous cardiac", "other cardiac": "Other cardiac",
               "C1": "Negative controls", "literature (R)": "AI-ECG literature conditions"}
SHORT = {"I44": "AV/left bundle-branch block", "I45": "Other conduction disorders", "I47": "Paroxysmal tachycardia",
         "I48": "AF and flutter", "I49": "Other arrhythmias", "I10": "Essential hypertension",
         "I12": "Hypertensive kidney disease", "I25": "Chronic ischemic HD", "I27": "Pulmonary heart disease",
         "I50": "Heart failure", "I69": "Cerebrovascular sequelae", "I73": "Peripheral vascular disease",
         "I85": "Esophageal varices", "I95": "Hypotension", "I82": "Venous thrombosis",
         "I87": "Other venous disorders", "G43": "Migraine", "J06": "Upper respiratory infection",
         "K21": "Gastroesophageal reflux", "K22": "Other esophageal disease", "K29": "Gastritis, duodenitis",
         "K57": "Diverticular disease", "K59": "Functional bowel disorders", "K64": "Hemorrhoids",
         "K80": "Cholelithiasis", "N40": "Prostatic hyperplasia", "Z96": "Joint or lens implants",
         "E87": "Fluid/electrolyte disorders", "D64": "Other anemias", "D50": "Iron-deficiency anemia"}
MEAS = [("hr", "HR"), ("rr_irr", "RRi"), ("qrs_width", "QRSw"), ("pr (m)", "PR"), ("qrs duration (m)", "QRSd"),
        ("qtc (m)", "QTc")]
BLOCKS = [("qrs", "QRS amp."), ("st", "ST"), ("t", "T")]
GROUPS = [("inferior", "Inf"), ("lateral", "Lat"), ("anteroseptal", "Ant"), ("aVR", "aVR")]
# layout, inches
TOP, BOTTOM = 0.38, 1.42                 # header band, bottom band (axis + legend)
X_CODE, X_NAME = 0.03, 0.33
X_FOREST, W_FOREST = 1.86, 1.27
X_CLASS = 3.19
X_HEAT = 3.88
MW, GW, GAP = 0.27, 0.1125, 0.04
Q = 0.05


def columns():
    cols, blocks, x = [], [], 0.0
    for k, lab in MEAS:
        cols.append((k, lab, x, MW))
        x += MW
    for pre, title in BLOCKS:
        x += GAP
        x0 = x
        for g, lab in GROUPS:
            cols.append((f"{pre}|{g}", lab, x, GW))
            x += GW
        blocks.append((title, x0, x))
    return cols, blocks, x


def rect(x, y, w, h):
    return [x / W_IN, y / H_IN, w / W_IN, h / H_IN]


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    rd = json.loads((OUT / "reading.json").read_text())
    assert rd["lead_groups"]["reproduced_codemap_intervals"]
    LG = rd["lead_groups"]["per_code"]
    R, m, n = o["results"], o["margins"], o["counts"]["class"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "pdf.fonttype": 42, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.unicode_minus": True, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "legend.fontsize": FS, "axes.labelsize": FS})
    # rows: a label row per group, then its codes; y counts down from the top
    rows, labels, y = [], [], 0
    for g, cs in o["groups"].items():
        labels.append((g, y))
        y += 1
        for c in cs:
            rows.append((g, c, y))
            y += 1
    n_units = y
    ylim = (n_units - 0.5, -0.5)
    fig = plt.figure(figsize=(W_IN, H_IN))
    rows_h = H_IN - TOP - BOTTOM
    ax = fig.add_axes(rect(X_FOREST, BOTTOM, W_FOREST, rows_h))
    cols, blocks, width = columns()
    axh = fig.add_axes(rect(X_HEAT, BOTTOM, width, rows_h))
    lab_tr = blended_transform_factory(fig.dpi_scale_trans, ax.transData)    # x in inches, y in row units

    # ---- labels column: group labels, codes and short names
    for g, yy in labels:
        fig.text(X_CODE, yy, GROUP_LABEL[g], transform=lab_tr, ha="left", va="center", fontsize=FS, fontweight="bold",
                 color=TEXT)
    for g, c, yy in rows:
        fig.text(X_CODE, yy, c, transform=lab_tr, ha="left", va="center", fontsize=FS, color=TEXT)
        fig.text(X_NAME, yy, SHORT[c], transform=lab_tr, ha="left", va="center", fontsize=FS, color=TEXT2)
        fig.text(X_CLASS, yy, R[c]["class"], transform=lab_tr, ha="left", va="center", fontsize=FS, color=TEXT)
    fig.text(X_CLASS, -0.75, "Class", transform=lab_tr, ha="left", va="bottom", fontsize=FS, fontweight="bold")

    # ---- forest
    ax.set_xscale("symlog", linthresh=F1.LINTHRESH, linscale=1.0)
    for g, c, yy in rows:
        P, cl = R[c]["primary"], R[c]["class"]
        col, mk = F1.CLASS_STYLE[cl]
        ax.plot([P["lo"], P["hi"]], [yy, yy], color=col, lw=1.3, solid_capstyle="round", zorder=2)
        ax.scatter([P["T"]], [yy], s=18, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=3)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(m["Gamma2"], color=TEXT, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axvline(m["eps2"], color=TEXT, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.set_ylim(ylim)
    ax.set_yticks([])
    ax.set_xlim(-1.05, 1.7)
    ax.set_xticks([-1, 0, 0.1, 1])
    ax.set_xticklabels(["\u22121", "0", "0.1", "1"], fontsize=FS)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", length=2.5, pad=1.5)
    ax.set_xlabel("$\\hat\\psi^2$ (effect size, noise-floor units)", fontsize=FS, labelpad=2)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.text(m["Gamma2"], -0.75, "$\\hat\\Gamma^2$", ha="center", va="bottom", fontsize=FS)
    ax.text(m["eps2"], -0.75, "$\\varepsilon^2$", ha="center", va="bottom", fontsize=FS)

    # ---- heatmap
    lim = 0.5
    nrm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    for g, c, yy in rows:
        for k, _, x0, w in cols:
            f = LG[c][k]
            z = float(np.clip(f["theta_sd"], -lim, lim))
            axh.add_patch(plt.Rectangle((x0, yy - 0.5), w, 1, facecolor=F1.DIVERGING(nrm(z)), edgecolor="white",
                                        linewidth=0.5))
            if f["q_bh_within_code"] >= Q:
                continue
            ink = "white" if abs(z) > 0.33 else TEXT
            if k in F1.CLINICAL:
                axh.text(x0 + w / 2, yy, F1.fmt_clin(f["theta"]), ha="center", va="center", fontsize=FS, color=ink)
            else:
                axh.plot(x0 + w / 2, yy, marker="o", markersize=2.2, color=ink, zorder=3, markeredgewidth=0)
    axh.set_xlim(0, width)
    axh.set_ylim(ylim)
    axh.axis("off")
    for k, lab, x0, w in cols:
        axh.text(x0 + w / 2, -0.75, lab, rotation=90, ha="center", va="bottom", fontsize=FS, color=TEXT2)
    for title, x0, x1 in blocks:
        axh.annotate(title, xy=((x0 + x1) / 2, -0.75), xytext=(0, 15.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=FS, color=TEXT, annotation_clip=False)

    # ---- legend in the free space below the heatmap
    axl = fig.add_axes(rect(X_HEAT, 0.40, width, 1.00))
    axl.set_xlim(0, width)
    axl.set_ylim(0, 1.00)
    axl.axis("off")
    ys = [0.95 - 0.125 * i for i in range(8)]
    for (cl, x), yy in zip((("grounded", 0.0), ("ungrounded", 1.55), ("inconclusive", 0.0), ("not identifiable", 1.55)),
                           (ys[0], ys[0], ys[1], ys[1])):
        col, mk = F1.CLASS_STYLE[cl]
        axl.plot([x, x + 0.22], [yy, yy], color=col, lw=1.3)
        axl.scatter([x + 0.11], [yy], s=18, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=3)
        axl.text(x + 0.30, yy, f"{cl} ({n[cl]})", ha="left", va="center", fontsize=FS)
    axl.plot([0, 0.22], [ys[2]] * 2, color=TEXT, lw=0.8, ls=(0, (4, 2)))
    axl.text(0.30, ys[2], f"$\\hat\\Gamma^2$ = {m['Gamma2']:.4f}: negative-control margin", ha="left", va="center",
             fontsize=FS)
    axl.plot([0, 0.22], [ys[3]] * 2, color=TEXT, lw=0.8, ls=(0, (1, 1.5)))
    axl.text(0.30, ys[3], f"$\\varepsilon^2$ = {m['eps2']:.3f}: clinical margin (HR 10 bpm, QRSw 10 ms)",
             ha="left", va="center", fontsize=FS)
    axl.plot([0.11], [ys[4]], marker="o", markersize=2.2, color=TEXT, markeredgewidth=0)
    axl.text(0.30, ys[4], "number (bpm or ms) or dot: BH q < 0.05 within code", ha="left", va="center", fontsize=FS)
    for yy, s in zip(ys[5:], ("HR heart rate; RRi RR irregularity; QRSw QRS width",
                              "PR, QRSd QRS duration, QTc: from m; amp. amplitude",
                              "Inf II, III, aVF; Lat I, aVL, V5, V6; Ant V1\u2013V4")):
        axl.text(0.0, yy, s, ha="left", va="center", fontsize=FS, color=TEXT)
    cax = fig.add_axes(rect(5.12, 0.24, 1.78, 0.07))
    sm = plt.cm.ScalarMappable(cmap=F1.DIVERGING, norm=nrm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.ax.set_xticklabels(["\u22120.5", "\u22120.25", "0", "0.25", "0.5"], fontsize=FS)
    cb.ax.tick_params(length=2, pad=1.5)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    fig.text(5.06 / W_IN, 0.275 / H_IN, "effect (SD of the change)", ha="right", va="center", fontsize=FS)

    # ---- checks: every text >= 7 pt and inside the page; report overlapping texts
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    page = matplotlib.transforms.Bbox.from_bounds(0, 0, W_IN * fig.dpi, H_IN * fig.dpi)
    boxes = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        assert t.get_fontsize() >= FS - 1e-9, (t.get_text(), t.get_fontsize())
        bb = t.get_window_extent(r)
        assert page.x0 - 0.5 <= bb.x0 and bb.x1 <= page.x1 + 0.5 and page.y0 - 0.5 <= bb.y0 and bb.y1 <= page.y1 + 0.5, \
            ("outside the page", t.get_text(), bb)
        boxes.append((t.get_text(), bb))
    clash = [(a, b) for i, (a, ba) in enumerate(boxes) for (b, bbb) in boxes[i + 1:]
             if ba.overlaps(bbb) and ba.intersection(ba, bbb).width > 1 and ba.intersection(ba, bbb).height > 1]
    print(f"{len(boxes)} texts, all >= {FS:g} pt and inside {W_IN} x {H_IN} in; overlapping pairs: {clash or 'none'}")
    fig.savefig(OUT / "fig_codemap_v3.pdf")
    plt.close(fig)
    print("wrote", OUT / "fig_codemap_v3.pdf")


if __name__ == "__main__":
    main()
