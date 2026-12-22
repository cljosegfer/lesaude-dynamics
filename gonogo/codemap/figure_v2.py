#!/usr/bin/env python3
"""
Per-code map on b, figure v2 (plan revision 21, reading notes, item 4). Figure v1 (figure.py) is kept.

  fig_codemap_v2.pdf   vector, three columns sharing the code rows:
                       left    ψ̂² with its interval (primary), symmetric-log axis, lines at Γ̂² (negative-control margin)
                               and ε² (clinical margin), code with a short clinical name, grouped by role
                       middle  the primary class, written as a word
                       right   per-feature effects in SD units of the feature's change: HR, RR irregularity, QRS width,
                               PR, QRS duration, QTc, and QRS / ST / T amplitude collapsed to lead groups (inferior II,
                               III, aVF; lateral I, aVL, V5, V6; anteroseptal V1-V4; aVR; mean of the per-lead effects);
                               marks where BH q < 0.05 within the code over its 18 features (number in bpm or ms,
                               dot otherwise)
Inputs: outputs/codemap/codemap.json and reading.json (gonogo/codemap/reading.py). Nothing is compiled.

Run:
  python -I gonogo/codemap/figure_v2.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "codemap"))
import figure as F1  # noqa: E402  (v1: palette, class styles, symlog threshold)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = F1.OUT
TEXT, TEXT2, GRID = F1.TEXT, F1.TEXT2, F1.GRID
GROUP_LABEL = {"positive": "Positive controls", "ambiguous": "Ambiguous cardiac", "other cardiac": "Other cardiac",
               "C1": "Negative controls", "literature (R)": "AI-ECG literature conditions"}
SHORT = {"I44": "AV/left bundle-branch block", "I45": "Other conduction disorders", "I47": "Paroxysmal tachycardia",
         "I48": "AF and flutter", "I49": "Other arrhythmias", "I10": "Essential hypertension",
         "I12": "Hypertensive kidney disease", "I25": "Chronic ischaemic HD", "I27": "Pulmonary heart disease",
         "I50": "Heart failure", "I69": "Cerebrovascular sequelae", "I73": "Peripheral vascular disease",
         "I85": "Oesophageal varices", "I95": "Hypotension", "I82": "Venous thrombosis",
         "I87": "Other venous disorders", "G43": "Migraine", "J06": "Upper respiratory infection",
         "K21": "Gastro-oesophageal reflux", "K22": "Other oesophageal disease", "K29": "Gastritis, duodenitis",
         "K57": "Diverticular disease", "K59": "Functional bowel disorders", "K64": "Haemorrhoids",
         "K80": "Cholelithiasis", "N40": "Prostatic hyperplasia", "Z96": "Functional implants",
         "E87": "Fluid/electrolyte disorders", "D64": "Other anaemias", "D50": "Iron-deficiency anaemia"}
MEAS = [("hr", "HR (bpm)"), ("rr_irr", "RR irregularity"), ("qrs_width", "QRS width (ms)"), ("pr (m)", "PR (ms) [m]"),
        ("qrs duration (m)", "QRS duration (ms) [m]"), ("qtc (m)", "QTc (ms) [m]")]
BLOCKS = [("qrs", "QRS amplitude"), ("st", "ST"), ("t", "T")]
GROUPS = [("inferior", "inferior"), ("lateral", "lateral"), ("anteroseptal", "anteroseptal"), ("aVR", "aVR")]
MEAS_W, GRP_W, GAP = 2.2, 1.5, 0.6
Q = 0.05


def columns():
    cols, blocks, x = [], [], 0.0
    for k, lab in MEAS:
        cols.append((k, lab, x, MEAS_W))
        x += MEAS_W
    for pre, title in BLOCKS:
        x += GAP
        x0 = x
        for g, lab in GROUPS:
            cols.append((f"{pre}|{g}", lab, x, GRP_W))
            x += GRP_W
        blocks.append((title, x0, x))
    return cols, blocks, x


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    rd = json.loads((OUT / "reading.json").read_text())
    assert rd["lead_groups"]["reproduced_codemap_intervals"], "lead-group intervals not from the existing bootstrap"
    LG = rd["lead_groups"]["per_code"]
    R, m, n = o["results"], o["margins"], o["counts"]["class"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.unicode_minus": True})
    rr = F1.rows(o)
    y, ys, gstart, prev = 0.0, [], {}, None
    for g, c in rr:
        if g != prev:
            if prev is not None:
                y += 1.0
            gstart[g] = y
            prev = g
        ys.append(y)
        y += 1.0
    ys = np.array(ys)
    ylim = (ys.max() + 0.7, -2.6)
    fig, (ax, axc, axh) = plt.subplots(1, 3, figsize=(7.2, 0.165 * len(rr) + 2.5),
                                       gridspec_kw={"width_ratios": [1.0, 0.34, 1.45], "wspace": 0.02})
    # ---- left: ψ̂² with its interval
    ax.set_xscale("symlog", linthresh=F1.LINTHRESH, linscale=1.0)
    for yy, (g, c) in zip(ys, rr):
        P, cl = R[c]["primary"], R[c]["class"]
        col, mk = F1.CLASS_STYLE[cl]
        ax.plot([P["lo"], P["hi"]], [yy, yy], color=col, lw=1.4, solid_capstyle="round", zorder=2)
        ax.scatter([P["T"]], [yy], s=22, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(m["Gamma2"], color=TEXT, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axvline(m["eps2"], color=TEXT, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.set_ylim(ylim)
    ax.set_yticks([])
    ax.set_xlim(-1.05, 1.7)
    ax.set_xticks([-1, -0.1, 0, 0.1, 1])
    ax.set_xticklabels(["\u22121", "\u22120.1", "0", "0.1", "1"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("$\\hat\\psi^2$ on $\\Delta b$, folds 10\u201314 vs 15\u201319\n(symmetric-log axis, linear within "
                  f"\u00b1{F1.LINTHRESH:g})", fontsize=6.5)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    for yy, (g, c) in zip(ys, rr):
        ax.annotate(c, xy=(0.0, yy), xycoords=("axes fraction", "data"), xytext=(-112, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=6.5, color=TEXT)
        ax.annotate(SHORT[c], xy=(0.0, yy), xycoords=("axes fraction", "data"), xytext=(-94, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.0, color=TEXT2)
    for g, y0 in gstart.items():
        ax.annotate(GROUP_LABEL[g], xy=(0.0, y0 - 0.85), xycoords=("axes fraction", "data"), xytext=(-112, 0),
                    textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color=TEXT, fontweight="bold")
    ax.annotate(f"$\\hat\\Gamma^2$ = {m['Gamma2']:.4f}", xy=(m["Gamma2"], -2.0), xytext=(-3, 0),
                textcoords="offset points", ha="right", va="center", fontsize=6)
    ax.annotate(f"$\\varepsilon^2$ = {m['eps2']:.3f}", xy=(m["eps2"], -2.0), xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", fontsize=6)
    # ---- middle: class as a word
    axc.set_xlim(0, 1)
    axc.set_ylim(ylim)
    axc.axis("off")
    for yy, (g, c) in zip(ys, rr):
        axc.text(0.06, yy, R[c]["class"], ha="left", va="center", fontsize=6.2, color=TEXT)
    # legend under the left panel: classes and the two margins
    handles = [Line2D([], [], color=F1.CLASS_STYLE[k][0], marker=F1.CLASS_STYLE[k][1], lw=1.4, markersize=4.5,
                      markeredgecolor="white", label=f"{k} ({n[k]})")
               for k in ("grounded", "ungrounded", "inconclusive", "not identifiable")]
    handles += [Line2D([], [], color=TEXT, lw=0.8, ls=(0, (4, 2)),
                       label=f"$\\hat\\Gamma^2$ = {m['Gamma2']:.4f}: negative-control margin"),
                Line2D([], [], color=TEXT, lw=0.8, ls=(0, (1, 1.5)),
                       label=f"$\\varepsilon^2$ = {m['eps2']:.3f}: clinical margin (HR 10 bpm, QRS width 10 ms)")]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.62, -0.10 * 30 / len(rr)), ncol=1,
                    frameon=False, fontsize=6, handlelength=2.2, title="Primary class (count) and margins",
                    title_fontsize=6, alignment="left")
    leg._legend_box.align = "left"
    # ---- right: per-feature effects
    cols, blocks, width = columns()
    lim = 0.5
    nrm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    for yy, (g, c) in zip(ys, rr):
        Fc = LG[c]
        for k, _, x0, w in cols:
            f = Fc[k]
            z = float(np.clip(f["theta_sd"], -lim, lim))
            axh.add_patch(plt.Rectangle((x0, yy - 0.5), w, 1, facecolor=F1.DIVERGING(nrm(z)), edgecolor="white",
                                        linewidth=0.5))
            if f["q_bh_within_code"] >= Q:
                continue
            ink = "white" if abs(z) > 0.33 else TEXT
            if k in F1.CLINICAL:
                axh.text(x0 + w / 2, yy, F1.fmt_clin(f["theta"]), ha="center", va="center", fontsize=4.6, color=ink)
            else:
                axh.plot(x0 + w / 2, yy, marker="o", markersize=1.8, color=ink, zorder=3, markeredgewidth=0)
    axh.set_xlim(0, width)
    axh.set_ylim(ylim)
    axh.set_yticks([])
    axh.set_xticks([x0 + w / 2 for _, _, x0, w in cols])
    axh.set_xticklabels([lab for _, lab, _, _ in cols], rotation=90, fontsize=5.6)
    axh.xaxis.tick_top()
    axh.tick_params(axis="x", length=0, pad=1)
    for title, x0, x1 in blocks:
        axh.annotate(title, xy=((x0 + x1) / 2, ylim[1]), xycoords="data", xytext=(0, 40), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6, color=TEXT)
    for s_ in axh.spines.values():
        s_.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=F1.DIVERGING, norm=nrm)
    cax = axh.inset_axes([0.25, -0.06 * 30 / len(rr), 0.5, 0.014])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.ax.set_xticklabels(["\u22120.5", "\u22120.25", "0", "0.25", "0.5"])
    cb.set_label("effect in SD of the feature's change (clipped at \u00b10.5)\n"
                 "amplitudes: mean over the lead group, per-recording lead-SD units\n"
                 "marks: BH q < 0.05 within the code over its 18 features\n"
                 "(numbers in bpm or ms; a dot for the other features)", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.6, length=2)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    fig.savefig(OUT / "fig_codemap_v2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_codemap_v2.pdf")


if __name__ == "__main__":
    main()
