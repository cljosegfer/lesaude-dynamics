#!/usr/bin/env python3
"""
Per-code map on b: figure v4 and readout table v2 (plan revision 21; figures and text only, the experiment phase is
closed). v1-v3, tab_codemap.tex, codemap_numbers.tex, codemap.json and reading.json are read, never written.

Changes from v3:
  - PR is dropped from the heatmap. The machine measurements fill a missing P onset with the median PR
    (gonogo/part1/measurements.py:110-111; 159 ms, 13.3% of ECGs), so PR changes mix measured and imputed values. The m
    block is QRSd and QTc. The marks are reading.json's BH q < 0.05 within the code over its 18 features (PR included);
    nothing is recomputed.
  - Group labels, display only (outputs/phase05/freeze/label_sets.json is frozen): "Ambiguous circulatory" and "Other
    circulatory", since I69, I73, I82, I85, I87 and I95 are circulatory, not cardiac.
  - Legend split: class markers, Γ̂², ε² and the mark explanation under the forest panel; abbreviations and colorbar
    under the heatmap.
  - 7.0 x 5.5 in at final size; every text >= 7 pt and inside the page (checked after drawing); a −0.1 tick on the
    symmetric-log axis (the forest panel takes the width the PR column freed).
  - I25 is written "Chronic ischemic heart disease" if that fits in v3's name column, else "Chronic ischemic HD" (decided
    by measuring the text; printed).

  tab_codemap_v2.tex  tab_codemap.tex with the same numbers; the top feature is chosen among the readout features other
                      than PR (same rule: largest |effect| in SD units of the feature's change), the two circulatory group
                      labels, and the caption's top-feature sentence. The other group labels are kept as in v1.

Nothing is estimated and nothing is compiled.

Run:
  python -I gonogo/codemap/figure_v4.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "codemap"))
import figure as F1  # noqa: E402  (palette, class styles, symlog threshold, table helpers)
import figure_v3 as F3  # noqa: E402  (short names, lead groups, v3 layout)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = F1.OUT
TEXT, TEXT2, GRID = F1.TEXT, F1.TEXT2, F1.GRID
FS = 7.0
W_IN, H_IN = 7.0, 5.5
RENAME = {"ambiguous": "Ambiguous circulatory", "other cardiac": "Other circulatory"}
GROUP_LABEL = dict(F3.GROUP_LABEL, **RENAME)
TABLE_GROUP_LABEL = dict(F1.GROUP_LABEL, **RENAME)
PR = "pr (m)"
MEAS = [(k, lab) for k, lab in F3.MEAS if k != PR]
I25_LONG, I25_SHORT = "Chronic ischemic heart disease", "Chronic ischemic HD"
# layout, inches: v3's name column; the forest panel takes the width of the dropped PR column
TOP, BOTTOM = 0.38, 1.02
X_CODE, X_NAME, X_FOREST = F3.X_CODE, F3.X_NAME, F3.X_FOREST
FREED = F3.MW
W_FOREST = F3.W_FOREST + FREED
X_CLASS = F3.X_CLASS + FREED
X_HEAT = F3.X_HEAT + FREED
MW, GW, GAP = F3.MW, F3.GW, F3.GAP
NAME_PAD = 0.04                          # a name must end this far left of the forest panel
LINE = 0.125                             # legend line spacing
BASE = 0.033                             # legend text baseline below the line's marker
Q = 0.05


def columns():
    cols, blocks, x = [], [], 0.0
    for k, lab in MEAS:
        cols.append((k, lab, x, MW))
        x += MW
    for pre, title in F3.BLOCKS:
        x += GAP
        x0 = x
        for g, lab in F3.GROUPS:
            cols.append((f"{pre}|{g}", lab, x, GW))
            x += GW
        blocks.append((title, x0, x))
    return cols, blocks, x


def rect(x, y, w, h):
    return [x / W_IN, y / H_IN, w / W_IN, h / H_IN]


def inch_axes(fig, x0, y0, w, h):
    """An invisible axes whose data coordinates are page inches."""
    a = fig.add_axes(rect(x0, y0, w, h))
    a.set_xlim(x0, x0 + w)
    a.set_ylim(y0, y0 + h)
    a.axis("off")
    return a


def text_width_in(fig, s, **kw):
    t = fig.text(0, 0, s, fontsize=FS, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def figure(o, rd):
    assert rd["lead_groups"]["reproduced_codemap_intervals"]
    LG = rd["lead_groups"]["per_code"]
    R, m, n = o["results"], o["margins"], o["counts"]["class"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "pdf.fonttype": 42, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.unicode_minus": True, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "legend.fontsize": FS, "axes.labelsize": FS})
    rows, labels, y = [], [], 0
    for g, cs in o["groups"].items():
        labels.append((g, y))
        y += 1
        for c in cs:
            rows.append((g, c, y))
            y += 1
    ylim = (y - 0.5, -0.5)
    fig = plt.figure(figsize=(W_IN, H_IN))
    rows_h = H_IN - TOP - BOTTOM

    # ---- I25's name: the long form only if it fits in v3's name column
    names = dict(F3.SHORT)
    room = X_FOREST - X_NAME - NAME_PAD
    w_long = text_width_in(fig, I25_LONG)
    w_others = max(text_width_in(fig, s) for c, s in names.items() if c != "I25")
    names["I25"] = I25_LONG if w_long <= room else I25_SHORT
    i25 = {"long_width_in": round(w_long, 3), "room_in": round(room, 3), "widest_other_name_in": round(w_others, 3),
           "used": names["I25"]}
    print(f"I25: '{I25_LONG}' is {w_long:.2f} in; room in v3's name column {room:.2f} in "
          f"(widest other name {w_others:.2f} in) -> '{names['I25']}'")

    ax = fig.add_axes(rect(X_FOREST, BOTTOM, W_FOREST, rows_h))
    cols, blocks, width = columns()
    assert abs(X_HEAT + width - F3.X_HEAT - F3.columns()[2]) < 1e-9          # right edge as in v3
    axh = fig.add_axes(rect(X_HEAT, BOTTOM, width, rows_h))
    lab_tr = blended_transform_factory(fig.dpi_scale_trans, ax.transData)    # x in inches, y in row units

    # ---- labels column
    for g, yy in labels:
        fig.text(X_CODE, yy, GROUP_LABEL[g], transform=lab_tr, ha="left", va="center", fontsize=FS, fontweight="bold")
    for g, c, yy in rows:
        fig.text(X_CODE, yy, c, transform=lab_tr, ha="left", va="center", fontsize=FS, color=TEXT)
        fig.text(X_NAME, yy, names[c], transform=lab_tr, ha="left", va="center", fontsize=FS, color=TEXT2)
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
    ax.set_xticks([-1, -0.1, 0, 0.1, 1])
    ax.set_xticklabels(["\u22121", "\u22120.1", "0", "0.1", "1"], fontsize=FS)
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

    # ---- legend under the forest panel: classes, margins, marks
    left_w = X_HEAT - 0.08
    axf = inch_axes(fig, 0.0, 0.0, left_w, BOTTOM - 0.30)
    ys = [BOTTOM - 0.42 - LINE * i for i in range(5)]
    x2 = X_CODE + 1.55
    for (cl, x), yy in zip((("grounded", X_CODE), ("ungrounded", x2), ("inconclusive", X_CODE),
                            ("not identifiable", x2)), (ys[0], ys[0], ys[1], ys[1])):
        col, mk = F1.CLASS_STYLE[cl]
        axf.plot([x, x + 0.22], [yy, yy], color=col, lw=1.3)
        axf.scatter([x + 0.11], [yy], s=18, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=3)
        axf.text(x + 0.30, yy - BASE, f"{cl} ({n[cl]})", ha="left", va="baseline", fontsize=FS)
    axf.plot([X_CODE, X_CODE + 0.22], [ys[2]] * 2, color=TEXT, lw=0.8, ls=(0, (4, 2)))
    axf.text(X_CODE + 0.30, ys[2] - BASE, f"$\\hat\\Gamma^2$ = {m['Gamma2']:.4f}: negative-control margin", ha="left",
             va="baseline", fontsize=FS)
    axf.plot([X_CODE, X_CODE + 0.22], [ys[3]] * 2, color=TEXT, lw=0.8, ls=(0, (1, 1.5)))
    axf.text(X_CODE + 0.30, ys[3] - BASE, f"$\\varepsilon^2$ = {m['eps2']:.3f}: clinical margin (HR 10 bpm, QRSw 10 ms)",
             ha="left", va="baseline", fontsize=FS)
    axf.plot([X_CODE + 0.11], [ys[4]], marker="o", markersize=2.2, color=TEXT, markeredgewidth=0)
    axf.text(X_CODE + 0.30, ys[4] - BASE, "number (bpm or ms) or dot: BH q < 0.05 within the code", ha="left",
             va="baseline", fontsize=FS)

    # ---- legend under the heatmap: colorbar, abbreviations
    axr = inch_axes(fig, X_HEAT, 0.0, W_IN - X_HEAT, BOTTOM - 0.05)
    cb_x0 = X_HEAT + 1.32
    cax = fig.add_axes(rect(cb_x0, 0.79, W_IN - 0.12 - cb_x0, 0.07))
    sm = plt.cm.ScalarMappable(cmap=F1.DIVERGING, norm=nrm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.ax.set_xticklabels(["\u22120.5", "\u22120.25", "0", "0.25", "0.5"], fontsize=FS)
    cb.ax.tick_params(length=2, pad=1.5)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    axr.text(cb_x0 - 0.06, 0.825, "effect (SD of the change)", ha="right", va="center", fontsize=FS)
    for i, s in enumerate(("HR heart rate; RRi RR irregularity; QRSw QRS width",
                           "from m: QRSd QRS duration; QTc (Bazett)",
                           "amp. amplitude; Inf II, III, aVF",
                           "Lat I, aVL, V5, V6; Ant V1\u2013V4")):
        axr.text(X_HEAT, 0.52 - LINE * i - BASE, s, ha="left", va="baseline", fontsize=FS, color=TEXT)

    # ---- checks: every text >= 7 pt and inside the page, legends in their columns; report overlapping texts
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    page = matplotlib.transforms.Bbox.from_bounds(0, 0, W_IN * dpi, H_IN * dpi)
    boxes, sizes = [], []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        assert t.get_fontsize() >= FS - 1e-9, (t.get_text(), t.get_fontsize())
        sizes.append(t.get_fontsize())
        bb = t.get_window_extent(r)
        assert page.x0 - 0.5 <= bb.x0 and bb.x1 <= page.x1 + 0.5 and page.y0 - 0.5 <= bb.y0 and bb.y1 <= page.y1 + 0.5, \
            ("outside the page", t.get_text(), bb)
        if t.axes is axf:
            assert bb.x1 <= (X_HEAT - 0.02) * dpi, ("forest legend runs under the heatmap", t.get_text())
        if t.axes is axr:
            assert bb.x0 >= (X_HEAT - 0.01) * dpi, ("heatmap legend runs left of the heatmap", t.get_text())
        boxes.append((t.get_text(), bb))
    clash = [(a, b) for i, (a, ba) in enumerate(boxes) for (b, bbb) in boxes[i + 1:]
             if ba.overlaps(bbb) and ba.intersection(ba, bbb).width > 1 and ba.intersection(ba, bbb).height > 1]
    print(f"{len(boxes)} texts, min font {min(sizes):g} pt, all inside {W_IN} x {H_IN} in; "
          f"overlapping pairs: {clash or 'none'}")
    fig.savefig(OUT / "fig_codemap_v4.pdf")
    plt.close(fig)
    print("wrote", OUT / "fig_codemap_v4.pdf")
    return {"size_in": [W_IN, H_IN], "min_font_pt": min(sizes), "n_texts": len(boxes), "overlaps": clash, "I25": i25}


def top_feature(x):
    """Largest |effect| in SD units of the feature's change, PR excluded (codemap.py's top3 rule otherwise)."""
    return sorted((f for f in x["features"] if f["feature"] != PR), key=lambda f: -abs(f["theta_sd"]))[0]


def table_v2(o):
    R = o["results"]
    unit = lambda f: "" if f["unit"] == "unitless" else ("\\,SD$_\\mathrm{lead}$" if f["unit"] == "lead SD"
                                                         else f"\\,{f['unit']}")
    digits = lambda f: 2 if f["unit"] in ("lead SD", "unitless") else 1
    feat = lambda f: (f"{F1.display_name(f['feature'])} {'$+$' if f['theta'] >= 0 else '$-$'}"
                      f"{abs(f['theta']):.{digits(f)}f}{unit(f)}")
    changed = []
    L = ["% GENERATED by gonogo/codemap/figure_v4.py from outputs/codemap/codemap.json (plan revision 21); do not edit.",
         "% Version 2 of tab_codemap.tex (kept): same numbers; top feature chosen without PR (m imputes a missing P onset",
         "% with the median PR); group labels 'Ambiguous circulatory' and 'Other circulatory'. Macros in",
         "% codemap_numbers.tex. Needs booktabs.",
         "\\begin{table*}[t]",
         "\\caption{Per-code map on $b$. $\\hat\\psi^2$ with its bias-corrected 95\\% interval on folds 10--14 against "
         "15--19 (state $[b,m]$, $Z=z+\\mathcal{A}$, clean subset); onsets over all folds; $q$: Benjamini--Hochberg "
         "over the CRT $p$-values within each group; $R_c$: identifiability ratio "
         "$\\sum(a-\\hat\\pi)^2/\\sum(a-\\bar a)^2$. Classes: G grounded (lower bound $>\\hat\\Gamma^2=\\CodemapGammaSq$ "
         "and $q<0.05$), U ungrounded (upper bound $<\\varepsilon^2=\\CodemapEpsSq$, which bounds the effects on heart "
         "rate and QRS width only), I inconclusive, N not identifiable ($R_c<\\CodemapRcThreshold$). Sensitivity "
         "analyses: P pooled folds 0--9 against 10--19 (includes the selection folds), B 0.5c percentile bootstrap "
         "($\\hat\\Gamma^2=\\CodemapGammaSqBoot$), 2$\\delta$ doubled clinical thresholds "
         "($\\varepsilon^2=\\CodemapEpsSqTwoDelta$). Top feature: the largest effect in SD units of the feature's "
         "change among the readout features other than PR, shown in its own unit; PR is not used because the machine "
         "measurements fill a missing P onset with the median PR. Per-lead amplitudes are in per-recording lead-SD "
         "units.}",
         "\\label{tab:codemap}", "\\small", "\\begin{tabular}{lrrlrcccc l}", "\\toprule",
         "Code & Onsets & $R_c$ & $\\hat\\psi^2$ [95\\% CI] & $q$ & Class & P & B & 2$\\delta$ & Top feature \\\\",
         "\\midrule"]
    first = True
    for g, cs in o["groups"].items():
        if not first:
            L.append("\\addlinespace")
        first = False
        L.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{TABLE_GROUP_LABEL[g]}}}}} \\\\")
        for c in cs:
            x, P = R[c], R[c]["primary"]
            t_old, t_new = x["top3"][0], top_feature(x)
            if t_old["feature"] != PR:
                assert t_old["feature"] == t_new["feature"]
            else:
                changed.append({"code": c, "v1": feat(t_old), "v2": feat(t_new), "v2_ci95": t_new["ci95"],
                                "v2_theta_sd": t_new["theta_sd"]})
            onsets = f"{P['n_onsets_all']:,}".replace(",", "{,}")
            L.append(f"{c} & {onsets} & {P['R_c']:.2f} & {F1.tex_num(P['T'])} [{F1.tex_num(P['lo'])}, "
                     f"{F1.tex_num(P['hi'])}] & {P['q']:.3f} & {F1.CLASS_ABBR[x['class']]} & "
                     f"{F1.CLASS_ABBR[x['class_pooled']]} & {F1.CLASS_ABBR[x['class_bootstrap']]} & "
                     f"{F1.CLASS_ABBR[x['class_2delta']]} & {feat(t_new)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "tab_codemap_v2.tex").write_text("\n".join(L) + "\n")
    for ch in changed:
        lo, hi = ch["v2_ci95"]
        print(f"top feature changed: {ch['code']}: {ch['v1']}  ->  {ch['v2']} [{lo:.2f}, {hi:.2f}]")
    print("wrote", OUT / "tab_codemap_v2.tex")
    return changed


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    rd = json.loads((OUT / "reading.json").read_text())
    figure(o, rd)
    table_v2(o)


if __name__ == "__main__":
    main()
