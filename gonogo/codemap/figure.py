#!/usr/bin/env python3
"""
Per-code map on b (plan revision 21): figure, LaTeX table and number macros, from outputs/codemap/codemap.json.

  fig_codemap.pdf      vector, two panels sharing the code rows (grouped by role):
                       left   ψ̂² with its interval (primary: folds 10-14 vs 15-19, corrected inference) on a
                              symmetric-log axis, lines at Γ̂² and ε², marker colour and shape by class, class written
                       right  per-feature effects: colour = θ in SD units of the feature's change (diverging, clipped);
                              numbers in bpm / ms where the 95% interval excludes 0; dot = interval excludes 0
  tab_codemap.tex      table* for the paper (booktabs), generated; do not edit
  codemap_numbers.tex  \\newcommand macros, generated; do not edit
Nothing is compiled. The writing session copies the three files into paper/.

Run:
  python -I gonogo/codemap/figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "codemap"
# Classes: the first three validated categorical slots of the reference palette, inconclusive in neutral gray
CLASS_STYLE = {"grounded": ("#257de0", "o"), "ungrounded": ("#f47230", "s"), "not identifiable": ("#00b894", "D"),
               "inconclusive": ("#8a8a8a", "o")}
CLASS_ABBR = {"grounded": "G", "ungrounded": "U", "inconclusive": "I", "not identifiable": "N"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b42324"])
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MEAS_COLS = [("hr", "HR (bpm)"), ("rr_irr", "RR irregularity"), ("qrs_width", "QRS width (ms)"), ("pr (m)", "PR (ms) [m]"),
             ("qrs duration (m)", "QRS duration (ms) [m]"), ("qtc (m)", "QTc (ms) [m]")]
LEAD_BLOCKS = [("qrs", "QRS amplitude"), ("st", "ST"), ("t", "T")]
CLINICAL = {"hr", "qrs_width", "pr (m)", "qrs duration (m)", "qtc (m)"}
MEAS_W, LEAD_W, GAP = 2.5, 1.0, 0.6
LINTHRESH = 0.03
GROUP_LABEL = {"positive": "Positive controls", "ambiguous": "Ambiguous cardiac", "other cardiac": "Other cardiac",
               "C1": "C1 validation controls", "literature (R)": "Literature tier (R)"}


def rows(o):
    out = []
    for g, cs in o["groups"].items():
        out += [(g, c) for c in cs]
    return out


def columns():
    """Heatmap columns: (feature key, label, left edge, width); the measurements wider so that their numbers fit."""
    cols, x = [], 0.0
    for k, lab in MEAS_COLS:
        cols.append((k, lab, x, MEAS_W))
        x += MEAS_W
    blocks = []
    for pre, title in LEAD_BLOCKS:
        x += GAP
        x0 = x
        for l in LEADS:
            cols.append((f"{pre}_{l}", l, x, LEAD_W))
            x += LEAD_W
        blocks.append((title, x0, x))
    return cols, blocks, x


def fmt_clin(v):
    t = f"{abs(v):.0f}" if abs(v) >= 9.5 else f"{abs(v):.1f}"
    return ("+" if v >= 0 else "\u2212") + t


def figure(o):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.unicode_minus": True})
    R, m, n = o["results"], o["margins"], o["counts"]["class"]
    rr = rows(o)
    y, ys, gstart, prev = 0.0, [], {}, None                      # y positions with a gap between groups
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
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(7.0, 0.165 * len(rr) + 2.3),
                                  gridspec_kw={"width_ratios": [1.0, 1.9], "wspace": 0.10})
    # ---- left: ψ̂² with its interval
    ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=1.0)
    for yy, (g, c) in zip(ys, rr):
        P, cl = R[c]["primary"], R[c]["class"]
        col, mk = CLASS_STYLE[cl]
        ax.plot([P["lo"], P["hi"]], [yy, yy], color=col, lw=1.4, solid_capstyle="round", zorder=2)
        ax.scatter([P["T"]], [yy], s=22, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(m["Gamma2"], color=TEXT, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axvline(m["eps2"], color=TEXT, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.set_ylim(ylim)
    ax.set_yticks(ys)
    ax.set_yticklabels([c for _, c in rr])
    ax.set_xlim(-1.05, 1.7)
    ax.set_xticks([-1, -0.1, 0, 0.1, 1])
    ax.set_xticklabels(["\u22121", "\u22120.1", "0", "0.1", "1"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("$\\hat\\psi^2$ on $\\Delta b$, folds 10\u201314 vs 15\u201319\n(symmetric-log axis, linear within "
                  f"\u00b1{LINTHRESH:g})", fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=2)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    for yy, (g, c) in zip(ys, rr):
        ax.annotate(CLASS_ABBR[R[c]["class"]], xy=(1.0, yy), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5, color=TEXT)
    for g, y0 in gstart.items():
        ax.annotate(GROUP_LABEL[g], xy=(0.0, y0 - 0.85), xycoords=("axes fraction", "data"), xytext=(-24, 0),
                    textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color=TEXT, fontweight="bold")
    ax.annotate(f"$\\hat\\Gamma^2$ = {m['Gamma2']:.4f}", xy=(m["Gamma2"], -2.0), xytext=(-3, 0), textcoords="offset points",
                ha="right", va="center", fontsize=6)
    ax.annotate(f"$\\varepsilon^2$ = {m['eps2']:.3f}", xy=(m["eps2"], -2.0), xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", fontsize=6)
    handles = [Line2D([], [], color=CLASS_STYLE[k][0], marker=CLASS_STYLE[k][1], lw=1.4, markersize=4.5,
                      markeredgecolor="white", label=f"{CLASS_ABBR[k]} {k} ({n[k]})")
               for k in ("grounded", "ungrounded", "inconclusive", "not identifiable")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.12, -0.095 * 30 / len(rr)), ncol=2,
              frameon=False, fontsize=6, handlelength=1.6, columnspacing=0.8, title="Class (primary)",
              title_fontsize=6, alignment="left")
    # ---- right: per-feature effects
    cols, blocks, width = columns()
    lim = 0.5
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    for yy, (g, c) in zip(ys, rr):
        F = {f["feature"]: f for f in R[c]["features"]}
        for k, _, x0, w in cols:
            f = F[k]
            z = float(np.clip(f["theta_sd"], -lim, lim))
            axh.add_patch(plt.Rectangle((x0, yy - 0.5), w, 1, facecolor=DIVERGING(norm(z)), edgecolor="white",
                                        linewidth=0.5))
            if not f["excludes_0"]:
                continue
            ink = "white" if abs(z) > 0.33 else TEXT
            if k in CLINICAL:
                axh.text(x0 + w / 2, yy, fmt_clin(f["theta"]), ha="center", va="center", fontsize=4.4, color=ink)
            else:
                axh.plot(x0 + w / 2, yy, marker="o", markersize=1.5, color=ink, zorder=3, markeredgewidth=0)
    axh.set_xlim(0, width)
    axh.set_ylim(ylim)
    axh.set_yticks([])
    axh.set_xticks([x0 + w / 2 for _, _, x0, w in cols])
    axh.set_xticklabels([lab for _, lab, _, _ in cols], rotation=90, fontsize=5.4)
    axh.xaxis.tick_top()
    axh.tick_params(axis="x", length=0, pad=1)
    for title, x0, x1 in blocks:
        axh.annotate(title, xy=((x0 + x1) / 2, ylim[1]), xycoords="data", xytext=(0, 17),
                     textcoords="offset points", ha="center", va="bottom", fontsize=6, color=TEXT)
    for s_ in axh.spines.values():
        s_.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm)
    cax = axh.inset_axes([0.30, -0.06 * 30 / len(rr), 0.40, 0.014])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.ax.set_xticklabels(["\u22120.5", "\u22120.25", "0", "0.25", "0.5"])
    cb.set_label("effect in SD of the feature's change (clipped at \u00b10.5)\n"
                 "per-lead QRS, ST and T in per-recording lead-SD units\n"
                 "numbers: bpm or ms; dot: 95% interval excludes 0", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.6, length=2)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)                               # keep the PDF fully vector
    cb.solids.set_edgecolor("face")                               # no seams between the vector slices
    fig.savefig(OUT / "fig_codemap.pdf", bbox_inches="tight")
    plt.close(fig)


def tex_num(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$") if x < 0 else f"{x:.{d}f}"


def display_name(feature):
    """Clinical display name of a readout feature (true lead names already applied)."""
    fixed = {"hr": "HR", "rr_irr": "RR irregularity", "qrs_width": "QRS width", "pr (m)": "PR",
             "qrs duration (m)": "QRS duration", "qtc (m)": "QTc"}
    if feature in fixed:
        return fixed[feature]
    pre, lead = feature.split("_", 1)
    return {"qrs": "QRS ampl.", "st": "ST", "t": "T"}[pre] + " " + lead


def table(o):
    R = o["results"]
    unit = lambda f: "" if f["unit"] == "unitless" else ("\\,SD$_\\mathrm{lead}$" if f["unit"] == "lead SD"
                                                         else f"\\,{f['unit']}")
    digits = lambda f: 2 if f["unit"] in ("lead SD", "unitless") else 1
    feat = lambda f: (f"{display_name(f['feature'])} {'$+$' if f['theta'] >= 0 else '$-$'}"
                      f"{abs(f['theta']):.{digits(f)}f}{unit(f)}")
    L = ["% GENERATED by gonogo/codemap/figure.py from outputs/codemap/codemap.json (plan revision 21); do not edit.",
         "% Values are those of outputs/codemap/codemap.md; macros in codemap_numbers.tex. Needs booktabs.",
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
         "change, shown in its own unit; per-lead amplitudes are in per-recording lead-SD units.}",
         "\\label{tab:codemap}", "\\small", "\\begin{tabular}{lrrlrcccc l}", "\\toprule",
         "Code & Onsets & $R_c$ & $\\hat\\psi^2$ [95\\% CI] & $q$ & Class & P & B & 2$\\delta$ & Top feature \\\\",
         "\\midrule"]
    first = True
    for g, cs in o["groups"].items():
        if not first:
            L.append("\\addlinespace")
        first = False
        L.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{GROUP_LABEL[g]}}}}} \\\\")
        for c in cs:
            x, P = R[c], R[c]["primary"]
            onsets = f"{P['n_onsets_all']:,}".replace(",", "{,}")
            L.append(f"{c} & {onsets} & {P['R_c']:.2f} & {tex_num(P['T'])} [{tex_num(P['lo'])}, {tex_num(P['hi'])}] & "
                     f"{P['q']:.3f} & {CLASS_ABBR[x['class']]} & {CLASS_ABBR[x['class_pooled']]} & "
                     f"{CLASS_ABBR[x['class_bootstrap']]} & {CLASS_ABBR[x['class_2delta']]} & {feat(x['top3'][0])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "tab_codemap.tex").write_text("\n".join(L) + "\n")


def macro_name(code):
    words = "Zero One Two Three Four Five Six Seven Eight Nine".split()
    return "".join(words[int(ch)] if ch.isdigit() else ch for ch in code)


def numbers(o):
    R, m, n = o["results"], o["margins"], o["counts"]
    L = ["% =============================================================================",
         "% Numbers of the per-code map on b (plan revision 21).",
         "% GENERATED by gonogo/codemap/figure.py from outputs/codemap/codemap.json; do not edit.",
         "% Frozen label sets: outputs/phase05/freeze/label_sets.json, SHA-256 " + o["settings"]["frozen_sha256"] + ".",
         "% Values are text-mode strings (minus written $-$).",
         "% =============================================================================",
         f"\\newcommand{{\\CodemapGammaSq}}{{{m['Gamma2']:.4f}}}      % b's margin, corrected inference (revision 20 (d))",
         f"\\newcommand{{\\CodemapGammaSqBoot}}{{{m['Gamma2_boot']:.4f}}}  % b's 0.5c margin, percentile bootstrap",
         f"\\newcommand{{\\CodemapEpsSq}}{{{m['eps2']:.4f}}}        % max(min_k eps_k^2, Gamma^2)",
         f"\\newcommand{{\\CodemapEpsSqHR}}{{{m['eps_k']['hr']:.4f}}}      % eps_k^2, heart rate, delta = 10 bpm",
         f"\\newcommand{{\\CodemapEpsSqQRS}}{{{m['eps_k']['qrs_width']:.4f}}}     % eps_k^2, qrs_width (proxy), delta = 10 ms",
         f"\\newcommand{{\\CodemapEpsSqTwoDelta}}{{{m['eps2_2delta']:.4f}}}  % eps^2 with 2 delta",
         f"\\newcommand{{\\CodemapEpsSqPooled}}{{{m['eps2_pooled']:.4f}}}   % eps^2 from the pooled metric",
         f"\\newcommand{{\\CodemapDeltaHR}}{{10}}   % bpm", f"\\newcommand{{\\CodemapDeltaQRS}}{{10}}  % ms",
         f"\\newcommand{{\\CodemapRcThreshold}}{{0.1}}  % not identifiable if R_c < 0.1",
         f"\\newcommand{{\\CodemapNCodes}}{{{len(R)}}}"]
    names = {"class": "", "class_pooled": "Pooled", "class_bootstrap": "Boot", "class_2delta": "TwoDelta"}
    for key, suf in names.items():
        for cl, v in n[key].items():
            L.append(f"\\newcommand{{\\CodemapN{cl.title().replace(' ', '')}{suf}}}{{{v}}}")
    for c, x in R.items():
        P, nm = x["primary"], macro_name(c)
        L += [f"\\newcommand{{\\CodemapPsi{nm}}}{{{tex_num(P['T'])}}}",
              f"\\newcommand{{\\CodemapLo{nm}}}{{{tex_num(P['lo'])}}}",
              f"\\newcommand{{\\CodemapHi{nm}}}{{{tex_num(P['hi'])}}}",
              f"\\newcommand{{\\CodemapRc{nm}}}{{{P['R_c']:.2f}}}",
              f"\\newcommand{{\\CodemapClass{nm}}}{{{x['class']}}}"]
    (OUT / "codemap_numbers.tex").write_text("\n".join(L) + "\n")


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    figure(o)
    table(o)
    numbers(o)
    print("wrote", OUT / "fig_codemap.pdf", OUT / "tab_codemap.tex", OUT / "codemap_numbers.tex")


if __name__ == "__main__":
    main()
