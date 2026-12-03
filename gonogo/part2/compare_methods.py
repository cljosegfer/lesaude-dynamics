"""
Comparison of the Methods Run So Far (Plan Revisions 16-17)
============================================================
One table and one figure: UC false grounding (primary C2 metric: share of UC codes at or above the draw's G-vs-U F1
threshold) against the confounding strength γ of the latent sweep, one curve per method (oracle, Part 1 estimator,
baseline 1, baseline 2), plus the semi-synthetic b results at γ_mix 0 and 1, the G-vs-U AUROC, the U-code floor, the GC
effect bias, the invalid fits, and the C2 reading on b.

Revision 17
-----------
- Collapse criterion: a fit is invalid if ||θ_f|| < 1e-4 ||θ_g|| (only where an action-free head g exists) or if every
  flip score is exactly 0. Invalid fits are listed and excluded before any scoring, and counted per configuration.
- Baseline 2 = the decoupled-AdamW run (outputs/part2/baseline2_adamw); the Adam run (outputs/part2/baseline2) is
  superseded. Baseline 1's C2 entry stays its Adam run; its AdamW rerun (outputs/part2/baseline1_adamw) is a sensitivity
  analysis excluded from C2.
- Figure: no legend (end labels), no C2 reference lines, and shaded bands (range and IQR) for the latent γ that gives
  the same adjusted |Δp| (plan 2.4 model) as each of the 25 real codes, with lines at their median and at the
  semi-synthetic driver's γ (revision 19; driver_band_dp, from outputs/part2/compare/driver_delta_p.json). Revision 17's
  band, ln 2.4 to ln 10, is superseded: its 2.4 was a misread section number "(2.4)", not an odds ratio (I48's onset
  odds ratio into ED-only stays is 0.13; revision 18), and revision 18's |ln OR| band is superseded by revision 19.

Output: outputs/part2/compare/{table.md, table.csv, invalid_fits.csv, uc_vs_gamma.png, compare.json};
        outputs/part2/baseline2_adamw/summary.md, outputs/part2/baseline1_adamw/summary.md

python -I gonogo/part2/compare_methods.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gonogo" / "part2"))
import baseline1 as b1  # noqa: E402

P2 = ROOT / "outputs" / "part2"
OUT = P2 / "compare"
GAMMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
BAND_REV17 = (float(np.log(2.4)), float(np.log(10.0)))    # revision 17, SUPERSEDED (misread "(2.4)", revision 18)


def driver_band():
    """Revision 18 band, SUPERSEDED by revision 19 (wrong scale: |ln OR| ignores direction, while the bias scales with
    Δp, bounded by q for codes that avoid the context). Kept for the record."""
    a = pd.read_csv(P2 / "compare" / "driver_band.csv")["abs_ln_OR"].values
    q = np.percentile(a, [0, 25, 50, 75, 100])
    return {"min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]), "max": float(q[4]),
            "n": int(len(a))}


def driver_band_dp():
    """Revision 19: latent γ with the same |Δp| (adjusted, plan 2.4 model) as each of the 25 real codes, and the
    semi-synthetic driver's γ (outputs/part2/compare/driver_delta_p.json, gonogo/part2/driver_delta_p.py)."""
    j = json.loads((P2 / "compare" / "driver_delta_p.json").read_text())
    return {**j["summary"]["gamma_eq_adj"], "semi": j["semisynthetic_driver"]["gamma_eq"], "q": j["latent_q"],
            "dp_semi": j["semisynthetic_driver"]["dp"]}


FIG_METHODS = ("oracle", "part1", "baseline1", "baseline2")
LABEL = {"oracle": "Oracle", "part1": "Part 1 estimator", "baseline1": "Baseline 1",
         "baseline2": "Baseline 2", "baseline1_adamw": "Baseline 1, AdamW"}
LONG = {"oracle": "Oracle", "part1": "Part 1 estimator", "baseline1": "Baseline 1 (monolithic head; Adam, C2 entry)",
        "baseline2": "Baseline 2 (AD-JEPA centering; AdamW, C2 entry)",
        "baseline1_adamw": "Baseline 1, AdamW (sensitivity; excluded from C2)"}
# reference categorical palette, slots 1-4 in fixed order (dataviz skill, palette.md; adjacent pairlist, light mode)
COLOR = {"baseline1": "#257de0", "baseline2": "#f47230", "part1": "#00b894", "oracle": "#f2a600"}
MARKER = {"baseline1": "o", "baseline2": "s", "part1": "^", "oracle": "D"}


# ------------------------------------------------------------------------------------------------ rows
def npz_rows(files, method):
    """Scored rows of the valid fits, and the list of invalid fits (revision 17 criterion)."""
    invalid = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        S = z["S_obs"]
        flags = z["invalid"] if "invalid" in z.files else np.array([bool(np.all(S[s] == 0)) for s in range(S.shape[0])])
        for s in range(S.shape[0]):
            if flags[s]:
                invalid.append({"method": method, "file": f.name, "seed": s,
                                "f_norm": float(z["f_norm"][s]) if "f_norm" in z.files else np.nan,
                                "g_norm": float(z["g_norm"][s]) if "g_norm" in z.files else np.nan,
                                "all_flips_zero": bool(np.all(S[s] == 0))})
    df = b1.score_rows(files)
    bad = {(r["file"], r["seed"]) for r in invalid}
    df = df[[(f, s) not in bad for f, s in zip(df.file, df.seed)]].copy()
    df["draw"] = df.file.str.extract(r"draw(\d+)_")[0].astype(int)
    df["gamma"] = df.file.str.extract(r"_g([\d.]+)\.npz")[0].astype(float)
    n_fits = {}
    for f in files:
        g = float(f.name.split("_g")[1].replace(".npz", ""))
        n_fits[g] = n_fits.get(g, 0) + np.load(f, allow_pickle=True)["S_obs"].shape[0]
    counts = {g: f"{sum(1 for r in invalid if float(r['file'].split('_g')[1].replace('.npz', '')) == g)}/{n}"
              for g, n in sorted(n_fits.items())}
    return df.rename(columns={"auc_G_vs_U": "auc"}), invalid, counts


def boot_ci(per_draw, n_boot=10000, seed=0):
    v = np.asarray(per_draw, float)
    if len(v) == 0:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n_boot, len(v))).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarize(df, by="gamma"):
    """Per γ: UC / U / G above the F1 threshold, AUROC (mean over draw x seed), GC bias median, UC draw-bootstrap CI."""
    out = {}
    for g, x in df.groupby(by):
        uc = x[x.kind == "UC"]
        out[float(g)] = {"UC": float(uc.above_f1.mean()), "U": float(x[x.kind == "U"].above_f1.mean()),
                         "G": float(x[x.kind == "G"].above_f1.mean()),
                         "AUROC": float(x.groupby(["draw", "seed"]).auc.first().mean()),
                         "GC_bias": float(x[x.kind == "GC"].bias.median()),
                         "UC_ci": boot_ci(uc.groupby("draw").above_f1.mean().values), "draws": int(x.draw.nunique()),
                         "fits": int(x.groupby(["draw", "seed"]).ngroups)}
    return out


def part1_oracle_b():
    """Part 1 and oracle on b from the rev-12 sweep (single-code injections), same F1 reading."""
    df = pd.read_csv(P2 / "semisynth" / "sweep_rows.csv")
    rows = []
    for (est, dr), x in df.groupby(["estimator", "draw"]):
        g, u = x[x.kind == "G"]["T"].values, x[x.kind == "U"]["T"].values
        thr = b1.f1_threshold(g, u)
        auc = roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(u))], np.r_[g, u])
        for r in x.itertuples():
            gm = r.gamma_mix if r.kind in ("UC", "GC") else np.nan
            for gg in ((0.0, 1.0) if np.isnan(gm) else (gm,)):
                rows.append({"method": est, "draw": dr, "seed": 0, "gamma": gg, "kind": r.kind, "above_f1": r.T >= thr,
                             "auc": auc, "bias": np.sqrt(max(r.T, 0) / r.psi2_true) if r.psi2_true > 0 else np.nan})
    d = pd.DataFrame(rows)
    return {m: summarize(d[(d.method == m) & d.gamma.isin([0.0, 1.0])]) for m in ("part1", "oracle")}


def begins(curve, level):
    for g in GAMMAS:
        if g in curve and curve[g]["UC"] > level:
            return g
    return None


# ------------------------------------------------------------------------------------------------ figure
def figure(lat, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, text2, grid = "#191919", "#666666", "#e5e5e5"
    fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    B = driver_band_dp()
    ax.axvspan(B["min"], B["max"], color="#f4f4f4", zorder=0, lw=0)
    ax.axvspan(B["q1"], B["q3"], color="#e3e3e3", zorder=0, lw=0)
    ax.axvline(B["median"], color="#9c9c9c", lw=1, zorder=1)
    ax.text(B["max"] + 0.04, 1.035, f"real codes (median γ {B['median']:.2f})", color=text2, fontsize=7.5, ha="left",
            va="bottom")
    ax.axvline(B["semi"], color="#9c9c9c", lw=1, zorder=1)
    ax.text(B["semi"] + 0.04, 1.035, f"semi-synthetic driver (γ {B['semi']:.2f})", color=text2, fontsize=7.5, ha="left",
            va="bottom")
    ends = []
    for m in FIG_METHODS:
        if m not in lat:
            continue
        xs = [g for g in GAMMAS if g in lat[m]]
        ys = [lat[m][g]["UC"] for g in xs]
        ax.plot(xs, ys, color=COLOR[m], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3,
                marker=MARKER[m], ms=6.5, mfc=COLOR[m], mec="white", mew=1.5)
        ends.append([ys[-1], m])
    ends.sort()
    pos = []
    for y, m in ends:
        pos.append(max(y, pos[-1] + 0.075) if pos else y)
    over = pos[-1] - 1.0 if pos and pos[-1] > 1.0 else 0
    for (y, m), p in zip(ends, pos):
        ax.annotate(LABEL[m], xy=(4.0, y), xytext=(4.25, p - over), color=text, fontsize=8, va="center",
                    arrowprops=dict(arrowstyle="-", color=COLOR[m], lw=1, shrinkA=0, shrinkB=4))
    ax.set_xlim(-0.15, 5.3)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xticks(GAMMAS)
    ax.set_xticklabels([f"{g:g}" for g in GAMMAS])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=grid, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=text2, labelsize=8)
    ax.set_xlabel("Confounding strength γ (log odds of a confounded onset in the hidden context; latent environment)",
                  color=text, fontsize=8.5)
    ax.set_ylabel("UC false grounding\n(share above the oracle F1 threshold)", color=text, fontsize=9)
    ax.set_title("False grounding of confounded codes as confounding grows", color=text, fontsize=10.5, loc="left",
                 pad=14)
    cap = "\n".join([
        f"Shaded: latent γ with the same |Δp| as each of {B['n']} real codes (5 positive controls, 9 ambiguous, 11 C1 controls),",
        "Δp = P(ED-only next stay | onset) − P(ED-only next stay | no onset) among at-risk pairs, adjusted with the plan-2.4 model.",
        f"Latent Δp(γ) = q·exp(γ)/(q·exp(γ) + 1 − q) − P(context | no onset), q = {B['q']:.2f}. Light = range "
        f"{B['min']:.2f}–{B['max']:.2f}, dark = IQR {B['q1']:.2f}–{B['q3']:.2f}, line = median.",
        "24 of 25 codes avoid the context, so their |Δp| is capped near its base rate (≈ 0.20). The second line marks the",
        f"semi-synthetic driver (γ_mix = 1; Δp = {B['dp_semi']:+.2f}). The latent context is a binary additive shift of the "
        "change (u ∈ {0, 1} adds β); no z.",
        "8 draws per γ; baselines x 3 seeds (invalid fits excluded); baseline 1 with Adam (its C2 entry), baseline 2 with "
        "decoupled AdamW; b-calibrated, 1x."])
    fig.text(0.01, 0.005, cap, color=text2, fontsize=6.6, va="bottom")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def method_summary_md(name, lat, semi, inv_l, inv_s, c2=None, note=""):
    L = [f"# {LONG[name]}", "", note, "",
         "| Environment | γ | UC false grounding [draw-bootstrap 95%] | U floor | G above threshold | G-vs-U AUROC | GC bias, median | invalid fits |",
         "|---|---|---|---|---|---|---|---|"]
    for env, d, inv in (("b", semi, inv_s), ("latent", lat, inv_l)):
        for g, v in sorted(d.items()):
            L.append(f"| {env} | {g:g} | {v['UC']:.3f} [{v['UC_ci'][0]:.3f}, {v['UC_ci'][1]:.3f}] | {v['U']:.3f} | "
                     f"{v['G']:.3f} | {v['AUROC']:.3f} | {v['GC_bias']:.2f} | {inv.get(g, '0/?')} |")
    if lat:
        L += ["", f"Latent: UC false grounding first exceeds 0.2 at γ = {begins(lat, 0.2)} and 0.5 at γ = {begins(lat, 0.5)}."]
    if c2:
        L += ["", f"**C2 on b (rule as written): {c2['reading']}.**"]
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(P2 / "latent_sweep" / "summary_rows.csv")
    lat = {m: summarize(L[L.method == m]) for m in ("oracle", "part1", "baseline1")}
    semi = part1_oracle_b()
    inv_all, counts = [], {}
    # baseline 1 (Adam; C2 entry) on b: CRT run files, criterion clause 2
    B1S, inv, cnt = npz_rows(sorted((P2 / "baseline1" / "semisynth").glob("*.npz")), "baseline1")
    semi["baseline1"] = summarize(B1S)
    inv_all += [{**r, "environment": "b"} for r in inv]
    counts["baseline1|b"] = cnt
    B1L, inv, cnt = npz_rows(sorted((P2 / "latent_sweep" / "baseline1").glob("*.npz")), "baseline1")
    lat["baseline1"] = summarize(B1L)                       # same scoring as summary_rows.csv, criterion applied
    inv_all += [{**r, "environment": "latent"} for r in inv]
    counts["baseline1|latent"] = cnt
    # baseline 2 (AdamW; C2 entry) and baseline 1 AdamW (sensitivity)
    for key, d in (("baseline2", P2 / "baseline2_adamw"), ("baseline1_adamw", P2 / "baseline1_adamw")):
        for env, sub in (("latent", "latent"), ("b", "semisynth")):
            files = sorted((d / sub).glob("*.npz"))
            if not files:
                continue
            rows, inv, cnt = npz_rows(files, key)
            rows.to_csv(d / f"rows_{sub}.csv", index=False)
            (lat if env == "latent" else semi)[key] = summarize(rows)
            inv_all += [{**r, "environment": env} for r in inv]
            counts[f"{key}|{env}"] = cnt
    pd.DataFrame(inv_all).to_csv(OUT / "invalid_fits.csv", index=False)
    # C2 reading on b, the rule as written (revisions 16 e, 17)
    c2 = None
    if "baseline2" in semi and 1.0 in semi["baseline2"]:
        uc = {"baseline1": semi["baseline1"][1.0]["UC"], "baseline2": semi["baseline2"][1.0]["UC"]}
        best = min(uc.values())
        c2 = {"UC_at_gamma_mix_1": uc, "floor_at_gamma_mix_0": {m: semi[m][0.0]["UC"] for m in uc},
              "U_floor_at_gamma_mix_0": {m: semi[m][0.0]["U"] for m in uc},
              "AUROC_at_gamma_mix_0": {m: semi[m][0.0]["AUROC"] for m in uc},
              "reading": ("NO-GO: a non-oracle baseline keeps UC false grounding <= 0.2 at γ_mix = 1" if best <= 0.2 else
                          f"Partial so far: the best non-oracle baseline ({min(uc, key=uc.get)}, {best:.3f}) lies between "
                          "0.2 and 0.5 at γ_mix = 1; NO-GO if a later baseline reaches <= 0.2; GO excluded by baseline 1"
                          if best < 0.5 else "every run baseline >= 0.5 at γ_mix = 1; GO still excluded by baseline 1's AUROC")}
    # table
    rows = []
    for m in ("oracle", "part1", "baseline1", "baseline2", "baseline1_adamw"):
        if m not in lat:
            continue
        r = {"Method": LONG[m]}
        for g in GAMMAS:
            r[f"latent γ={g:g}"] = lat[m][g]["UC"] if g in lat[m] else np.nan
        for lvl in (0.2, 0.5):
            v = begins(lat[m], lvl)
            r[f"first γ > {lvl:g}"] = "never" if v is None else f"{v:g}"
        r["latent AUROC γ=0"] = lat[m][0.0]["AUROC"]
        r["latent U floor γ=0"] = lat[m][0.0]["U"]
        r["latent GC bias (γ=0 / 4)"] = f"{lat[m][0.0]['GC_bias']:.2f} / {lat[m][4.0]['GC_bias']:.2f}"
        if m in semi:
            r["b UC γ_mix=0 / 1"] = f"{semi[m][0.0]['UC']:.3f} / {semi[m][1.0]['UC']:.3f}"
            r["b AUROC γ_mix=0"] = semi[m][0.0]["AUROC"]
            r["b U floor γ_mix=0"] = semi[m][0.0]["U"]
            r["b GC bias γ_mix=0 / 1"] = f"{semi[m][0.0]['GC_bias']:.2f} / {semi[m][1.0]['GC_bias']:.2f}"
        il = counts.get(f"{m}|latent", {})
        ib = counts.get(f"{m}|b", {})
        r["invalid fits (latent; b)"] = (f"{sum(int(v.split('/')[0]) for v in il.values())}/{sum(int(v.split('/')[1]) for v in il.values())}; "
                                         f"{sum(int(v.split('/')[0]) for v in ib.values())}/{sum(int(v.split('/')[1]) for v in ib.values())}"
                                         if (il or ib) else "—")
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "table.csv", index=False)
    fmt = T.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    notes = ["UC false grounding = share of UC codes at or above the draw's G-vs-U F1 threshold (primary C2 metric); "
             "latent: 8 draws per γ, baselines x 3 seeds; b: 8 draws (x 3 seeds for the baselines).",
             "Invalid fits (revision 17: ||θ_f|| < 1e-4 ||θ_g||, or every flip score exactly 0) are excluded before "
             "scoring and listed in invalid_fits.csv; '—' = no fit files with that check (Part 1 estimator, oracle).",
             "Part 1 and oracle on b come from the rev-12 single-code sweep (each code injected alone); the baselines on b "
             "use one multi-label dataset per draw (revision 14).",
             "Baseline 2 = decoupled AdamW (revision 17); its Adam run (revision 16) is superseded (30/48 collapsed fits on b).",
             f"Real-driver strength (revision 19): latent γ with the same |Δp| as the 25 real codes, median "
             f"{driver_band_dp()['median']:.2f}, IQR {driver_band_dp()['q1']:.2f}–{driver_band_dp()['q3']:.2f}, range "
             f"{driver_band_dp()['min']:.2f}–{driver_band_dp()['max']:.2f}; semi-synthetic driver {driver_band_dp()['semi']:.2f} "
             "(driver_delta_p.md). Superseded: revision 17's band (misread odds ratio) and revision 18's |ln OR| band "
             "(wrong scale).",
             "First γ > level: smallest γ in the grid at which the UC rate exceeds the level ('never' = not in the grid)."]
    md = ["## UC false grounding and related metrics, all methods run so far (revision 17)", "",
          fmt.to_markdown(index=False), ""] + [f"- {n}" for n in notes]
    if c2:
        md += ["", f"**C2 on b (rule as written): {c2['reading']}.** Floors at γ_mix = 0 (UC / U): baseline 1 "
                   f"{c2['floor_at_gamma_mix_0']['baseline1']:.3f} / {c2['U_floor_at_gamma_mix_0']['baseline1']:.3f}, "
                   f"baseline 2 {c2['floor_at_gamma_mix_0']['baseline2']:.3f} / {c2['U_floor_at_gamma_mix_0']['baseline2']:.3f}."]
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    figure(lat, OUT / "uc_vs_gamma.png")
    out = {"latent": {m: {str(g): v for g, v in d.items()} for m, d in lat.items()},
           "b": {m: {str(g): v for g, v in d.items()} for m, d in semi.items()},
           "begins": {m: {"0.2": begins(lat[m], 0.2), "0.5": begins(lat[m], 0.5)} for m in lat},
           "invalid_fit_counts": counts, "c2_b": c2, "band_rev19_dp": driver_band_dp(), "band_rev18_superseded": driver_band(),
           "band_rev17_superseded": BAND_REV17}
    (OUT / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    for key, d, note in (("baseline2", P2 / "baseline2_adamw",
                          "Revision 17: decoupled AdamW (lr 1e-3, weight decay 1e-4), 12 epochs, 3 seeds, K = 64; no CRT. "
                          "Invalid fits excluded. This is baseline 2's C2 entry."),
                         ("baseline1_adamw", P2 / "baseline1_adamw",
                          "Revision 17 sensitivity analysis, EXCLUDED FROM C2: baseline 1's observed fits retrained with "
                          "decoupled AdamW; no CRT. Baseline 1's C2 entry remains its Adam run (0.201).")):
        if key in lat or key in semi:
            (d / "summary.md").write_text(method_summary_md(key, lat.get(key, {}), semi.get(key, {}),
                                                            counts.get(f"{key}|latent", {}), counts.get(f"{key}|b", {}),
                                                            c2 if key == "baseline2" else None, note))
    print((OUT / "table.md").read_text())
    for key, d in (("baseline2", P2 / "baseline2_adamw"), ("baseline1_adamw", P2 / "baseline1_adamw")):
        if (d / "summary.md").exists():
            print((d / "summary.md").read_text())


if __name__ == "__main__":
    main()
