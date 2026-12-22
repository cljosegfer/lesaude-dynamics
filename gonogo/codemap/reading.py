#!/usr/bin/env python3
"""
Per-code map on b: reading notes (plan revision 21, "Revision 21, reading notes"; recorded before computing)
==========================================================================================================
Descriptive follow-up; no class or rule is changed and no gain.py run is added.

1  Two-axis reading: each code's primary interval against Γ̂² and ε² (descriptive).
2  Precision qualifier (POST HOC): ungrounded codes whose interval is not inside [-ε², +ε²], and the class counts if
   "ungrounded" also required lo > -ε² (primary and the three sensitivities, each with its own interval and ε²).
3  Normalization coupling (label-free): OLS of each per-lead QRS, ST and T amplitude change on Δhr and on Δrr_irr over
   the stable usable pairs of folds 0-9; expected per-lead effects slope × θ_hr for I44, I47, I48, E87, J06.
4  Lead-group effects for figure v2: the mean of the per-lead θ (SD units) over inferior / lateral / anteroseptal / aVR,
   with the interval from the same 1,000 patient bootstraps (seed 0) as the per-feature intervals (reproduction of
   codemap.json asserted); per-feature p = 2Φ(-|θ/SE|), BH within each code over its 18 plotted features.

Output: outputs/codemap/reading.{json,md}.

Run (CPU):
  python -I gonogo/codemap/reading.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "codemap"))
import codemap as CM  # noqa: E402  (its imports put part1/phase05/part2/fm on the path)

G, gain, patient_sums = CM.G, CM.gain, CM.patient_sums
OUT = CM.OUT
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_GROUPS = {"inferior": ["II", "III", "aVF"], "lateral": ["I", "aVL", "V5", "V6"],
               "anteroseptal": ["V1", "V2", "V3", "V4"], "aVR": ["aVR"]}
FAMILIES = {"qrs": "QRS amplitude", "st": "ST", "t": "T"}
MEAS = [("b", "hr", "hr"), ("b", "rr_irr", "rr_irr"), ("b", "qrs_width", "qrs_width"), ("m", "pr", "pr (m)"),
        ("m", "qrs", "qrs duration (m)"), ("m", "qtc", "qtc (m)")]
HR_CODES = ["I44", "I47", "I48", "E87", "J06"]
LO_FOLDS = tuple(range(10))


def boot_theta(target, code, cols):
    """θ in SD units and its 1,000 bootstrap replicates, exactly as codemap.theta_features draws them."""
    _, fr, _ = CM.files(target, code)
    p = patient_sums(fr, {"in": list(CM.HI)})
    k = p["member"]["in"]
    num, den = p["num"][k][:, cols], p["den"][k]
    th = num.sum(0) / den.sum()
    W = np.random.default_rng(0).multinomial(int(k.sum()), np.full(int(k.sum()), 1 / k.sum()),
                                             size=CM.N_BOOT_FEAT).astype(np.float64)
    reps = (W @ num) / (W @ den)[:, None]
    return th, reps, p["sd"][cols]


def two_axis(lo, hi, G2, eps2):
    pos = lambda t: "above" if lo > t else ("below" if hi < t else "contains")
    return pos(G2), pos(eps2)


def ols(x, Y):
    xc = x - x.mean()
    Yc = Y - Y.mean(0)
    slope = (xc @ Yc) / (xc @ xc)
    r2 = 1 - ((Yc - np.outer(xc, slope)) ** 2).sum(0) / (Yc ** 2).sum(0)
    return slope, r2


def joint_r2(X, Y):
    Xc = np.column_stack([X - X.mean(0)])
    Yc = Y - Y.mean(0)
    beta, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)
    return 1 - ((Yc - Xc @ beta) ** 2).sum(0) / (Yc ** 2).sum(0)


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    R, m = o["results"], o["margins"]
    G2, eps2 = m["Gamma2"], m["eps2"]
    fix = json.loads((REPO / "gonogo" / "lead_name_fix.json").read_text())["feature_map_repo_to_true"]
    out = {"settings": {"primary": "folds 10-14 vs 15-19", "Gamma2": G2, "eps2": eps2,
                        "coupling_folds": list(LO_FOLDS), "lead_groups": LEAD_GROUPS}}

    # ---- 1 two-axis reading
    ta = {}
    for c, x in R.items():
        P = x["primary"]
        g_pos, e_pos = two_axis(P["lo"], P["hi"], G2, eps2)
        size = {"above": "above clinical margin", "below": "below clinical margin", "contains": "size unresolved"}[e_pos]
        if x["class"] == "grounded":
            assert g_pos == "above"
            label = "grounded, " + size
        else:
            label = f"{x['class']}, " + size
        ta[c] = {"class": x["class"], "vs_Gamma2": g_pos, "vs_eps2": e_pos, "reading": label,
                 "lo": P["lo"], "hi": P["hi"], "T": P["T"]}
    out["two_axis"] = ta

    # ---- 2 precision qualifier (post hoc)
    analyses = {"primary": ("class", "primary", eps2), "pooled": ("class_pooled", "pooled", m["eps2_pooled"]),
                "bootstrap": ("class_bootstrap", "bootstrap", m["eps2_boot"]),
                "2delta": ("class_2delta", "primary", m["eps2_2delta"])}
    prec = {}
    for name, (ck, ik, e2) in analyses.items():
        flagged = [c for c, x in R.items() if x[ck] == "ungrounded" and x[ik]["lo"] <= -e2]
        new = {c: ("inconclusive" if c in flagged else x[ck]) for c, x in R.items()}
        prec[name] = {"eps2": e2, "flagged": {c: [R[c][ik]["lo"], R[c][ik]["hi"]] for c in flagged},
                      "counts_before": {cl: sum(x[ck] == cl for x in R.values()) for cl in CM.CLASSES},
                      "counts_after": {cl: sum(v == cl for v in new.values()) for cl in CM.CLASSES}}
    out["precision_post_hoc"] = prec

    # ---- 3 normalization coupling, folds 0-9 stable usable pairs (label-free)
    data = G.build_data()
    b_names = list(data["b_names"])
    D = CM.stable_deltas(data, data["b"], data["b_lookup"], LO_FOLDS)
    amp = [n for n in b_names if n.split("_", 1)[0] in FAMILIES and n != "qrs_width"]
    Y = D[:, [b_names.index(n) for n in amp]]
    dhr, drr = D[:, b_names.index("hr")], D[:, b_names.index("rr_irr")]
    s_hr, r2_hr = ols(dhr, Y)
    s_rr, r2_rr = ols(drr, Y)
    r2_both = joint_r2(np.column_stack([dhr, drr]), Y)
    coup = {fix.get(n, n): {"slope_hr": float(a), "r2_hr": float(b), "slope_rr": float(c), "r2_rr": float(d),
                            "r2_both": float(e)}
            for n, a, b, c, d, e in zip(amp, s_hr, r2_hr, s_rr, r2_rr, r2_both)}
    fam = {}
    for pre, title in FAMILIES.items():
        ks = [f"{pre}_{l}" for l in LEADS]
        fam[title] = {stat: {"median": float(np.median([coup[k][stat] for k in ks])),
                             "min": float(min(coup[k][stat] for k in ks)), "max": float(max(coup[k][stat] for k in ks))}
                      for stat in ("slope_hr", "r2_hr", "slope_rr", "r2_rr", "r2_both")}
    out["coupling"] = {"n_pairs": int(len(D)), "sd_dhr_bpm": float(dhr.std()), "sd_drr": float(drr.std()),
                       "per_feature": coup, "per_family": fam}
    exp = {}
    for c in HR_CODES:
        F = {f["feature"]: f for f in R[c]["features"]}
        th_hr = F["hr"]["theta"]
        rows = {}
        for pre, title in FAMILIES.items():
            for l in LEADS:
                k = f"{pre}_{l}"
                rows[k] = {"observed": F[k]["theta"], "ci95": F[k]["ci95"], "expected_from_hr": coup[k]["slope_hr"] * th_hr}
        summ = {}
        for pre, title in FAMILIES.items():
            ob = np.array([rows[f"{pre}_{l}"]["observed"] for l in LEADS])
            ex = np.array([rows[f"{pre}_{l}"]["expected_from_hr"] for l in LEADS])
            summ[title] = {"mean_observed": float(ob.mean()), "mean_expected": float(ex.mean()),
                           "mean_abs_observed": float(np.abs(ob).mean()), "mean_abs_expected": float(np.abs(ex).mean()),
                           "corr_across_leads": float(np.corrcoef(ob, ex)[0, 1]),
                           "n_obs_excl_0": int(sum(rows[f"{pre}_{l}"]["ci95"][0] > 0 or rows[f"{pre}_{l}"]["ci95"][1] < 0
                                                   for l in LEADS))}
        exp[c] = {"theta_hr": th_hr, "theta_hr_ci95": F["hr"]["ci95"], "per_lead": rows, "per_family": summ}
    out["expected_from_hr"] = exp

    # ---- 4 lead-group effects and per-code BH for figure v2
    lg, reproduced = {}, True
    for c, x in R.items():
        F = {f["feature"]: f for f in x["features"]}
        feats = {}
        for t, raw, name in MEAS:
            names_t = b_names if t == "b" else list(data["m_names"])
            th, reps, sd = boot_theta(t, c, [names_t.index(raw)])
            se = reps.std(0)
            ci = [float(th[0] * sd[0] - 1.96 * se[0] * sd[0]), float(th[0] * sd[0] + 1.96 * se[0] * sd[0])]
            reproduced &= bool(np.allclose(ci, F[name]["ci95"], rtol=1e-9, atol=1e-12))
            feats[name] = {"theta_sd": float(th[0]), "theta": float(th[0] * sd[0]), "se_sd": float(se[0]),
                           "unit": F[name]["unit"]}
        cols = {}
        for pre, title in FAMILIES.items():
            for l in LEADS:
                true = f"{pre}_{l}"
                repo = next(k for k, v in fix.items() if v == true) if true in fix.values() else true
                cols[true] = b_names.index(repo)
        keys = list(cols)
        th, reps, sd = boot_theta("b", c, [cols[k] for k in keys])
        se = reps.std(0)
        for k, a, s_, d in zip(keys, th, se, sd):
            ci = [float(a * d - 1.96 * s_ * d), float(a * d + 1.96 * s_ * d)]
            reproduced &= bool(np.allclose(ci, F[k]["ci95"], rtol=1e-9, atol=1e-12))
        for pre, title in FAMILIES.items():
            for gname, leads in LEAD_GROUPS.items():
                idx = [keys.index(f"{pre}_{l}") for l in leads]
                mean, rep = float(th[idx].mean()), reps[:, idx].mean(1)
                feats[f"{pre}|{gname}"] = {"theta_sd": mean, "se_sd": float(rep.std()), "unit": "SD of change",
                                           "leads": leads, "ci95_sd": [mean - 1.96 * float(rep.std()),
                                                                       mean + 1.96 * float(rep.std())]}
        ks = list(feats)
        pv = [float(2 * norm.sf(abs(feats[k]["theta_sd"] / feats[k]["se_sd"]))) for k in ks]
        for k, p, q in zip(ks, pv, gain.bh(pv)):
            feats[k]["p"], feats[k]["q_bh_within_code"] = p, float(q)
        lg[c] = feats
    if not reproduced:
        raise SystemExit("STOP: the bootstrap does not reproduce codemap.json's per-feature intervals; keep per-lead")
    out["lead_groups"] = {"reproduced_codemap_intervals": reproduced, "per_code": lg}
    (OUT / "reading.json").write_text(json.dumps(out, indent=1, default=float))
    report(out, R)


def report(o, R):
    f3 = lambda v: f"{v:+.3f}".replace("-", "−")
    L = ["# Per-code map on b: reading notes (revision 21, descriptive; item 2 POST HOC)", "",
         f"Primary intervals (folds 10–14 vs 15–19). Γ̂² = {o['settings']['Gamma2']:.4f} (negative-control margin), "
         f"ε² = {o['settings']['eps2']:.3f} (clinical margin). The primary classes are unchanged.", "",
         "## 1. Two-axis reading (descriptive)", "",
         "| Code | Primary class | ψ̂² [95% CI] | vs Γ̂² | vs ε² | Reading |", "|---|---|---|---|---|---|"]
    for c, t in o["two_axis"].items():
        L.append(f"| {c} | {t['class']} | {f3(t['T'])} [{f3(t['lo'])}, {f3(t['hi'])}] | {t['vs_Gamma2']} | "
                 f"{t['vs_eps2']} | {t['reading']} |")
    L += ["", "Cross-tabulation (position of the interval; rows vs Γ̂², columns vs ε²):", "",
          "| vs Γ̂² \\ vs ε² | above (lo > ε²) | contains ε² | below (hi < ε²) |", "|---|---|---|---|"]
    for gp in ("above", "contains", "below"):
        cells = []
        for ep in ("above", "contains", "below"):
            cs = [c for c, t in o["two_axis"].items() if t["vs_Gamma2"] == gp and t["vs_eps2"] == ep]
            cells.append(", ".join(cs) if cs else "—")
        L.append(f"| {gp} | " + " | ".join(cells) + " |")
    L += ["", "## 2. Precision qualifier (POST HOC)", "",
          "Ungrounded codes whose interval is not inside [−ε², +ε²], and the class counts if \"ungrounded\" also "
          "required lo > −ε² (those codes become inconclusive).", "",
          "| Analysis | ε² | Flagged (interval) | Before: G / U / I / N | After: G / U / I / N |", "|---|---|---|---|---|"]
    for name, p in o["precision_post_hoc"].items():
        fl = "; ".join(f"{c} [{f3(a)}, {f3(b)}]" for c, (a, b) in p["flagged"].items()) or "none"
        cnt = lambda d: " / ".join(str(d[k]) for k in ("grounded", "ungrounded", "inconclusive", "not identifiable"))
        L.append(f"| {name} | {p['eps2']:.3f} | {fl} | {cnt(p['counts_before'])} | {cnt(p['counts_after'])} |")
    cp = o["coupling"]
    L += ["", "## 3. Normalization coupling (label-free, folds 0–9 stable usable pairs)", "",
          f"{cp['n_pairs']:,} pairs; SD of Δhr {cp['sd_dhr_bpm']:.1f} bpm, SD of Δrr_irr {cp['sd_drr']:.3f}. OLS with "
          "intercept, one regressor at a time; amplitude changes in per-recording lead-SD units.", "",
          "| Family | slope on Δhr (lead SD per 10 bpm), median [range] | R² on Δhr, median [range] | "
          "slope on Δrr_irr, median [range] | R² on Δrr_irr, median [range] | R² on both, median [range] |",
          "|---|---|---|---|---|---|"]
    for fam, s in cp["per_family"].items():
        g = lambda st, k=1.0, d=3: (f"{s[st]['median'] * k:+.{d}f} [{s[st]['min'] * k:+.{d}f}, {s[st]['max'] * k:+.{d}f}]"
                                    .replace("-", "−"))
        r = lambda st: f"{s[st]['median']:.3f} [{s[st]['min']:.3f}, {s[st]['max']:.3f}]"
        L.append(f"| {fam} | {g('slope_hr', 10)} | {r('r2_hr')} | {g('slope_rr', 1, 2)} | {r('r2_rr')} | {r('r2_both')} |")
    L += ["", "Per feature (true lead names):", "",
          "| Feature | slope Δhr (per 10 bpm) | R² Δhr | slope Δrr_irr | R² Δrr_irr | R² both |", "|---|---|---|---|---|---|"]
    for k, v in cp["per_feature"].items():
        L.append(f"| {k} | {10 * v['slope_hr']:+.3f} | {v['r2_hr']:.3f} | {v['slope_rr']:+.2f} | {v['r2_rr']:.3f} | "
                 f"{v['r2_both']:.3f} |".replace("-", "−"))
    L += ["", "### Expected per-lead effects from the HR effect alone (slope × θ_hr) vs observed", "",
          "| Code | θ_hr (bpm) | Family | mean observed | mean expected | mean |obs| | mean |exp| | corr across leads | "
          "leads with CI excl. 0 |", "|---|---|---|---|---|---|---|---|---|"]
    for c, e in o["expected_from_hr"].items():
        for fam, s in e["per_family"].items():
            L.append(f"| {c} | {e['theta_hr']:+.1f} | {fam} | {f3(s['mean_observed'])} | {f3(s['mean_expected'])} | "
                     f"{s['mean_abs_observed']:.3f} | {s['mean_abs_expected']:.3f} | {s['corr_across_leads']:+.2f} | "
                     f"{s['n_obs_excl_0']}/12 |".replace("-", "−"))
    L += ["", "Per lead (lead-SD units):", "", "| Code | Feature | observed [95% CI] | expected from HR |", "|---|---|---|---|"]
    for c, e in o["expected_from_hr"].items():
        for k, r in e["per_lead"].items():
            L.append(f"| {c} | {k} | {f3(r['observed'])} [{f3(r['ci95'][0])}, {f3(r['ci95'][1])}] | "
                     f"{f3(r['expected_from_hr'])} |")
    L += ["", "## 4. Lead-group effects (figure v2)", "",
          f"The recomputed bootstrap reproduces codemap.json's per-feature intervals: "
          f"{o['lead_groups']['reproduced_codemap_intervals']}. Group effect = mean of per-lead θ in SD units; BH within "
          "each code over its 18 plotted features."]
    (OUT / "reading.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:80]), flush=True)


if __name__ == "__main__":
    main()
