#!/usr/bin/env python3
"""
Secondary analysis, plan revision 20, Execution step 7: direct classical readout (report only; decides nothing).

Fixed in go_no_go_plan.md, Execution step 7, before this ran:
  Codes      the (d) hits I44, I48, E87, I95; the near misses I12, I50; the literature-tier codes D64, D50
  Runs       the existing (d) gain.py runs with targets Δb and Δm (outputs/fm/excess/gain/clean_bhm_{b,m}_z+A_<code>):
             the same analysis pairs as Δfm64 and r (asserted), state [b, fm64, m], Z = z + A, clean; no new run
  ψ̂²         the corrected inference of (d) (excess.infer_one -> semisynth.infer): positive controls on quarters 10-14
             vs 15-19 with M from folds 10-19, others on halves 0-9 vs 10-19 with M from folds 0-19; M = Ledoit-Wolf
             precision of the raw stable-pair changes of b, resp. m; the code's (d) seed. Δfm64 and r from step 6.
  Features   30: b hr, rr_irr, qrs_width; m pr, qrs (duration), qtc; b st_* and t_* of 12 leads under true lead names
             (gonogo/lead_name_fix.json). θ in SD units of the feature's change over the code's analysis pairs, on the
             code's folds; 95% interval θ ± 1.96 SE (1,000 patient bootstraps, seed 0); Bonferroni mark θ ± 3.14 SE.
  Reading    "classical signature visible in b/m" if ψ̂² lower bound > 0 on Δb or Δm, or a Bonferroni-marked feature;
             else "detected by FM, no classical feature moves" (not pre-declared in revision 20) if ψ̂² lower bound > 0
             on Δfm64; else "no effect".

Output: outputs/fm/readout/{readout.json, readout.md}

Run (CPU is enough):
  python -I gonogo/fm/readout.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "fm"))
import excess as E  # noqa: E402
import semisynth  # noqa: E402
from psi2 import patient_sums  # noqa: E402

OUT = E.FM_OUT / "readout"
CODES = ["I44", "I48", "E87", "I95", "I12", "I50", "D64", "D50"]
ROLE = {"I44": "positive control; hit", "I48": "positive control; hit", "E87": "literature tier; hit",
        "I95": "ambiguous; hit", "I12": "ambiguous; near miss", "I50": "literature tier and ambiguous; near miss",
        "D64": "literature tier", "D50": "literature tier"}
LEADS_TRUE = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_BOOT = 1000
Z_BONF = float(norm.ppf(1 - 0.025 / 30))
READINGS = ("classical signature visible in b/m", "detected by FM, no classical feature moves (not pre-declared)",
            "no effect")


def feature_list(b_names, m_names):
    """(target, column, display name) for the 30 features, in display order, with true lead names."""
    fix = json.loads((REPO / "gonogo" / "lead_name_fix.json").read_text())["feature_map_repo_to_true"]
    true_of = {n: fix.get(n, n) for n in b_names}                 # stored name -> true name
    col_of_true = {t: b_names.index(n) for n, t in true_of.items()}
    feats = [("b", b_names.index("hr"), "hr (b)"), ("b", b_names.index("rr_irr"), "rr_irr (b)"),
             ("m", m_names.index("pr"), "pr (m)"), ("m", m_names.index("qrs"), "qrs duration (m)"),
             ("b", b_names.index("qrs_width"), "qrs_width (b)"), ("m", m_names.index("qtc"), "qtc (m)")]
    for kind in ("st", "t"):
        feats += [("b", col_of_true[f"{kind}_{ld}"], f"{kind}_{ld}") for ld in LEADS_TRUE]
    assert len(feats) == 30
    return feats


def theta_features(target, code, folds, cols):
    """θ in SD units (ry is z-scored over the analysis pairs) and its patient-bootstrap SE, on `folds`."""
    _, fr, _ = E.files(target, "z+A", code)
    p = patient_sums(fr, {"in": list(folds)})
    k = p["member"]["in"]
    num, den = p["num"][k][:, cols], p["den"][k]
    th = num.sum(0) / den.sum()
    W = np.random.default_rng(0).multinomial(int(k.sum()), np.full(int(k.sum()), 1 / k.sum()),
                                             size=N_BOOT).astype(np.float64)
    bt = (W @ num) / (W @ den)[:, None]
    return th, bt.std(0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c1, rot, tested, order, tiers = E.code_lists()
    seed = {c: E.SEED + 100 * i for i, c in enumerate(order)}
    assert all(c in tested for c in CODES)
    data, rows, fm, lk, fm_sha = E.load_all(with_rot=False)
    ex = json.loads((E.EX / "excess.json").read_text())
    assert ex["complete"], "(d) is not complete"
    R = ex["results"]
    b_names, m_names = list(data["b_names"]), list(data["m_names"])
    feats = feature_list(b_names, m_names)
    M = {}
    for t, (arr, l) in {"b": (data["b"], data["b_lookup"]), "m": (data["m"], data["m_lookup"])}.items():
        for name, folds in (("all", E.ALL), ("hi", E.HI)):
            M[t, name], _ = E.floor(data, arr, l, folds)
    res = {}
    for c in CODES:
        pos = c in E.POSITIVE
        split, mt, folds = (semisynth.QUARTERS, "hi", E.HI) if pos else (semisynth.HALVES, "all", E.ALL)
        rec = {"role": ROLE[c], "folds": "10-14 vs 15-19" if pos else "0-9 vs 10-19", "seed": seed[c]}
        for t in ("b", "m"):
            x = E.infer_one(t, "z+A", c, M[t, mt], split, seed[c], {}, f"{t}_{mt}")
            rec[t] = {k: x[k] for k in ("T", "lo", "hi", "p_crt", "var", "perc_lo", "perc_hi", "onsets_split",
                                         "n_pairs", "rows_sha256")}
        for t, key in (("fm", f"h|z+A|{c}"), ("r", f"r|z+A|{c}")):
            rec[t] = {k: R[key][k] for k in ("T", "lo", "hi", "p_crt", "onsets_split", "rows_sha256")}
        shas = {t: rec[t]["rows_sha256"] for t in ("b", "m", "fm", "r")}
        assert len(set(shas.values())) == 1, (c, shas)
        th, se = {}, {}
        for t in ("b", "m"):
            cols = [j for tt, j, _ in feats if tt == t]
            a, s = theta_features(t, c, folds, cols)
            th.update({(t, j): v for j, v in zip(cols, a)})
            se.update({(t, j): v for j, v in zip(cols, s)})
        F = []
        for t, j, name in feats:
            v, s = float(th[t, j]), float(se[t, j])
            F.append({"feature": name, "theta_sd": v, "se": s, "ci95": [v - 1.96 * s, v + 1.96 * s],
                      "ci95_excludes_0": bool(abs(v) > 1.96 * s), "bonferroni_excludes_0": bool(abs(v) > Z_BONF * s)})
        rec["features"] = F
        rec["top3"] = sorted(F, key=lambda f: -abs(f["theta_sd"]))[:3]
        classical = rec["b"]["lo"] > 0 or rec["m"]["lo"] > 0 or any(f["bonferroni_excludes_0"] for f in F)
        rec["reading"] = READINGS[0] if classical else (READINGS[1] if rec["fm"]["lo"] > 0 else READINGS[2])
        rec["bonferroni_features"] = [f["feature"] for f in F if f["bonferroni_excludes_0"]]
        res[c] = rec
        print(f"{c}: Δb {rec['b']['T']:+.3f} [{rec['b']['lo']:+.3f}, {rec['b']['hi']:+.3f}] p {rec['b']['p_crt']:.3f}; "
              f"Δm {rec['m']['T']:+.3f} [{rec['m']['lo']:+.3f}, {rec['m']['hi']:+.3f}] p {rec['m']['p_crt']:.3f}; "
              f"Bonferroni: {rec['bonferroni_features']}; {rec['reading']}", flush=True)
    out = {"settings": {"codes": CODES, "z_bonferroni_30": Z_BONF, "n_boot_features": N_BOOT,
                        "state": "[b, fm64, m]", "cond": "z+A", "subset": "clean",
                        "lead_names": "true (gonogo/lead_name_fix.json)"}, "results": res}
    (OUT / "readout.json").write_text(json.dumps(out, indent=1, default=float))
    report(res)


def report(res):
    f3 = lambda x: f"{x:+.3f}"
    cell = lambda x: f"{f3(x['T'])} [{f3(x['lo'])}, {f3(x['hi'])}]"
    fe = lambda f: (f"{f['feature']} {f['theta_sd']:+.2f} [{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}]"
                    + ("†" if f["bonferroni_excludes_0"] else ""))
    L = ["# Direct classical readout (plan revision 20, Execution step 7; report only)", "",
         "State [b, fm64, m], Z = z + A, clean subset; the same analysis pairs for all four targets. ψ̂² with the "
         "corrected interval; positive controls on folds 10–14 vs 15–19, other codes on 0–9 vs 10–19. Features: θ in SD "
         "units of the feature's change over the code's analysis pairs, 95% interval; † = Bonferroni over the 30 "
         f"features (θ ± {Z_BONF:.2f} SE) excludes 0. True lead names.", "",
         "## Summary", "",
         "| Code | Role | ψ̂² Δfm64 | ψ̂² r | ψ̂² Δb, CRT p | ψ̂² Δm, CRT p | Top three features by |θ| (SD) | Reading |",
         "|---|---|---|---|---|---|---|---|"]
    for c, x in res.items():
        L.append(f"| {c} | {x['role']} | {cell(x['fm'])} | {cell(x['r'])} | {cell(x['b'])}, {x['b']['p_crt']:.3f} | "
                 f"{cell(x['m'])}, {x['m']['p_crt']:.3f} | {'; '.join(fe(f) for f in x['top3'])} | {x['reading']} |")
    L += ["", "\"detected by FM, no classical feature moves\" was not pre-declared in revision 20 (Execution step 7).", "",
          "## Literature-tier codes on Δb next to Δfm64", "",
          "| Code | ψ̂² Δb [interval], CRT p | ψ̂² Δfm64 [interval], CRT p |", "|---|---|---|"]
    for c in ("E87", "D64", "D50", "I50"):
        x = res[c]
        L.append(f"| {c} | {cell(x['b'])}, {x['b']['p_crt']:.3f} | {cell(x['fm'])}, {x['fm']['p_crt']:.3f} |")
    L += ["", "## Per-feature effects (θ in SD units [95% interval]; † Bonferroni over 30 excludes 0)", "",
          "| Feature | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    names = [f["feature"] for f in next(iter(res.values()))["features"]]
    for i, n in enumerate(names):
        cells = []
        for c, x in res.items():
            f = x["features"][i]
            cells.append(f"{f['theta_sd']:+.2f} [{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}]{'†' if f['bonferroni_excludes_0'] else ''}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    (OUT / "readout.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
