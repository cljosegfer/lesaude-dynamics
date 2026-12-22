#!/usr/bin/env python3
"""
The Per-Code Map on b (plan revision 21)
========================================
Every choice here was recorded in go_no_go_plan.md, Section 3, "Revision 21", before any map result.

Universe    30 codes: the 5 positive controls (validation rows, any count), the 9 ambiguous cardiac codes, I82 and I87
            ("other cardiac"), the 11 C1 validation controls, E87, D64 and D50 (literature tier, R set).
Runs        state [b, m], Z = z + A (frozen file SHA-checked), clean subset, gain.py with Phase 0.5's settings: the
            existing 3d Δb runs (outputs/phase05/8_3d_b/gain), new Δb runs for E87, D64, D50 and new Δm runs for all
            30 codes (outputs/codemap/gain); hparams asserted equal to the current ones.
Primary     folds 10-19, split 10-14 vs 15-19, M = Ledoit-Wolf precision of b's raw stable-pair changes (folds
            10-19); the corrected inference (semisynth.infer: bias-corrected interval, CRT against 0, 500 draws,
            400 bootstraps per half); Γ̂² = 0.0115 (b, corrected inference, revision 20 (d)).
            Seed 20261222 + 100 x the code's index in the universe list.
Margin ε²   ε_k² = (δ_k / sd_k)² / Σ̂_kk for hr (δ = 10 bpm) and qrs_width (δ = 10 ms, a slope-threshold proxy);
            sd_k = SD of the feature's stable-pair change, Σ̂ = LW covariance of the standardized changes (the matrix
            whose inverse is the ψ̂² metric); ε² = max(min_k ε_k², Γ̂²).
Classes     not identifiable (R_c = Σ(a - π̂)² / Σ(a - ā)² < 0.1), grounded (lower > Γ̂², BH q < 0.05 in the group),
            ungrounded (upper < ε²), inconclusive.
Sensitivity pooled (halves 0-9 vs 10-19, M and ε from folds 0-19, its own CRT and BH); bootstrap (0.5c percentile
            bootstrap, gamma_b.psi2_code, margin 0.0135, ε² = max(min ε_k², 0.0135), q from the primary CRT); 2δ.
Readout     θ for all 39 b features and m's pr, qrs, qtc on folds 10-19, 95% interval θ ± 1.96 SE (1,000 patient
            bootstraps, seed 0), in their units (per-lead amplitudes in per-recording lead-SD units), true lead
            names; top three by |θ| in SD units. Secondary: ψ̂² on Δfm64 from revision 20 (d).
Power       grounded at 80%: Γ̂² + 2.80 √v; onsets for ε² at 80%: n v (2.80 / ε²)² (v ∝ 1/n).

Output: outputs/codemap/{codemap.json, codemap.md}; gonogo/codemap/figure.py makes the figure, table and macros.

Run (CPU; the runs must exist):
  python -I gonogo/codemap/codemap.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.covariance import LedoitWolf

REPO = Path(__file__).resolve().parents[2]
for sub in ("gonogo/part1", "gonogo/phase05", "gonogo/part2", "gonogo/fm"):
    sys.path.insert(0, str(REPO / sub))
import gain  # noqa: E402
import gate as G  # noqa: E402
import semisynth  # noqa: E402
from gamma_b import psi2_code  # noqa: E402
from psi2 import metrics, patient_sums  # noqa: E402

OUT = REPO / "outputs" / "codemap"
GAINDIR = OUT / "gain"
B3D = REPO / "outputs" / "phase05" / "8_3d_b" / "gain"
FROZEN = G.FROZEN
EXCESS = REPO / "outputs" / "fm" / "excess" / "excess.json"
GAMMA_05C = REPO / "outputs" / "phase05" / "9_3e_b" / "gamma.json"
NEW_B = ["E87", "D64", "D50"]
DELTA = {"hr": 10.0, "qrs_width": 10.0}
UNIT = {"hr": "bpm", "qrs_width": "ms", "rr_irr": "unitless", "pr": "ms", "qrs": "ms", "qtc": "ms"}
M_FEATS = ["pr", "qrs", "qtc"]
N_CRT, N_BOOT, N_BOOT_FEAT, SEED = 500, 400, 1000, 20261222
Z80 = 1.959964 + 0.841621
HI, ALL = tuple(range(10, 20)), tuple(range(20))
QUARTERS, HALVES = semisynth.QUARTERS, semisynth.HALVES
CLASSES = ("not identifiable", "grounded", "ungrounded", "inconclusive")


def groups():
    fz = json.loads(FROZEN.read_text())
    return {"positive": ["I44", "I45", "I47", "I48", "I49"],
            "ambiguous": ["I10", "I12", "I25", "I27", "I50", "I69", "I73", "I85", "I95"],
            "other cardiac": ["I82", "I87"], "C1": list(fz["validation_c1"]), "literature (R)": ["E87", "D64", "D50"]}


def gain_args(target):
    saved = sys.argv
    sys.argv = ["gain.py", "--state", "bm", "--targets", target, "--subset", "clean", "--save-residuals",
                "--keep-going", "--label-sets", str(FROZEN), "--out-dir", str(GAINDIR)]
    try:
        return gain.parse_args()
    finally:
        sys.argv = saved


def files(target, code):
    d = B3D if (target == "b" and code not in NEW_B) else GAINDIR
    base = d / f"clean_bm_{target}_z+A_{code}"
    return Path(str(base) + ".json"), Path(str(base) + ".resid.npz"), Path(str(base) + ".pairs.npz")


def stable_deltas(data, arr, lk, folds):
    P = G.stable_pairs(data, folds)
    return arr[lk.loc[P["idx_t1"].values].values].astype(np.float64) - arr[lk.loc[P["idx_t"].values].values]


def floor(X):
    """The ψ̂² metric M (LW precision, raw units), plus sd and the LW covariance Σ̂ of the standardized changes."""
    M, diag = metrics(X)
    sd = X.std(0)
    lw = LedoitWolf().fit(X / sd)
    S = lw.covariance_
    assert np.allclose(np.linalg.inv(S) / sd[:, None] / sd[None], M["lw"], rtol=1e-6, atol=1e-9), "metric mismatch"
    return {"M": M["lw"], "sd": sd, "Sigma": S, "diag": diag, "n": int(len(X))}


def epsilon(fl, names, mult=1.0):
    eps = {k: float((mult * d / fl["sd"][names.index(k)]) ** 2 / fl["Sigma"][names.index(k), names.index(k)])
           for k, d in DELTA.items()}
    return eps, min(eps.values())


def infer(target, code, M, split, seed):
    fj, fr, fp = files(target, code)
    r, z, pp = json.loads(fj.read_text()), np.load(fr), np.load(fp)
    ra, ry, folds, subj, sdv = (z["ra"].astype(np.float64), z["ry"].astype(np.float64), z["folds"].astype(int),
                                z["subj"], z["sd"].astype(np.float64))
    a = pp["a"].astype(bool)
    n_on = int(r["n_onsets"])
    pi = (ra > 0).astype(np.float64) - ra
    check = {"onsets_json": n_on, "onsets_pairs": int(a.sum()), "onsets_from_ra": int((ra > 0).sum())}
    if not (check["onsets_from_ra"] == n_on == check["onsets_pairs"] and np.array_equal(ra > 0, a)
            and (pi > 0).all() and (pi < 1).all()):
        raise SystemExit(f"STOP: pi cannot be recovered for {target} {code} ({check})")
    _, inv = np.unique(subj, return_inverse=True)
    n = len(ra)
    semisynth.S.update(inv=inv, d={"fold": folds}, M=M,
                       Smat=sp.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(inv.max() + 1, n)))
    res = semisynth.infer(ra, [ry * sdv[None]], {"main": (1.0,)}, np.random.default_rng(seed), pi=pi, n_crt=N_CRT,
                          n_boot=N_BOOT, split=split)["main"]
    on = [int((a & np.isin(folds, list(s))).sum()) for s in split]
    R_c = float((ra ** 2).sum() / ((a - a.mean()) ** 2).sum())
    return {**res, "onsets_split": on, "n_onsets_all": n_on, "n_pairs": int(n), "R_c": R_c, "pi_check": check,
            "rows_sha256": hashlib.sha256(pp["rows"].astype(np.int64).tobytes()).hexdigest(), "hparams": r["hparams"]}


def theta_features(target, code, folds, cols):
    """θ in SD units of the change over the analysis pairs, in raw units, and the raw-unit bootstrap SE."""
    _, fr, _ = files(target, code)
    p = patient_sums(fr, {"in": list(folds)})
    k = p["member"]["in"]
    num, den = p["num"][k][:, cols], p["den"][k]
    th = num.sum(0) / den.sum()
    W = np.random.default_rng(0).multinomial(int(k.sum()), np.full(int(k.sum()), 1 / k.sum()),
                                             size=N_BOOT_FEAT).astype(np.float64)
    se = ((W @ num) / (W @ den)[:, None]).std(0)
    sd = p["sd"][cols]
    return th, th * sd, se * sd


def classify(R_c, lo, hi, q, G2, eps2):
    if R_c < 0.1:
        return CLASSES[0]
    if lo > G2 and q < 0.05:
        return CLASSES[1]
    if hi < eps2:
        return CLASSES[2]
    return CLASSES[3]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gr = groups()
    universe = [c for cs in gr.values() for c in cs]
    group_of = {c: g for g, cs in gr.items() for c in cs}
    seed = {c: SEED + 100 * i for i, c in enumerate(universe)}
    assert all(seed[c] == SEED + 100 * G.CODES.index(c) for c in gr["positive"])
    gain.LABEL_SETS_PATH = str(FROZEN)
    gain.label_sets()
    hp = {t: gain.hparams(gain_args(t), "z+A") for t in ("b", "m")}
    data = G.build_data()
    b_names, m_names = list(data["b_names"]), list(data["m_names"])
    fix = json.loads((REPO / "gonogo" / "lead_name_fix.json").read_text())["feature_map_repo_to_true"]
    true_name = lambda n: fix.get(n, n)

    # ---- margins
    G2 = json.loads(EXCESS.read_text())["margins"]["b3"]["all"]["var"]["Gamma2"]
    G2_boot = json.loads(GAMMA_05C.read_text())["pooled"]["Gamma2"]
    assert round(G2, 4) == 0.0115 and round(G2_boot, 4) == 0.0135, (G2, G2_boot)
    fl = {"hi": floor(stable_deltas(data, data["b"], data["b_lookup"], HI)),
          "all": floor(stable_deltas(data, data["b"], data["b_lookup"], ALL))}
    eps_k, eps_min = epsilon(fl["hi"], b_names)
    eps_k_all, eps_min_all = epsilon(fl["all"], b_names)
    eps_k2, eps_min2 = epsilon(fl["hi"], b_names, mult=2.0)
    margins = {"Gamma2": G2, "Gamma2_boot": G2_boot,
               "eps_k": eps_k, "eps_min": eps_min, "eps2": max(eps_min, G2),
               "eps_k_pooled": eps_k_all, "eps2_pooled": max(eps_min_all, G2),
               "eps2_boot": max(eps_min, G2_boot),
               "eps_k_2delta": eps_k2, "eps2_2delta": max(eps_min2, G2),
               "sd_k": {k: float(fl["hi"]["sd"][b_names.index(k)]) for k in DELTA},
               "Sigma_kk": {k: float(fl["hi"]["Sigma"][b_names.index(k), b_names.index(k)]) for k in DELTA},
               "floor_hi": fl["hi"]["diag"] | {"stable_pairs": fl["hi"]["n"]},
               "floor_all": fl["all"]["diag"] | {"stable_pairs": fl["all"]["n"]}}
    print(f"Γ̂² {G2:.4f}; ε_k² {eps_k}; ε² {margins['eps2']:.4f} (pooled {margins['eps2_pooled']:.4f}, "
          f"bootstrap {margins['eps2_boot']:.4f}, 2δ {margins['eps2_2delta']:.4f})", flush=True)

    # ---- inference
    gate_b = json.loads((G.GATE / "gate.json").read_text())["results"]["b"]
    fm = json.loads(EXCESS.read_text())["results"]
    res = {}
    for c in universe:
        x = {"group": group_of[c], "seed": seed[c]}
        x["primary"] = infer("b", c, fl["hi"]["M"], QUARTERS, seed[c])
        x["pooled"] = infer("b", c, fl["all"]["M"], HALVES, seed[c])
        for k in ("b", "m"):
            assert json.loads(files(k, c)[0].read_text())["hparams"] == hp[k], f"{k} {c}: hparams differ"
        assert (hashlib.sha256(np.load(files("m", c)[2])["rows"].astype(np.int64).tobytes()).hexdigest()
                == x["primary"]["rows_sha256"]), f"{c}: Δb and Δm pairs differ"
        pc = psi2_code(files("b", c)[1], list(QUARTERS[0]), list(QUARTERS[1]), {"lw": fl["hi"]["M"]})
        assert abs(pc["lw"]["psi2"] - x["primary"]["T"]) <= 1e-6 * max(1, abs(x["primary"]["T"]))
        x["bootstrap"] = {"T": pc["lw"]["psi2"], "lo": pc["lw"]["ci95"][0], "hi": pc["lw"]["ci95"][1],
                          "var": pc["lw"]["var"]}
        if c in gate_b:                                            # positive controls reproduce the gate's b numbers
            assert abs(gate_b[c]["T"] - x["primary"]["T"]) < 1e-9 and abs(gate_b[c]["lo"] - x["primary"]["lo"]) < 1e-9
        # readout
        F = []
        for t, names_t, feats in (("b", b_names, b_names), ("m", m_names, M_FEATS)):
            cols = [names_t.index(f) for f in feats]
            th_sd, th, se = theta_features(t, c, HI, cols)
            for f, a1, a2, s in zip(feats, th_sd, th, se):
                name = {"qrs": "qrs duration (m)", "pr": "pr (m)", "qtc": "qtc (m)"}.get(f, true_name(f)) if t == "m" \
                    else true_name(f)
                unit = UNIT.get(f, "lead SD") if not (t == "b" and f == "qrs") else "lead SD"
                F.append({"feature": name, "source": t, "unit": unit, "theta_sd": float(a1), "theta": float(a2),
                          "ci95": [float(a2 - 1.96 * s), float(a2 + 1.96 * s)], "excludes_0": bool(abs(a2) > 1.96 * s)})
        x["features"] = F
        x["top3"] = sorted(F, key=lambda f: -abs(f["theta_sd"]))[:3]
        key = f"h|z+A|{c}"
        x["fm_secondary"] = ({"T": fm[key]["T"], "lo": fm[key]["lo"], "hi": fm[key]["hi"], "p_crt": fm[key]["p_crt"],
                              "split": "10-14 vs 15-19" if c in gr["positive"] else "0-9 vs 10-19"}
                             if fm.get(key) else None)
        v, n_c = x["primary"]["var"], sum(x["primary"]["onsets_split"])
        x["power"] = {"md_grounded": G2 + Z80 * np.sqrt(v), "n_onsets_10_19": n_c,
                      "n_for_eps2": float(n_c * v * (Z80 / margins["eps2"]) ** 2)}
        res[c] = x
        print(f"{c}: T {x['primary']['T']:+.4f} [{x['primary']['lo']:+.4f}, {x['primary']['hi']:+.4f}] "
              f"p {x['primary']['p_crt']:.3f} R_c {x['primary']['R_c']:.3f}", flush=True)

    # ---- BH within groups, classes
    for split in ("primary", "pooled"):
        for g, cs in gr.items():
            q = gain.bh([res[c][split]["p_crt"] for c in cs])
            for c, qq in zip(cs, q):
                res[c][split]["q"] = float(qq)
    for c, x in res.items():
        R_c = x["primary"]["R_c"]
        P, Q, B = x["primary"], x["pooled"], x["bootstrap"]
        x["class"] = classify(R_c, P["lo"], P["hi"], P["q"], G2, margins["eps2"])
        x["class_pooled"] = classify(Q["R_c"], Q["lo"], Q["hi"], Q["q"], G2, margins["eps2_pooled"])
        x["class_bootstrap"] = classify(R_c, B["lo"], B["hi"], P["q"], G2_boot, margins["eps2_boot"])
        x["class_2delta"] = classify(R_c, P["lo"], P["hi"], P["q"], G2, margins["eps2_2delta"])
    counts = {k: {cl: sum(x[k] == cl for x in res.values()) for cl in CLASSES}
              for k in ("class", "class_pooled", "class_bootstrap", "class_2delta")}
    out = {"settings": {"state": "[b, m]", "cond": "z+A", "subset": "clean", "primary_split": "10-14 vs 15-19",
                        "pooled_split": "0-9 vs 10-19 (includes the selection folds)", "n_crt": N_CRT,
                        "n_boot": N_BOOT, "seed": SEED, "frozen_sha256": gain.FROZEN_SHA, "delta": DELTA,
                        "collider_check": "skipped (revision 21, item 7)", "hparams": hp},
           "groups": gr, "margins": margins, "counts": counts, "results": res}
    (OUT / "codemap.json").write_text(json.dumps(out, indent=1, default=float))
    report(out)


def f3(x):
    return "—" if x is None else f"{x:+.3f}"


def report(o):
    m, R = o["margins"], o["results"]
    feat = lambda f: (f"{f['feature']} {f['theta']:+.2f} [{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}]"
                      + ("" if f["unit"] == "unitless" else f" {f['unit']}"))
    L = ["# Per-code map on b (plan revision 21)", "",
         "State [b, m], Z = z + A, clean subset. **Primary:** folds 10–19 (10–14 vs 15–19), corrected inference "
         f"(bias-corrected interval, CRT against 0), Γ̂² = {m['Gamma2']:.4f}, ε² = {m['eps2']:.4f}. Sensitivities: "
         "pooled folds 0–9 vs 10–19 (includes the selection folds); 0.5c percentile bootstrap (margin "
         f"{m['Gamma2_boot']:.4f}); 2δ. Collider check skipped (revision 21, item 7).", "",
         "## Clinical margin", "",
         "| Feature | δ | sd_k of the stable-pair change | Σ̂_kk | ε_k² | ε_k² (2δ) | ε_k² (pooled metric) |",
         "|---|---|---|---|---|---|---|"]
    for k, d in DELTA.items():
        L.append(f"| {k} | {d:g} {UNIT[k]} | {m['sd_k'][k]:.3f} {UNIT[k]} | {m['Sigma_kk'][k]:.4f} | {m['eps_k'][k]:.4f} | "
                 f"{m['eps_k_2delta'][k]:.4f} | {m['eps_k_pooled'][k]:.4f} |")
    L += ["", f"min_k ε_k² = {m['eps_min']:.4f}; **ε² = max(min_k ε_k², Γ̂²) = {m['eps2']:.4f}**; pooled "
          f"{m['eps2_pooled']:.4f}; bootstrap {m['eps2_boot']:.4f}; 2δ {m['eps2_2delta']:.4f}. The ungrounded guarantee "
          "covers hr and qrs_width (a slope-threshold proxy) only.", "",
          "## Map", "",
          "| Code | Group | Onsets all (10–14 / 15–19) | R_c | ψ̂² [interval] | CRT p | q | Class | Pooled | Bootstrap | 2δ | "
          "Top features (θ [95% CI]) | ψ̂² Δfm64 (secondary) | Grounded at 80% if ψ² ≥ | Onsets for ε² |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, x in R.items():
        P = x["primary"]
        fmc = (f"{f3(x['fm_secondary']['T'])} [{f3(x['fm_secondary']['lo'])}, {f3(x['fm_secondary']['hi'])}]"
               if x["fm_secondary"] else "not run")
        L.append(f"| {c} | {x['group']} | {P['n_onsets_all']} ({P['onsets_split'][0]} / {P['onsets_split'][1]}) | "
                 f"{P['R_c']:.2f} | {f3(P['T'])} [{f3(P['lo'])}, {f3(P['hi'])}] | {P['p_crt']:.3f} | {P['q']:.3f} | "
                 f"**{x['class']}** | {x['class_pooled']} | {x['class_bootstrap']} | {x['class_2delta']} | "
                 f"{'; '.join(feat(f) for f in x['top3'])} | {fmc} | {x['power']['md_grounded']:.3f} | "
                 f"{x['power']['n_for_eps2']:,.0f} |")
    L += ["", "Counts by class: " + "; ".join(
        f"{k.replace('class_', '') if k != 'class' else 'primary'}: " + ", ".join(f"{cl} {n}" for cl, n in v.items())
        for k, v in o["counts"].items()),
          "", "Per-lead QRS, ST and T effects are in per-recording lead-SD units (b's amplitudes are scale-free within "
          "each recording); hr in bpm; qrs_width in ms (proxy); pr, qrs duration (m) and qtc in ms. True lead names. "
          "The FM column is secondary (revision 20 (d); its own split: quarters for the positive controls, halves "
          "otherwise)."]
    (OUT / "codemap.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
