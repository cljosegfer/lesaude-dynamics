#!/usr/bin/env python3
"""
Shared bias direction (plan revision 21, "reading notes (2)", item 1; recorded before computing). Descriptive.

Rotation codes  the 182 rotation runs on Δb (outputs/phase05/9_3e_b/gain, 5 rotation groups); residuals cover folds
                0-19, so folds 10-19 are used: half A = 10-14, half B = 15-19; the map's metric M (folds 10-19).
Coordinates     u = S^{-1/2} D^{-1} θ, so u_i·u_j = θ_i' M θ_j and |u|² = ψ².
Weights         w_c = Σ (a - π̂)² over the folds used (the R-learner's information).
(a)             d = Σ w_c u_c / Σ w_c; |d|² plug-in and cross-fitted d_A·d_B; the mean pairwise cosine, cross-fitted
                (mean over ordered pairs i≠j of cos(u_i^A, u_j^B), patient-disjoint halves) and plug-in. Stop rule on
                the cross-fitted cosine's interval: if it includes 0, (b) and (c) are not computed.
(b), (c)        cosine with d, cross-fitted ½[cos(u_c^A, d_B) + cos(u_c^B, d_A)] and plug-in; share of ψ̂² along d,
                (u_c^A·e)(u_c^B·e) / T_c with e = d/|d| and T_c = u_c^A·u_c^B (the map's ψ̂², asserted), where T_c > 0.
Intervals       one joint patient bootstrap, 1,000 draws, seed 20261223, patients resampled within each half, the
                same draws for all 212 codes (182 rotation + 30 map); d re-estimated in every draw; percentile.
I50 note        I50's T effects expected from its HR effect alone (reading notes (1) slopes) and the correlation of
                I50's and J06's T effects across the 12 leads.

Output: outputs/codemap/alignment.{json,md}.

Run (CPU):
  python -I gonogo/codemap/alignment.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "codemap"))
import codemap as CM  # noqa: E402

G = CM.G
OUT = CM.OUT
ROT = REPO / "outputs" / "phase05" / "9_3e_b" / "gain"
A_FOLDS, B_FOLDS = tuple(range(10, 15)), tuple(range(15, 20))
N_BOOT, SEED = 1000, 20261223
HIGHLIGHT = ["I48", "E87", "I50", "J06"]
TRIO = ["E87", "I50", "J06"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load(path):
    z = np.load(path)
    u, inv = np.unique(z["subj"], return_inverse=True)
    ra, ry = z["ra"].astype(np.float64), z["ry"].astype(np.float64)
    num = np.zeros((len(u), ry.shape[1]))
    np.add.at(num, inv, ra[:, None] * ry)
    den = np.bincount(inv, weights=ra ** 2, minlength=len(u))
    pf = np.zeros(len(u), int)
    pf[inv] = z["folds"].astype(int)
    return {"subj": u, "num": num, "den": den, "fold": pf, "sd": z["sd"].astype(np.float64)}


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def i50_note(R, rd):
    """For item 3: I50's T effects expected from its HR effect alone, and the I50-J06 T-profile correlation."""
    coup = rd["coupling"]["per_feature"]
    F50 = {f["feature"]: f for f in R["I50"]["features"]}
    F06 = {f["feature"]: f for f in R["J06"]["features"]}
    th50 = F50["hr"]["theta"]
    obs = np.array([F50[f"t_{l}"]["theta"] for l in LEADS])
    exp_ = np.array([coup[f"t_{l}"]["slope_hr"] * th50 for l in LEADS])
    j06 = np.array([F06[f"t_{l}"]["theta"] for l in LEADS])
    return {"theta_hr": th50, "t_observed": dict(zip(LEADS, obs.tolist())),
                       "t_expected_from_hr": dict(zip(LEADS, exp_.tolist())),
                       "t_excl0": {l: bool(F50[f"t_{l}"]["ci95"][0] > 0 or F50[f"t_{l}"]["ci95"][1] < 0) for l in LEADS},
                       "mean_t_observed": float(obs.mean()), "mean_t_expected": float(exp_.mean()),
                       "j06_t": dict(zip(LEADS, j06.tolist())), "corr_t_i50_j06": float(np.corrcoef(obs, j06)[0, 1])}


def main():
    o = json.loads((OUT / "codemap.json").read_text())
    rd = json.loads((OUT / "reading.json").read_text())
    R = o["results"]
    fix = json.loads((REPO / "gonogo" / "lead_name_fix.json").read_text())["feature_map_repo_to_true"]

    # ---- metric and whitening
    data = G.build_data()
    b_names = list(data["b_names"])
    fl = CM.floor(CM.stable_deltas(data, data["b"], data["b_lookup"], CM.HI))
    lam, V = np.linalg.eigh(fl["Sigma"])
    S_mhalf, S_half = V @ np.diag(lam ** -0.5) @ V.T, V @ np.diag(lam ** 0.5) @ V.T
    whiten = lambda th: (th / fl["sd"]) @ S_mhalf.T                  # θ (raw) -> u; works on (..., 39)
    assert np.allclose(S_mhalf.T @ S_mhalf, np.linalg.inv(fl["Sigma"]))

    # ---- codes
    rot = sorted(ROT.glob("clean_bm_b_z+rot*_*.resid.npz"))
    rot_codes = [re.match(r"clean_bm_b_z\+rot(\d+)_(.+)\.resid\.npz", p.name).group(2) for p in rot]
    assert len(rot) == 182 and len(set(rot_codes)) == 182, len(rot)
    map_codes = list(R)
    paths = {("rot", c): p for c, p in zip(rot_codes, rot)} | {("map", c): CM.files("b", c)[1] for c in map_codes}
    P = {k: load(p) for k, p in paths.items()}
    for k, p in P.items():
        assert sorted(set(p["fold"].tolist())) == list(range(20)) or k[0] == "map", k

    # ---- joint bootstrap over the union of patients, within halves
    halves = {"A": A_FOLDS, "B": B_FOLDS}
    gl = {h: np.unique(np.concatenate([p["subj"][np.isin(p["fold"], f)] for p in P.values()])) for h, f in halves.items()}
    rng = np.random.default_rng(SEED)
    W = {h: rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT).astype(np.float32) for h, g in gl.items()}
    print(f"patients: A {len(gl['A']):,}, B {len(gl['B']):,}", flush=True)
    th, thr, den, denr = {}, {}, {}, {}                 # point and bootstrap, per code and half (raw units)
    for k, p in P.items():
        for h, f in halves.items():
            m = np.isin(p["fold"], f)
            idx = np.searchsorted(gl[h], p["subj"][m])
            num_h, den_h = p["num"][m], p["den"][m]
            th[k, h], den[k, h] = num_h.sum(0) / den_h.sum() * p["sd"], den_h.sum()
            Wn = W[h][:, idx]
            nr, dr = Wn @ num_h.astype(np.float32), Wn @ den_h.astype(np.float32)
            thr[k, h], denr[k, h] = nr.astype(np.float64), dr.astype(np.float64)   # numerators; θ below
        nA, nB = thr[k, "A"], thr[k, "B"]
        dA, dB = denr[k, "A"], denr[k, "B"]
        th[k, "F"] = (p["num"][np.isin(p["fold"], CM.HI)].sum(0) / p["den"][np.isin(p["fold"], CM.HI)].sum()) * p["sd"]
        den[k, "F"] = den[k, "A"] + den[k, "B"]
        thr[k, "F"] = (nA + nB) / (dA + dB)[:, None] * p["sd"]
        thr[k, "A"], thr[k, "B"] = nA / dA[:, None] * p["sd"], nB / dB[:, None] * p["sd"]
        denr[k, "F"] = dA + dB
    print("bootstrap θ done", flush=True)

    U = {(k, h): whiten(th[k, h]) for k in P for h in ("A", "B", "F")}
    Ur = {(k, h): whiten(thr[k, h]) for k in P for h in ("A", "B", "F")}

    # the map's ψ̂² is T = u^A·u^B (asserted)
    for c in map_codes:
        T = float(U[("map", c), "A"] @ U[("map", c), "B"])
        assert abs(T - R[c]["primary"]["T"]) <= 1e-5 * max(1.0, abs(T)), (c, T, R[c]["primary"]["T"])

    # ---- (a) d and the mean pairwise cosine
    rk = [("rot", c) for c in rot_codes]

    def direction(h, boot):
        if boot:
            u = np.stack([Ur[k, h] for k in rk], 1)                  # (B, 182, 39)
            w = np.stack([denr[k, h] for k in rk], 1)                # (B, 182)
            return (w[..., None] * u).sum(1) / w.sum(1)[:, None]
        u = np.stack([U[k, h] for k in rk])
        w = np.array([den[k, h] for k in rk])
        return (w[:, None] * u).sum(0) / w.sum()

    d = {h: direction(h, False) for h in ("A", "B", "F")}
    dr = {h: direction(h, True) for h in ("A", "B", "F")}

    def mean_cos_cf(uA, uB):                                         # (…, n, 39) each
        C = np.einsum("...ik,...jk->...ij", unit(uA), unit(uB))
        n = C.shape[-1]
        return (C.sum((-1, -2)) - np.trace(C, axis1=-2, axis2=-1)) / (n * (n - 1))

    def mean_cos_plugin(u):
        C = np.einsum("...ik,...jk->...ij", unit(u), unit(u))
        n = C.shape[-1]
        return (C.sum((-1, -2)) - n) / (n * (n - 1))

    uA, uB, uF = (np.stack([U[k, h] for k in rk]) for h in ("A", "B", "F"))
    uAr, uBr, uFr = (np.stack([Ur[k, h] for k in rk], 1) for h in ("A", "B", "F"))
    a = {"n_codes": 182, "folds": "10-19 (A 10-14, B 15-19)",
         "norm2_plugin": float(d["F"] @ d["F"]), "norm2_plugin_ci": pct((dr["F"] ** 2).sum(1)),
         "norm2_crossfit": float(d["A"] @ d["B"]), "norm2_crossfit_ci": pct((dr["A"] * dr["B"]).sum(1)),
         "weighted_mean_T_rot": float(np.average((uA * uB).sum(1), weights=[den[k, "F"] for k in rk])),
         "mean_cos_crossfit": float(mean_cos_cf(uA, uB)), "mean_cos_crossfit_ci": pct(mean_cos_cf(uAr, uBr)),
         "mean_cos_plugin": float(mean_cos_plugin(uF)), "mean_cos_plugin_ci": pct(mean_cos_plugin(uFr))}
    d_sd = S_half @ d["F"]                                            # d in SD units of each feature's change
    order = np.argsort(-np.abs(d_sd))
    a["d_top_features_sd"] = [(fix.get(b_names[i], b_names[i]), float(d_sd[i])) for i in order[:8]]
    lo, hi = a["mean_cos_crossfit_ci"]
    a["shared_direction_detected"] = bool(lo > 0 or hi < 0)
    out = {"settings": {"rotation_dir": str(ROT.relative_to(REPO)), "n_boot": N_BOOT, "seed": SEED,
                        "halves": {"A": list(A_FOLDS), "B": list(B_FOLDS)}, "weights": "sum (a - pi)^2",
                        "patients": {h: int(len(g)) for h, g in gl.items()}},
           "a": a}
    print(json.dumps(a, indent=1), flush=True)
    out["i50_note"] = i50_note(R, rd)
    if not a["shared_direction_detected"]:
        out["note"] = "no shared bias direction detected; |d| uninformative; (b) and (c) not computed"
        (OUT / "alignment.json").write_text(json.dumps(out, indent=1))
        report(out, o)
        return

    # ---- (b), (c) cosines with d and share of ψ̂² along d
    e, er = d["F"] / np.linalg.norm(d["F"]), unit(dr["F"])
    cosf = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    cosr = lambda X, Y: (unit(X) * unit(Y)).sum(-1)
    res = {}
    for c in map_codes:
        k = ("map", c)
        cf = 0.5 * (cosf(U[k, "A"], d["B"]) + cosf(U[k, "B"], d["A"]))
        cfr = 0.5 * (cosr(Ur[k, "A"], dr["B"]) + cosr(Ur[k, "B"], dr["A"]))
        pl, plr = cosf(U[k, "F"], d["F"]), cosr(Ur[k, "F"], dr["F"])
        T = float(U[k, "A"] @ U[k, "B"])
        share = (float((U[k, "A"] @ e) * (U[k, "B"] @ e) / T) if T > 0 else None)
        sr = ((Ur[k, "A"] * er).sum(1) * (Ur[k, "B"] * er).sum(1) / (Ur[k, "A"] * Ur[k, "B"]).sum(1))
        res[c] = {"group": R[c]["group"], "class": R[c]["class"], "T": T, "lo": R[c]["primary"]["lo"],
                  "cos_crossfit": cf, "cos_crossfit_ci": pct(cfr), "cos_plugin": pl, "cos_plugin_ci": pct(plr),
                  "share_crossfit": share,
                  "share_crossfit_ci": pct(sr) if (share is not None and R[c]["primary"]["lo"] > 0) else None,
                  "cos2_plugin": pl ** 2}
    out["b_c"] = res
    pair = {}
    for i, x in enumerate(TRIO):
        for y in TRIO[i + 1:]:
            kx, ky = ("map", x), ("map", y)
            cf = 0.5 * (cosf(U[kx, "A"], U[ky, "B"]) + cosf(U[ky, "A"], U[kx, "B"]))
            cfr = 0.5 * (cosr(Ur[kx, "A"], Ur[ky, "B"]) + cosr(Ur[ky, "A"], Ur[kx, "B"]))
            pair[f"{x}-{y}"] = {"cos_crossfit": cf, "cos_crossfit_ci": pct(cfr),
                                "cos_plugin": cosf(U[kx, "F"], U[ky, "F"]), "cos_plugin_ci": pct(cosr(Ur[kx, "F"], Ur[ky, "F"]))}
    out["pairwise_trio"] = pair

    (OUT / "alignment.json").write_text(json.dumps(out, indent=1))
    report(out, o)


def report(o, cm):
    f3 = lambda v: "—" if v is None else f"{v:+.3f}".replace("-", "−")
    ci = lambda c: "—" if c is None else f"[{f3(c[0])}, {f3(c[1])}]"
    a = o["a"]
    L = ["# Shared bias direction (revision 21, reading notes (2), item 1; descriptive)", "",
         f"182 rotation codes on Δb, folds 10–19 (A 10–14, B 15–19), the map's metric; weights Σ(a − π̂)²; joint patient "
         f"bootstrap, {o['settings']['n_boot']} draws (seed {o['settings']['seed']}), patients A "
         f"{o['settings']['patients']['A']:,}, B {o['settings']['patients']['B']:,}. Γ̂² = {cm['margins']['Gamma2']:.4f}.", "",
         "## (a) The precision-weighted mean direction d", "",
         "| Quantity | Estimate [95% CI] |", "|---|---|",
         f"| |d|² (ψ² of d), plug-in | {f3(a['norm2_plugin'])} {ci(a['norm2_plugin_ci'])} |",
         f"| |d|², cross-fitted d_A·d_B | {f3(a['norm2_crossfit'])} {ci(a['norm2_crossfit_ci'])} |",
         f"| weighted mean cross-fitted ψ² of the 182 codes | {f3(a['weighted_mean_T_rot'])} |",
         f"| **mean pairwise cosine, cross-fitted (stop rule)** | **{f3(a['mean_cos_crossfit'])} {ci(a['mean_cos_crossfit_ci'])}** |",
         f"| mean pairwise cosine, plug-in (open to shared noise) | {f3(a['mean_cos_plugin'])} {ci(a['mean_cos_plugin_ci'])} |",
         "", "d's largest components, in SD units of each feature's change: "
         + "; ".join(f"{n} {v:+.3f}".replace("-", "−") for n, v in a["d_top_features_sd"]) + ".", "",
         f"**Shared bias direction detected: {a['shared_direction_detected']}.**"]
    if "b_c" in o:
        R = o["b_c"]
        L += ["", "## (b) C1 validation controls (not in d)", "",
              "| Code | cos with d, cross-fitted [95% CI] | cos, plug-in [95% CI] |", "|---|---|---|"]
        for c, x in R.items():
            if x["group"] == "C1":
                L.append(f"| {c} | {f3(x['cos_crossfit'])} {ci(x['cos_crossfit_ci'])} | {f3(x['cos_plugin'])} {ci(x['cos_plugin_ci'])} |")
        L += ["", "## (c) All 30 map codes", "",
              "| Code | Group | Class | ψ̂² | cos with d, cross-fitted [95% CI] | cos, plug-in | share of ψ̂² along d, cross-fitted [95% CI] | cos², plug-in |",
              "|---|---|---|---|---|---|---|---|"]
        for c, x in R.items():
            b = "**" if c in HIGHLIGHT else ""
            L.append(f"| {b}{c}{b} | {x['group']} | {x['class']} | {f3(x['T'])} | {b}{f3(x['cos_crossfit'])}{b} "
                     f"{ci(x['cos_crossfit_ci'])} | {f3(x['cos_plugin'])} | {f3(x['share_crossfit'])} "
                     f"{ci(x['share_crossfit_ci']) if x['share_crossfit_ci'] else ''} | {x['cos2_plugin']:.3f} |")
        L += ["", "Pairwise cosines among E87, I50 and J06:", "",
              "| Pair | cross-fitted [95% CI] | plug-in [95% CI] |", "|---|---|---|"]
        for k, x in o["pairwise_trio"].items():
            L.append(f"| {k} | {f3(x['cos_crossfit'])} {ci(x['cos_crossfit_ci'])} | {f3(x['cos_plugin'])} {ci(x['cos_plugin_ci'])} |")
    else:
        L += ["", "No shared bias direction detected: the cross-fitted mean pairwise cosine's interval includes 0. |d| is "
              "uninformative; (b) and (c) were not computed (stop rule). The percentile interval of the plug-in |d|² "
              "lies above its estimate because a squared norm gains bootstrap noise in every draw; read the "
              "cross-fitted |d|²."]
    n5 = o["i50_note"]
    L += ["", "## For item 3: the I50 note (T effects, lead-SD units; not part of item 1's stop rule)", "",
          f"I50's HR effect {n5['theta_hr']:+.1f} bpm. Mean T effect observed {f3(n5['mean_t_observed'])}, expected "
          f"from HR alone {f3(n5['mean_t_expected'])}. Correlation of I50's and J06's T effects across the 12 leads: "
          f"{n5['corr_t_i50_j06']:+.2f}.", "", "| Lead | I50 observed | (CI excl. 0) | expected from HR | J06 observed |",
          "|---|---|---|---|---|"]
    for l in LEADS:
        L.append(f"| {l} | {f3(n5['t_observed'][l])} | {'yes' if n5['t_excl0'][l] else ''} | "
                 f"{f3(n5['t_expected_from_hr'][l])} | {f3(n5['j06_t'][l])} |")
    (OUT / "alignment.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
