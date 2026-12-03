"""
Real-Driver Strength on the Δp Scale (Plan Revision 19, report only)
=====================================================================
The bias of a UC code scales with Δp = P(context | onset) - P(context | no onset). With the context present in a share
q of pairs, Δp is bounded by q for codes that avoid the context and by 1 - q for codes that seek it, so |ln OR| is not a
matching scale. This script maps each real code to the latent γ with the same |Δp|.

Real codes   the 25 codes of revision 18 (5 positive controls, 9 ambiguous codes, 11 C1 controls); at-risk pairs =
             between-episode pairs without the code at t (plan 2.4); context = ED-only next stay.
             raw       P(ED | onset) - P(ED | no onset), and the base rate P(ED) of the at-risk pool.
             adjusted  from the 2.4 model (onset ~ setting at t+1 + setting at t + coding switch + unknown + log gap
                       + age + sex; gonogo/part1/recording_route.logit_cluster, refitted here): for each pair, Bayes with
                       the pool's setting shares π_s and the model's onset probabilities p_i(s) at the pair's covariates,
                       P(ED | onset, x_i) = π_ED p_i(ED) / Σ_s π_s p_i(s), P(ED | no onset, x_i) likewise with 1 - p_i(s);
                       Δp_adj = mean over onset pairs - mean over non-onset pairs.
Latent       UC onsets with weights exp(α score(x) + γ u), u ~ Bernoulli(q) independent of x (a binary additive shift of
             the change): P(u | onset) = q e^γ / (q e^γ + 1 - q); P(u | no onset) = (q - f P(u | onset)) / (1 - f), f the
             UC onset fraction. Checked against latent_sweep.generate (8 draws x 6 UC codes per grid γ).
Mapping      γ_eq solves Δp_latent(γ) = |Δp| (Δp_latent increases in γ >= 0; codes with |Δp| beyond its range are
             flagged). The semi-synthetic driver (OR 10, γ_mix = 1) is mapped the same way from its measured Δp on the
             rev-12 sweep labels.

Output: outputs/part2/compare/driver_delta_p.{csv,md,json}
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gonogo" / "part1"))
sys.path.insert(0, str(ROOT / "gonogo" / "part2"))
OUT = ROOT / "outputs" / "part2" / "compare"
ROLES = {"positive control": ["I44", "I45", "I47", "I48", "I49"],
         "ambiguous": ["I10", "I12", "I25", "I27", "I50", "I69", "I73", "I85", "I95"],
         "C1 control": ["G43", "J06", "K21", "K22", "K29", "K57", "K59", "K64", "K80", "N40", "Z96"]}
GRID = (0.0, 0.5, 1.0, 2.0, 4.0)


def real_codes():
    import recording_route as rr
    from linkage import load_z
    from pairs import OUT as P1
    pairs, z = pd.read_parquet(P1 / "pairs.parquet"), load_z()
    C = sp.load_npz(P1 / "codes_full.npz").tocsc()
    names = list(np.load(P1 / "codes_full_names.npy"))
    keep = ~z["same_episode"].values
    t, t1 = pairs["idx_t"].values[keep], pairs["idx_t1"].values[keep]
    Z = z[keep].reset_index(drop=True)
    subj = pairs["subject_id"].values[keep]
    d = lambda col, level: (Z[col].values == level).astype(float)
    switch = ((Z["coding_t"] == "icd9") & (Z["coding_t1"] == "icd10")).values.astype(float)
    unknown = ((Z["coding_t"] == "unknown") | (Z["coding_t1"] == "unknown")).values.astype(float)
    X = np.column_stack([np.ones(len(Z)), d("setting_t1", "ed_only"), d("setting_t1", "ed_admitted"), switch,
                         d("setting_t", "ed_only"), d("setting_t", "ed_admitted"), unknown,
                         Z["log_gap"].values, Z["age"].values / 10, Z["male"].values.astype(float)])
    ed = d("setting_t1", "ed_only").astype(bool)
    rows = []
    for role, codes in ROLES.items():
        for c in codes:
            col = C[:, names.index(c)]
            yt, yt1 = col[t].toarray().ravel() > 0, col[t1].toarray().ravel() > 0
            risk = ~yt
            on = yt1[risk]
            Xr, edr = X[risk], ed[risk]
            beta, _ = rr.logit_cluster(Xr, on.astype(float), subj[risk])
            # onset probability of every at-risk pair under each setting at t+1 (columns 1, 2 = ED only, ED admitted)
            pr = {}
            for s, (e1, e2) in {"ed_only": (1, 0), "ed_admitted": (0, 1), "inpatient": (0, 0)}.items():
                Xs = Xr.copy()
                Xs[:, 1], Xs[:, 2] = e1, e2
                pr[s] = 1 / (1 + np.exp(-Xs @ beta))
            s1 = Z["setting_t1"].values[risk]
            pi = {s: float((s1 == s).mean()) for s in pr}
            num_on = pi["ed_only"] * pr["ed_only"]
            den_on = sum(pi[s] * pr[s] for s in pr)
            num_off = pi["ed_only"] * (1 - pr["ed_only"])
            den_off = sum(pi[s] * (1 - pr[s]) for s in pr)
            ped_on, ped_off = num_on / den_on, num_off / den_off
            rows.append({"code": c, "role": role, "at_risk": int(risk.sum()), "onsets": int(on.sum()),
                         "base_rate_ED": float(edr.mean()), "P_ED_onset": float(edr[on].mean()),
                         "P_ED_no_onset": float(edr[~on].mean()),
                         "dp_raw": float(edr[on].mean() - edr[~on].mean()),
                         "dp_adj": float(ped_on[on].mean() - ped_off[~on].mean()),
                         "OR_onset_ED_adj": float(np.exp(beta[1]))})
            print(f"{c}: base {rows[-1]['base_rate_ED']:.3f}, Δp raw {rows[-1]['dp_raw']:+.3f}, adj {rows[-1]['dp_adj']:+.3f}",
                  flush=True)
    return pd.DataFrame(rows)


def latent_dp(gamma, q, f):
    pu_on = q * np.exp(gamma) / (q * np.exp(gamma) + 1 - q)
    return pu_on - (q - f * pu_on) / (1 - f)


def latent_check():
    import latent_sweep as ls
    C = ls.calib()
    out = {g: [] for g in GRID}
    fr = []
    for dr in range(8):
        G = ls.generate(C, dr)
        u = G["u"].astype(bool)
        for c in G["codes"]:
            if c["kind"] != "UC":
                continue
            on = c["a"] > 0
            out[c["gamma"]].append(u[on].mean() - u[~on].mean())
            fr.append(on.mean())
    return {g: float(np.mean(v)) for g, v in out.items()}, float(C["q"]), float(np.median(fr))


def semisynth_driver():
    import semisynth as ss
    d = ss.load_pool("b")
    L = np.load(ss.OUTD / "sweep_labels.npz")
    ed = d["ed1"].astype(bool)
    n = len(ed)
    vals = []
    for k in L.files:
        if k.startswith("UC__") and k.endswith("__1.0__rec"):
            on = np.zeros(n, bool)
            on[L[k]] = True
            vals.append(ed[on].mean() - ed[~on].mean())
    return float(np.mean(vals)), float(ed.mean()), len(vals)


def invert(dp, q, f):
    if dp <= 0:
        return 0.0
    hi = 12.0
    if dp >= latent_dp(hi, q, f):
        return np.nan
    return float(brentq(lambda g: latent_dp(g, q, f) - dp, 0.0, hi))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    emp, q, f = latent_check()
    curve = {g: {"analytic": float(latent_dp(g, q, f)), "empirical": emp[g]} for g in GRID}
    df = real_codes()
    df["gamma_eq_adj"] = [invert(abs(v), q, f) for v in df.dp_adj]
    df["gamma_eq_raw"] = [invert(abs(v), q, f) for v in df.dp_raw]
    df["direction"] = np.where(df.dp_adj < 0, "avoids", "seeks")
    dp_ss, base_ss, n_ss = semisynth_driver()
    g_ss = invert(abs(dp_ss), q, f)
    df.to_csv(OUT / "driver_delta_p.csv", index=False)
    summ = {}
    for col in ("gamma_eq_adj", "gamma_eq_raw"):
        v = df[col].dropna().values
        summ[col] = {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)),
                     "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
    out = {"latent_q": q, "latent_uc_onset_fraction": f, "latent_curve": {str(g): v for g, v in curve.items()},
           "max_avoid_dp_latent_scale": q, "summary": summ,
           "semisynthetic_driver": {"dp": dp_ss, "base_rate": base_ss, "n_codes": n_ss, "gamma_eq": g_ss}}
    (OUT / "driver_delta_p.json").write_text(json.dumps(out, indent=1))
    t = df.copy()
    for c in ("base_rate_ED", "P_ED_onset", "P_ED_no_onset", "dp_raw", "dp_adj", "gamma_eq_adj", "gamma_eq_raw"):
        t[c] = t[c].map(lambda v: f"{v:+.3f}" if c.startswith("dp") else f"{v:.3f}")
    L = ["## Real-driver strength on the Δp scale (plan revision 19)", "",
         f"Context = ED-only next stay. Latent environment: q = {q:.3f}, UC onset fraction f = {f:.4f}; Δp(γ) = "
         "q e^γ/(q e^γ + 1 − q) − (q − f·P(u|onset))/(1 − f).", "",
         "| γ | " + " | ".join(f"{g:g}" for g in GRID) + " |", "|---|" + "---|" * len(GRID),
         "| Δp analytic | " + " | ".join(f"{curve[g]['analytic']:.3f}" for g in GRID) + " |",
         "| Δp empirical (8 draws x 6 UC) | " + " | ".join(f"{curve[g]['empirical']:.3f}" for g in GRID) + " |", "",
         t[["code", "role", "at_risk", "onsets", "base_rate_ED", "P_ED_onset", "P_ED_no_onset", "dp_raw", "dp_adj",
            "direction", "gamma_eq_adj", "gamma_eq_raw"]].to_markdown(index=False), ""]
    for col, lab in (("gamma_eq_adj", "adjusted Δp"), ("gamma_eq_raw", "raw Δp")):
        s = summ[col]
        L.append(f"- **Equivalent γ from {lab}:** median {s['median']:.2f}, IQR {s['q1']:.2f}–{s['q3']:.2f}, range "
                 f"{s['min']:.2f}–{s['max']:.2f} (n = {s['n']}).")
    L.append(f"- **Semi-synthetic driver (OR 10, γ_mix = 1):** Δp = {dp_ss:+.3f} on its pool (base rate {base_ss:.3f}; "
             f"{n_ss} UC codes) → equivalent γ = {g_ss:.2f}.")
    (OUT / "driver_delta_p.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
