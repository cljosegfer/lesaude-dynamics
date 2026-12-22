#!/usr/bin/env python3
"""
Secondary analysis, plan revision 20, step (c): the gate. Is ECG-FM's latent at least as sensitive to the five positive
controls as b?

Fixed in revision 20 ("Decisions before the gate", recorded before this ran):
  Projections  PCA of the embedding changes De = e_t+1 - e_t over the 17,264 stable usable between-episode pairs of
               folds 0-9 (disjoint from the gate's folds 10-19):
                 raw64   centred, not whitened, raw units, k = 64      (primary)
                 raw128  the same, k = 128                              (sensitivity)
                 std64   each coordinate of De divided by its SD on the same pairs, then centred PCA, k = 64;
                         fm = W'(e / s)                                  (exploratory; cannot change the gate)
  Residuals    gonogo/part1/gain.py's run_one, unchanged, with fm passed through its h channel: state "bhm" = [b, fm, m],
               target "h" = Dfm (z-scored per dimension over the analysis pairs), Z = z + A (frozen file, SHA-checked),
               clean subset, 3 seeds, logistic propensity, residuals saved -> outputs/fm/gate/<variant>/
  b            b's 3d/3e runs outputs/phase05/8_3d_b/gain/clean_bm_b_z+A_<code>.resid.npz, read only
  Inference    gonogo/part2/semisynth.py infer(), unchanged: residuals in raw units (ry x sd); M = Ledoit-Wolf precision
               (gonogo/phase05/psi2.py metrics) of the representation's raw stable-pair changes over the stable usable
               pairs of folds 10-19; quarters 10-14 vs 15-19; 400 patient bootstraps per quarter; 500 CRT draws from
               pi = 1[ra > 0] - ra (checked against the onset count); seed 20261222 + 100 x code index, the same for
               every representation (paired draws)
  Gate         FM passes if #controls with T - 1.96 sqrt(Var T) > 0 under raw64 >= b's, and I48 is among them.

Output: outputs/fm/gate/{proj_<variant>.npz, <variant>/..., gate.json, gate.md}

Run (PYTHONPATH as for gain.py; no fairseq needed):
  python gonogo/fm/gate.py
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parents[2]
for sub in ("gonogo/part1", "gonogo/phase05", "gonogo/part2"):
    sys.path.insert(0, str(REPO / sub))
import gain  # noqa: E402
import semisynth  # noqa: E402
from psi2 import metrics  # noqa: E402

FM_OUT = REPO / "outputs" / "fm"
GATE = FM_OUT / "gate"
FROZEN = REPO / "outputs" / "phase05" / "freeze" / "label_sets.json"
B_RUNS = REPO / "outputs" / "phase05" / "8_3d_b" / "gain"
CODES = ["I44", "I45", "I47", "I48", "I49"]
VARIANTS = {"raw64": ("raw", 64, "primary"), "raw128": ("raw", 128, "sensitivity"), "std64": ("std", 64, "exploratory")}
FIT_FOLDS, GATE_FOLDS = range(0, 10), range(10, 20)
COND, STATE, TARGET = "z+A", "bhm", "h"
N_CRT, N_BOOT, SEED = 500, 400, 20261222


# ---------------------------------------------------------------- data (as gain.py main() builds it)

def build_data():
    pairs, yt, yt1, vocab, b_lookup, b, b_names = gain.load_pairs()
    data = {"pairs": pairs, "yt": yt, "yt1": yt1, "vocab": vocab, "b": b, "b_lookup": b_lookup, "b_names": b_names,
            "z": gain.load_z()}
    mz = np.load(gain.OUT / "m.npz")
    data["m"], data["m_names"] = mz["m"], [str(n) for n in mz["names"]]
    data["m_lookup"] = pd.Series(np.arange(len(mz["rows"])), index=mz["rows"])
    has_m = mz["has_m"][data["m_lookup"].loc[pairs["idx_t"].values].values] \
        & mz["has_m"][data["m_lookup"].loc[pairs["idx_t1"].values].values]
    data["usable"] = pairs["has_b"].values & has_m & ~data["z"]["same_episode"].values
    full = sp.load_npz(gain.OUT / "codes_full.npz").tocsr()
    data["full_names"] = [str(n) for n in np.load(gain.OUT / "codes_full_names.npy")]
    data["full_t"] = full[pairs["idx_t"].values].tocsc()
    data["full_t1"] = full[pairs["idx_t1"].values].tocsc()
    cols, names = [], []
    for c in sorted(gain.label_sets()["A"]):
        at, at1 = gain.presence(data, c)
        cols += [at1 & ~at, at & ~at1]
        names += [f"{c}_onset", f"{c}_resolution"]
    data["label_trans"] = {"A": (np.stack(cols, 1).astype(np.uint8), names)}
    return data


def stable_pairs(data, folds):
    p = data["pairs"]
    sel = data["usable"] & p["stable"].values & np.isin(p["fold"].values, list(folds))
    return p[sel]


# ---------------------------------------------------------------- projections

def projections(data, emb, rows):
    lk = pd.Series(np.arange(len(rows)), index=rows)
    P = stable_pairs(data, FIT_FOLDS)
    De = emb[lk.loc[P["idx_t1"].values].values].astype(np.float64) - emb[lk.loc[P["idx_t"].values].values]
    out = {}
    for name, (kind, k, role) in VARIANTS.items():
        s = De.std(0) if kind == "std" else np.ones(De.shape[1])
        X = De / s
        X = X - X.mean(0)
        _, sv, Vt = np.linalg.svd(X, full_matrices=False)
        ev = sv ** 2
        W = Vt[:k].T / s[:, None]                                    # fm = W'e, i.e. W_k'(e / s)
        fm = (emb.astype(np.float64) @ W).astype(np.float32)
        out[name] = {"fm": fm, "W": W, "s": s, "share": float(ev[:k].sum() / ev.sum()), "n_fit": int(len(P)),
                     "kind": kind, "k": k, "role": role}
        np.savez(GATE / f"proj_{name}.npz", rows=rows, fm=fm, W=W, s=s, ev=ev)
        print(f"{name}: k={k}, share of {'standardized ' if kind == 'std' else ''}stable-change variance "
              f"{out[name]['share']:.4f} (fit on {len(P):,} pairs)", flush=True)
    return out


# ---------------------------------------------------------------- residual runs

def gain_args(variant):
    saved = sys.argv
    sys.argv = ["gain.py", "--state", STATE, "--targets", TARGET, "--subset", "clean", "--conds", COND,
                "--codes", ",".join(CODES), "--save-residuals", "--label-sets", str(FROZEN),
                "--h-tag", f"ecgfm_{variant}", "--out-dir", str(GATE / variant)]
    try:
        return gain.parse_args()
    finally:
        sys.argv = saved


def run_residuals(data, proj, rows):
    for name, pr in proj.items():
        args = gain_args(name)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        fp = hashlib.sha256(pr["fm"].tobytes()).hexdigest()
        meta = out / "projection.json"
        if meta.exists() and json.loads(meta.read_text())["fm_sha256"] != fp:
            sys.exit(f"STOP: {out} holds runs of another projection")
        meta.write_text(json.dumps({"fm_sha256": fp, "kind": pr["kind"], "k": pr["k"], "share": pr["share"]}, indent=1))
        data["h"], data["h_lookup"] = pr["fm"], pd.Series(np.arange(len(rows)), index=rows)
        for code in CODES:
            path = out / f"clean_{STATE}_{TARGET}_{COND}_{code}.json"
            if path.exists() and json.loads(path.read_text())["hparams"] == gain.hparams(args, COND) \
                    and path.with_name(path.stem + ".resid.npz").exists():
                continue
            print(f"{name}: clean state=[b, fm, m] Dfm Z={COND} {code}", flush=True)
            gain.run_one(data, code, TARGET, COND, path, args)
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- inference

def noise_floor(data, rep, proj, rows):
    """Raw stable-pair changes of the representation over the stable usable pairs of folds 10-19."""
    P = stable_pairs(data, GATE_FOLDS)
    if rep == "b":
        lk, arr = data["b_lookup"], data["b"]
    else:
        lk, arr = pd.Series(np.arange(len(rows)), index=rows), proj[rep]["fm"]
    X = arr[lk.loc[P["idx_t1"].values].values].astype(np.float64) - arr[lk.loc[P["idx_t"].values].values]
    M, diag = metrics(X)
    return M["lw"], diag, int(len(P))


def run_files(rep, code):
    if rep == "b":
        base = B_RUNS / f"clean_bm_b_{COND}_{code}"
    else:
        base = GATE / rep / f"clean_{STATE}_{TARGET}_{COND}_{code}"
    return Path(str(base) + ".json"), Path(str(base) + ".resid.npz"), Path(str(base) + ".pairs.npz")


def infer_one(rep, code, M):
    fj, fr, fp = run_files(rep, code)
    r, z, pp = json.loads(fj.read_text()), np.load(fr), np.load(fp)
    ra, ry, folds, subj, sd = (z["ra"].astype(np.float64), z["ry"].astype(np.float64), z["folds"].astype(int),
                               z["subj"], z["sd"].astype(np.float64))
    a = pp["a"].astype(bool)
    n_on = int(r["n_onsets"])
    check = {"onsets_json": n_on, "onsets_pairs": int(a.sum()), "onsets_from_ra": int((ra > 0).sum())}
    pi = (ra > 0).astype(np.float64) - ra
    refit = not (check["onsets_from_ra"] == n_on == check["onsets_pairs"] and np.array_equal(ra > 0, a)
                 and (pi > 0).all() and (pi < 1).all())
    if refit:
        raise SystemExit(f"STOP: pi cannot be recovered for {rep} {code} ({check}); the declared refit is needed")
    _, inv = np.unique(subj, return_inverse=True)
    n = len(ra)
    semisynth.S.update(inv=inv, d={"fold": folds}, M=M,
                       Smat=sp.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(inv.max() + 1, n)))
    rng = np.random.default_rng(SEED + 100 * CODES.index(code))
    res = semisynth.infer(ra, [ry * sd[None]], {"main": (1.0,)}, rng, pi=pi, n_crt=N_CRT, n_boot=N_BOOT,
                          split=semisynth.QUARTERS)["main"]
    q = [int((a & np.isin(folds, list(qq))).sum()) for qq in semisynth.QUARTERS]
    return {**res, "n_pairs": int(n), "n_onsets": n_on, "onsets_q1014": q[0], "onsets_q1519": q[1],
            "n_patients": int(inv.max() + 1), "dims": int(ry.shape[1]), "pi_check": check, "pi_refit": refit,
            "rows_sha256": hashlib.sha256(pp["rows"].astype(np.int64).tobytes()).hexdigest(), "seed": SEED + 100 * CODES.index(code)}


def main():
    t0 = time.time()
    GATE.mkdir(parents=True, exist_ok=True)
    gain.LABEL_SETS_PATH = str(FROZEN)
    gain.label_sets()                                            # SHA check of the frozen file
    data = build_data()
    print(f"usable pairs {data['usable'].sum():,}", flush=True)
    ez = np.load(FM_OUT / "ecgfm_emb.npz")
    rows, emb = ez["rows"], ez["emb"]
    proj = projections(data, emb, rows)
    run_residuals(data, proj, rows)

    reps = ["b"] + list(VARIANTS)
    res, floors = {}, {}
    for rep in reps:
        M, diag, n_st = noise_floor(data, rep, proj, rows)
        floors[rep] = {"stable_pairs_10_19": n_st, **diag}
        res[rep] = {}
        for code in CODES:
            res[rep][code] = infer_one(rep, code, M)
            x = res[rep][code]
            print(f"{rep:7s} {code}: T {x['T']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] p_crt {x['p_crt']:.4f} "
                  f"perc [{x['perc_lo']:+.4f}, {x['perc_hi']:+.4f}] onsets {x['onsets_q1014']}/{x['onsets_q1519']}",
                  flush=True)
    for code in CODES:                                           # same analysis pairs for every representation
        shas = {rep: res[rep][code]["rows_sha256"] for rep in reps}
        assert len(set(shas.values())) == 1, (code, shas)

    count = {rep: [c for c in CODES if res[rep][c]["lo"] > 0] for rep in reps}
    rule = lambda rep: bool(len(count[rep]) >= len(count["b"]) and "I48" in count[rep])
    gate = {"rule": "FM passes if #controls with lower bound > 0 under raw64 >= b's, and I48 is among them",
            "b_controls_lo_gt_0": count["b"],
            **{f"{v}_controls_lo_gt_0": count[v] for v in VARIANTS},
            **{f"{v}_meets_rule": rule(v) for v in VARIANTS},
            "outcome": "PASS" if rule("raw64") else "FAIL"}
    if gate["outcome"] == "FAIL":
        gate["record"] = "FM less sensitive to code transitions than b"
    if not rule("raw64") and rule("std64"):
        gate["std64_note"] = "only the exploratory variant meets the rule: a hypothesis, not a finding"
    out = {"gate": gate, "results": res, "noise_floor": floors,
           "projections": {v: {k: proj[v][k] for k in ("kind", "k", "role", "share", "n_fit")} for v in VARIANTS},
           "settings": {"cond": COND, "state": "[b, fm, m]", "subset": "clean", "split": "folds 10-14 vs 15-19",
                        "n_crt": N_CRT, "n_boot": N_BOOT, "seed": SEED, "frozen_sha256": gain.FROZEN_SHA},
           "time_s": round(time.time() - t0, 1)}
    (GATE / "gate.json").write_text(json.dumps(out, indent=1))

    L = ["# Gate: ECG-FM vs b on the five positive controls (secondary analysis, plan revision 20)", "",
         "Folds 10-19, clean subset, Z = z + A; ψ̂² = T = θ̂_A′Mθ̂_B with A = folds 10-14, B = folds 15-19; interval "
         "T ± 1.96 √Var(T) (bias-corrected plug-in variance, 400 patient bootstraps per quarter); CRT p from 500 draws "
         "of π̂; percentile interval secondary. b is computed fresh with the same code (secondary to b's Phase 0.5 "
         "numbers).", "",
         "| Code | Onsets (10-14 / 15-19) | " + " | ".join(f"{r} ψ̂² [interval], CRT p" for r in reps) + " |",
         "|---|---|" + "---|" * len(reps)]
    for code in CODES:
        x0 = res["b"][code]
        cells = [f"{res[r][code]['T']:+.3f} [{res[r][code]['lo']:+.3f}, {res[r][code]['hi']:+.3f}]"
                 f"{'*' if res[r][code]['lo'] > 0 else ''}, {res[r][code]['p_crt']:.3f}" for r in reps]
        L.append(f"| {code} | {x0['n_onsets']} ({x0['onsets_q1014']} / {x0['onsets_q1519']}) | " + " | ".join(cells) + " |")
    L += ["", "\\* lower bound > 0.", "",
          "| Representation | Role | Controls with lower bound > 0 | Meets the rule |", "|---|---|---|---|",
          f"| b | comparator | {', '.join(count['b']) or 'none'} ({len(count['b'])}) | — |"]
    for v, (kind, k, role) in VARIANTS.items():
        L.append(f"| {v} | {role} | {', '.join(count[v]) or 'none'} ({len(count[v])}) | {'yes' if rule(v) else 'no'} |")
    L += ["", f"**Gate (declared rule, raw64): {gate['outcome']}.**"
          + (f" Recorded: \"{gate['record']}\"." if "record" in gate else "")
          + (f" {gate['std64_note']}." if "std64_note" in gate else "")]
    L += ["", "Percentile intervals (secondary):", "", "| Code | " + " | ".join(reps) + " |", "|---|" + "---|" * len(reps)]
    for code in CODES:
        L.append(f"| {code} | " + " | ".join(f"[{res[r][code]['perc_lo']:+.3f}, {res[r][code]['perc_hi']:+.3f}]"
                                            for r in reps) + " |")
    L += ["", "Projections (fit: stable usable pairs of folds 0-9): " + "; ".join(
        f"{v} share {proj[v]['share']:.3f}" for v in VARIANTS),
          "Noise floor (stable usable pairs of folds 10-19): " + "; ".join(
              f"{r} {floors[r]['stable_pairs_10_19']:,} pairs, LW shrinkage {floors[r]['lw_shrinkage']}" for r in reps)]
    (GATE / "gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
