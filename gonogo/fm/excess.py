#!/usr/bin/env python3
"""
Secondary analysis, plan revision 20, part (d): is there a code effect in ECG-FM's latent beyond b?

Everything here was fixed in go_no_go_plan.md, "Secondary analysis (revision 20)", (d) and "Decisions before (d)",
recorded before this script ran. In short:
  Maps        ridge Â (Δb -> Δfm64), Â_m (Δm -> Δfm64), Â_bm ([Δb, Δm] -> Δfm64) on the 17,264 stable usable pairs of
              folds 0-9; inputs centred and scaled by their SD there; one λ shared by the 64 outputs, objective
              ||Y - XB||² + λ||B||²; grid 10^-3 ... 10^3 in half decades; 5 CV folds = project folds {0,1} ... {8,9}
              (patient-level); held-out squared error summed over outputs; ties to the larger λ; refit on all pairs.
  Excess      ρ = fm64 - B b per ECG (B = Â in raw b units), so Δρ = r = Δfm64 - ÂΔb; gain.py target "r"; state "bhm"
              = [b, fm64, m] (fm64 through the h channel, as in the gate).
  Runs        gain.py run_one, unchanged (the gate's settings): r on the 28 tested codes (Z = z + A) and the 182
              rotation codes (Z = z + rot<g>); Δfm64 on the rotation codes and the 23 non-positive tested codes (the
              positive controls' gate runs are read); Δb and Δm (same state, Z = z + A) on every tested code.
  Inference   semisynth.infer, unchanged: positive controls on quarters 10-14 vs 15-19 (M from the stable usable pairs
              of folds 10-19), every other code on halves 0-9 vs 10-19 (M from folds 0-19); M = Ledoit-Wolf precision
              (psi2.metrics) of the target's raw stable-pair changes; 400 bootstraps per half; 500 CRT draws from
              π̂ = 1[ra > 0] - ra; seed 20261222 + 100 x the code's index in one fixed list. Alongside: 0.5c's own
              percentile-bootstrap statistic (gamma_b.psi2_code, 1,000 whole-sample bootstraps, seed 0).
  Margins     DerSimonian-Laird over the rotation codes: Γ̂_r² (target r) and the FM's own Γ̂² (target Δfm64), with the
              bias-corrected variance (primary) and the 0.5c bootstrap variance (alongside), with and without the
              seven flagged C0 codes. Comparator (report only): b's margin with the corrected inference.
  Hits        lower bound on r > Γ̂_r² (182 codes, bias-corrected) and BH q < 0.05 within the tier (I50: both tiers).
  Artefact    for every hit: cart / filter changed (machine_measurements.csv, study_id join), Mantel-Haenszel OR by
              setting(t+1), rerun with Z = z + A + {cart changed, filter changed} (gain.py's extra-column slot).
  Projection  share_x = 1 - T(θ_fm - Â_x θ_x) / T(θ_fm) in the Δfm64 metric, x = b, m, [b, m]; every tested code.
  Classes     hits only: share_bm >= 0.5 "classical measurement missing from b"; < 0.5 and the artefact check leaves it a
              hit "candidate sub-threshold signature"; < 0.5 otherwise "acquisition-confounded (not a candidate)";
              T(θ_fm) <= 0 "unclassified".

Output: outputs/fm/excess/{maps.npz, maps.json, gain/, excess.json, excess.md, infer_cache.json}

Run (as gate.py; GPU):
  python gonogo/fm/excess.py                 # runs everything missing, then the report
  python gonogo/fm/excess.py --report-only   # the report from the runs on disk (CPU; no new runs)
  python gonogo/fm/excess.py --runs-only --shard 0/4   # one of 4 parallel workers (runs only; GPU shared)
Workers take every n-th job of the full declared list, in priority order (r on the tested codes, r on the rotation,
Δfm64 / Δb / Δm on the tested codes, Δfm64 on the rotation), and skip finished runs, so they never overlap.
Once maps.npz exists, every later process loads the maps and ρ from it (hash-checked) instead of refitting.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import fisher_exact

REPO = Path(__file__).resolve().parents[2]
for sub in ("gonogo/part1", "gonogo/phase05", "gonogo/part2", "gonogo/fm"):
    sys.path.insert(0, str(REPO / sub))
import gain  # noqa: E402
import gate as G  # noqa: E402
import semisynth  # noqa: E402
from gamma_b import dersimonian_laird, psi2_code  # noqa: E402
from psi2 import metrics, patient_sums, theta  # noqa: E402

FM_OUT = REPO / "outputs" / "fm"
EX = FM_OUT / "excess"
GAINDIR = EX / "gain"
FROZEN = G.FROZEN
B3D = REPO / "outputs" / "phase05" / "8_3d_b" / "gain"
B3E = REPO / "outputs" / "phase05" / "9_3e_b" / "gain"
MM = Path("/snfs2/josefernandes/datasets/physionet/mimic-iv-ecg/1.0/machine_measurements.csv")
POSITIVE = ["I44", "I45", "I47", "I48", "I49"]
AMBIGUOUS = ["I10", "I12", "I25", "I27", "I50", "I69", "I73", "I85", "I95"]
LIT_ONLY = ["E87", "D64", "D50"]
LIT = ["I50", "E87", "D64", "D50"]
FLAGGED = ["E04", "E29", "E53", "E55", "E74", "E80", "J40"]
GRID = 10.0 ** np.arange(-3, 3.01, 0.5)
N_CRT, N_BOOT, SEED = 500, 400, 20261222
ALL, HI = tuple(range(20)), tuple(range(10, 20))
ACQ_TEXT = ("acquisition change per pair: cart_id differs; bandwidth or filtering differs "
            "(machine_measurements.csv, joined on study_id; '<not specified>', '<missing>', '<absent>' own values)")


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- data

def frozen():
    return json.loads(FROZEN.read_text())


def code_lists():
    fz = frozen()
    c1 = list(fz["validation_c1"])
    rot = [(g, c) for g, cs in fz["rotation_groups"].items() for c in cs]
    tested = list(dict.fromkeys(POSITIVE + AMBIGUOUS + c1 + LIT_ONLY))
    order = list(dict.fromkeys(tested + [c for _, c in rot]))
    tiers = {"positive": POSITIVE, "literature": LIT, "ambiguous": AMBIGUOUS, "C1": c1}
    return c1, rot, tested, order, tiers


def transitions(data, codes):
    cols, names = [], []
    for c in codes:
        at, at1 = gain.presence(data, c)
        cols += [at1 & ~at, at & ~at1]
        names += [f"{c}_onset", f"{c}_resolution"]
    return np.stack(cols, 1).astype(np.uint8), names


def load_all(with_rot=True):
    gain.LABEL_SETS_PATH = str(FROZEN)
    sets = gain.label_sets()                                     # SHA check of the frozen file
    data = G.build_data()
    if with_rot:
        for g in frozen()["rotation_groups"]:
            data["label_trans"][f"rot{g}"] = transitions(data, sorted(sets[f"rot{g}"]))
    pr = np.load(G.GATE / "proj_raw64.npz")
    rows, fm = pr["rows"], pr["fm"]
    sha = hashlib.sha256(fm.tobytes()).hexdigest()
    assert sha == json.loads((G.GATE / "raw64" / "projection.json").read_text())["fm_sha256"], "raw64 projection changed"
    lk = pd.Series(np.arange(len(rows)), index=rows)
    data["h"], data["h_lookup"] = fm, lk
    return data, rows, fm, lk, sha


def deltas(arr, lk, P):
    return arr[lk.loc[P["idx_t1"].values].values].astype(np.float64) - arr[lk.loc[P["idx_t"].values].values]


# ---------------------------------------------------------------- maps

def ridge_fit(X, Y, lam):
    xm, ym = X.mean(0), Y.mean(0)
    Xc = X - xm
    B = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (Y - ym))
    return B, xm, ym


def fit_map(X, Y, groups):
    mu, sd = X.mean(0), X.std(0)
    ok = sd > 0
    Xs = (X[:, ok] - mu[ok]) / sd[ok]
    cv = []
    for lam in GRID:
        err = 0.0
        for k in range(5):
            tr, te = groups != k, groups == k
            B, xm, ym = ridge_fit(Xs[tr], Y[tr], lam)
            err += float((((Xs[te] - xm) @ B + ym - Y[te]) ** 2).sum())
        cv.append(err)
    cv = np.array(cv)
    best = int(np.flatnonzero(cv == cv.min()).max())             # ties go to the larger λ
    lam = float(GRID[best])
    B, xm, ym = ridge_fit(Xs, Y, lam)
    Braw = np.zeros((X.shape[1], Y.shape[1]))
    Braw[ok] = B / sd[ok][:, None]
    sst = float(((Y - Y.mean(0)) ** 2).sum())
    r2_in = 1 - float((((Xs - xm) @ B + ym - Y) ** 2).sum()) / sst
    sst_cv = sum(float(((Y[groups == k] - Y[groups != k].mean(0)) ** 2).sum()) for k in range(5))
    return Braw, {"lambda": lam, "lambda_index": best, "at_grid_edge": best in (0, len(GRID) - 1),
                  "cv_sse": cv.tolist(), "grid": GRID.tolist(), "r2_in_sample": r2_in,
                  "r2_heldout": 1 - float(cv[best]) / sst_cv, "dims_in": int(X.shape[1]),
                  "dims_constant": int((~ok).sum())}


def maps(data, fm, lk):
    P = G.stable_pairs(data, range(10))
    Dfm = deltas(fm, lk, P)
    Db, Dm = deltas(data["b"], data["b_lookup"], P), deltas(data["m"], data["m_lookup"], P)
    groups = P["fold"].values // 2
    out, info = {}, {"n_pairs": int(len(P)), "n_patients": int(P["subject_id"].nunique())}
    for name, X in (("b", Db), ("m", Dm), ("bm", np.hstack([Db, Dm]))):
        out[name], info[name] = fit_map(X, Dfm, groups)
        log(f"map {name}: λ = {info[name]['lambda']:g}{' (grid edge)' if info[name]['at_grid_edge'] else ''}, "
            f"R² in-sample {info[name]['r2_in_sample']:.4f}, held-out {info[name]['r2_heldout']:.4f}")
    return out, info


# ---------------------------------------------------------------- runs

def gain_args():
    saved = sys.argv
    sys.argv = ["gain.py", "--state", "bhm", "--subset", "clean", "--save-residuals", "--label-sets", str(FROZEN),
                "--h-tag", "ecgfm_raw64", "--out-dir", str(GAINDIR)]
    try:
        return gain.parse_args()
    finally:
        sys.argv = saved


_hparams = gain.hparams


def hparams_acq(args, cond):
    hp = _hparams(args, cond)
    if "diag" in gain.parse_cond(cond)[1]:
        hp["diag"] = ACQ_TEXT
    return hp


gain.hparams = hparams_acq                                         # run_one reads it from gain's globals


def base(target, tag, code):
    if target == "h" and tag == "z+A" and code in POSITIVE:
        return G.GATE / "raw64" / f"clean_bhm_h_z+A_{code}"       # the gate's runs, read only
    if target == "b3":
        return (B3D / f"clean_bm_b_z+A_{code}") if tag == "z+A" else (B3E / f"clean_bm_b_{tag}_{code}")
    return GAINDIR / f"clean_bhm_{target}_{tag}_{code}"


def files(target, tag, code):
    b = str(base(target, tag, code))
    return Path(b + ".json"), Path(b + ".resid.npz"), Path(b + ".pairs.npz")


def complete(target, tag, code):
    """A finished run: run_one writes the residuals, then the pairs, then the JSON."""
    return all(f.exists() for f in files(target, tag, code))


def done(target, tag, code, args):
    fj, fr, _ = files(target, tag, code)
    cond = "z+A+diag" if tag == "z+A+acq" else tag
    return fj.exists() and fr.exists() and json.loads(fj.read_text())["hparams"] == gain.hparams(args, cond)


def run(data, target, tag, code, args, failures):
    import torch
    if done(target, tag, code, args):
        return
    cond = "z+A+diag" if tag == "z+A+acq" else tag
    fj, _, _ = files(target, tag, code)
    t0 = time.time()
    log(f"run Δ{target} Z={tag} {code}")
    try:
        gain.run_one(data, code, target, cond, fj, args)
    except Exception as e:                                       # logged and dropped, as 0.5c's --keep-going
        failures.append({"target": target, "tag": tag, "code": code, "error": f"{type(e).__name__}: {e}"})
        log(f"  FAILED {code} Δ{target} Z={tag}: {type(e).__name__}: {e}")
    torch.cuda.empty_cache()
    log(f"  {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- acquisition fields

def acquisition(data, rows):
    ez = np.load(FM_OUT / "ecgfm_emb.npz")
    assert np.array_equal(ez["rows"], rows)
    sid = pd.Series(ez["study_id"], index=ez["rows"])
    mm = pd.read_csv(MM, usecols=["study_id", "cart_id", "bandwidth", "filtering"], dtype=str)
    mm["study_id"] = mm["study_id"].astype(np.int64)
    dup = int(mm["study_id"].duplicated().sum())
    mm = mm.drop_duplicates("study_id").set_index("study_id")
    fields = {}
    present = sid.isin(mm.index)
    for col in ("cart_id", "bandwidth", "filtering"):
        v = mm[col].reindex(sid.values).fillna("<missing>").values.astype(object)
        v[~present.values] = "<absent>"
        fields[col] = pd.Series(v, index=sid.index)
    pairs = data["pairs"]
    use = data["usable"]
    it, it1 = pairs["idx_t"].values[use], pairs["idx_t1"].values[use]
    cart = np.zeros(len(pairs), np.uint8)
    filt = np.zeros(len(pairs), np.uint8)
    cart[use] = fields["cart_id"].loc[it].values != fields["cart_id"].loc[it1].values
    filt[use] = (fields["bandwidth"].loc[it].values != fields["bandwidth"].loc[it1].values) \
        | (fields["filtering"].loc[it].values != fields["filtering"].loc[it1].values)
    info = {"ecgs": int(len(sid)), "ecgs_absent": int((~present).sum()), "duplicate_study_ids_in_file": dup,
            **{f"{c}_missing": int((fields[c].values == "<missing>").sum()) for c in fields},
            **{f"{c}_values": int(pd.Series(fields[c].values).nunique()) for c in fields},
            "usable_pairs": int(use.sum()), "cart_changed_share": float(cart[use].mean()),
            "filter_changed_share": float(filt[use].mean())}
    return np.stack([cart, filt], 1), ["cart_changed", "filter_changed"], info


def mantel_haenszel(x, a, strata):
    """OR of x (changed) between onset (a = 1) and no onset, stratified; Robins-Breslow-Greenland 95% CI."""
    R = S = PR = PSQR = QS = 0.0
    for s in np.unique(strata):
        k = strata == s
        n = k.sum()
        if n < 2:
            continue
        A_ = float((a[k] & x[k]).sum()); B_ = float((a[k] & ~x[k]).sum())
        C_ = float((~a[k] & x[k]).sum()); D_ = float((~a[k] & ~x[k]).sum())
        r, s_, p, q = A_ * D_ / n, B_ * C_ / n, (A_ + D_) / n, (B_ + C_) / n
        R += r; S += s_; PR += p * r; PSQR += p * s_ + q * r; QS += q * s_
    out = {"p_changed_onset": float(x[a].mean()), "p_changed_no_onset": float(x[~a].mean()),
           "n_onset": int(a.sum()), "n_no_onset": int((~a).sum())}
    if R > 0 and S > 0:
        orr = R / S
        se = np.sqrt(PR / (2 * R ** 2) + PSQR / (2 * R * S) + QS / (2 * S ** 2))
        out.update({"or_mh": orr, "ci95": [float(np.exp(np.log(orr) - 1.96 * se)), float(np.exp(np.log(orr) + 1.96 * se))]})
    else:
        out.update({"or_mh": None, "ci95": None})
    return out


# ---------------------------------------------------------------- inference

def floor(data, arr, lk, folds):
    P = G.stable_pairs(data, folds)
    M, diag = metrics(deltas(arr, lk, P))
    return M["lw"], {"stable_pairs": int(len(P)), **diag}


def infer_one(target, tag, code, M, split, seed, cache, mtag):
    fj, fr, fp = files(target, tag, code)
    if not complete(target, tag, code):
        return None
    key = f"{fr}|{mtag}|{split[0][0]}-{split[1][-1]}|{seed}|{fr.stat().st_mtime_ns}"
    if key in cache:
        return cache[key]
    if cache.get("_file") and len(cache) % 25 == 0:            # a cut job keeps what it finished
        Path(cache["_file"]).write_text(json.dumps(cache))
    r, z, pp = json.loads(fj.read_text()), np.load(fr), np.load(fp)
    ra, ry, folds, subj, sd = (z["ra"].astype(np.float64), z["ry"].astype(np.float64), z["folds"].astype(int),
                               z["subj"], z["sd"].astype(np.float64))
    a = pp["a"].astype(bool)
    n_on = int(r["n_onsets"])
    on = [int((a & np.isin(folds, list(s))).sum()) for s in split]
    rec = {"n_pairs": int(len(ra)), "n_onsets": n_on, "onsets_split": on, "dims": int(ry.shape[1]), "seed": seed,
           "rows_sha256": hashlib.sha256(pp["rows"].astype(np.int64).tobytes()).hexdigest()}
    if min(on) == 0:
        rec.update({"T": float("nan"), "var": float("nan"), "lo": float("nan"), "hi": float("nan"),
                    "note": "no onset in a half"})
        cache[key] = rec
        return rec
    check = {"onsets_json": n_on, "onsets_pairs": int(a.sum()), "onsets_from_ra": int((ra > 0).sum())}
    pi = (ra > 0).astype(np.float64) - ra
    if not (check["onsets_from_ra"] == n_on == check["onsets_pairs"] and np.array_equal(ra > 0, a)
            and (pi > 0).all() and (pi < 1).all()):
        raise SystemExit(f"STOP: pi cannot be recovered for {target} {tag} {code} ({check}); the declared refit is needed")
    _, inv = np.unique(subj, return_inverse=True)
    n = len(ra)
    semisynth.S.update(inv=inv, d={"fold": folds}, M=M,
                       Smat=sp.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(inv.max() + 1, n)))
    res = semisynth.infer(ra, [ry * sd[None]], {"main": (1.0,)}, np.random.default_rng(seed), pi=pi, n_crt=N_CRT,
                          n_boot=N_BOOT, split=split)["main"]
    pc = psi2_code(fr, list(split[0]), list(split[1]), {"lw": M})     # 0.5c's statistic, alongside
    assert abs(pc["lw"]["psi2"] - res["T"]) <= 1e-6 * max(1.0, abs(res["T"])), (code, pc["lw"]["psi2"], res["T"])
    rec.update({**res, "pi_check": check, "n_patients": int(inv.max() + 1),
                "var_05c": pc["lw"]["var"], "ci95_05c": pc["lw"]["ci95"]})
    cache[key] = rec
    return rec


def theta_halves(target, tag, code, split):
    _, fr, _ = files(target, tag, code)
    p = patient_sums(fr, {"A": list(split[0]), "B": list(split[1])})
    return theta(p, p["member"]["A"]), theta(p, p["member"]["B"])


def margin(recs, var_key, drop=()):
    keep = {c: x for c, x in recs.items() if c not in drop and x is not None and np.isfinite(x.get("T", np.nan))
            and np.isfinite(x.get(var_key, np.nan)) and x.get(var_key, 0) > 0}
    y = np.array([x["T"] for x in keep.values()])
    v = np.array([x[var_key] for x in keep.values()])
    out = dersimonian_laird(y, v)
    out["dropped"] = sorted(set(recs) - set(keep) - set(drop))
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--runs-only", action="store_true")
    ap.add_argument("--shard", default="0/1", help="k/n: this worker runs jobs k, k + n, ... of the declared list")
    opt = ap.parse_args()
    shard_k, shard_n = (int(x) for x in opt.shard.split("/"))
    t0 = time.time()
    EX.mkdir(parents=True, exist_ok=True)
    GAINDIR.mkdir(parents=True, exist_ok=True)
    c1, rot, tested, order, tiers = code_lists()
    seed = {c: SEED + 100 * i for i, c in enumerate(order)}
    assert all(seed[c] == SEED + 100 * G.CODES.index(c) for c in POSITIVE), "positive-control seeds differ from the gate"
    data, rows, fm, lk, fm_sha = load_all()
    log(f"usable pairs {data['usable'].sum():,}; {len(tested)} tested codes; {len(rot)} rotation codes")

    # ---- maps and ρ (fitted once; later processes load them, hash-checked)
    mfile = GAINDIR / "r_target.json"
    if (EX / "maps.npz").exists() and mfile.exists():
        mz, meta = np.load(EX / "maps.npz"), json.loads(mfile.read_text())
        Bmap = {"b": mz["B_b"], "m": mz["B_m"], "bm": mz["B_bm"]}
        rho = mz["rho"]
        assert np.array_equal(mz["rows"], rows) and meta["fm_sha256"] == fm_sha
        assert hashlib.sha256(rho.tobytes()).hexdigest() == meta["rho_sha256"], "maps.npz does not match r_target.json"
        assert hashlib.sha256(Bmap["b"].tobytes()).hexdigest() == meta["B_sha256"]
        map_info = json.loads((EX / "maps.json").read_text())["maps"]
        log("maps and ρ loaded from maps.npz (hash-checked)")
    else:
        Bmap, map_info = maps(data, fm, lk)
        b_rows = data["b"][data["b_lookup"].loc[rows].values].astype(np.float64)
        rho = (fm.astype(np.float64) - b_rows @ Bmap["b"]).astype(np.float32)
        assert np.isfinite(rho).all()
        meta = {"fm_sha256": fm_sha, "B_sha256": hashlib.sha256(Bmap["b"].tobytes()).hexdigest(),
                "rho_sha256": hashlib.sha256(rho.tobytes()).hexdigest()}
        if mfile.exists():
            sys.exit(f"STOP: {GAINDIR} holds r runs of another map or projection ({mfile})")
        mfile.write_text(json.dumps(meta, indent=1))
        np.savez(EX / "maps.npz", B_b=Bmap["b"], B_m=Bmap["m"], B_bm=Bmap["bm"], rho=rho, rows=rows)
        (EX / "maps.json").write_text(json.dumps({"maps": map_info, **meta, "b_names": list(data["b_names"]),
                                                  "m_names": list(data["m_names"])}, indent=1))
    data["r"], data["r_lookup"] = rho, lk
    if not opt.runs_only:
        acq, acq_names, acq_info = acquisition(data, rows)
        data["label_trans"]["diag"] = (acq, acq_names)

    args = gain_args()
    failures = []
    if not opt.report_only:
        jobs = [("r", "z+A", c) for c in tested]
        jobs += [("r", f"z+rot{g}", c) for g, c in rot]
        jobs += [("h", "z+A", c) for c in tested if c not in POSITIVE]
        jobs += [(t, "z+A", c) for t in ("b", "m") for c in tested]
        jobs += [("h", f"z+rot{g}", c) for g, c in rot]
        mine = jobs[shard_k::shard_n]
        todo = [j for j in mine if not done(*j, args)]
        log(f"{len(jobs)} runs declared; shard {shard_k}/{shard_n}: {len(mine)}, {len(todo)} to do")
        for i, (t, tag, c) in enumerate(todo):
            log(f"[{i + 1}/{len(todo)}] {time.time() - t0:.0f} s")
            run(data, t, tag, c, args, failures)
        if failures:
            (EX / f"failures_shard{shard_k}of{shard_n}.json").write_text(json.dumps(failures, indent=1))
    if opt.runs_only:
        log(f"runs done in {time.time() - t0:.0f} s")
        return

    # ---- inference
    cache_f = EX / "infer_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    cache["_file"] = str(cache_f)
    arrs = {"r": (rho, lk), "h": (fm, lk), "b3": (data["b"], data["b_lookup"])}
    Ms, floors = {}, {}
    for t, (arr, l) in arrs.items():
        for name, folds in (("all", ALL), ("hi", HI)):
            Ms[t, name], floors[f"{t}_{name}"] = floor(data, arr, l, folds)
    split_of = lambda c: (semisynth.QUARTERS, "hi") if c in POSITIVE else (semisynth.HALVES, "all")
    R = {}

    def inf(t, tag, c):
        sp_, mt = split_of(c) if tag.startswith("z+A") else (semisynth.HALVES, "all")
        x = infer_one(t, tag, c, Ms[t, mt], sp_, seed[c], cache, f"{t}_{mt}")
        R[f"{t}|{tag}|{c}"] = x
        return x

    for t in ("r", "h", "b3"):
        for c in tested:
            if t == "b3" and c not in POSITIVE + c1:
                continue
            inf(t, "z+A", c)
        for g, c in rot:
            inf(t, f"z+rot{g}", c)
    cache_f.write_text(json.dumps(cache))
    for c in tested:                                             # same analysis pairs across targets
        shas = {t: R[f"{t}|z+A|{c}"]["rows_sha256"] for t in ("r", "h") if R.get(f"{t}|z+A|{c}")}
        for t in ("b", "m"):
            fp = files(t, "z+A", c)[2]
            if fp.exists():
                shas[t] = hashlib.sha256(np.load(fp)["rows"].astype(np.int64).tobytes()).hexdigest()
        if R.get(f"b3|z+A|{c}"):
            shas["b3"] = R[f"b3|z+A|{c}"]["rows_sha256"]
        assert len(set(shas.values())) <= 1, (c, shas)
    for g, c in rot:
        shas = {t: R[f"{t}|z+rot{g}|{c}"]["rows_sha256"] for t in ("r", "h") if R.get(f"{t}|z+rot{g}|{c}")}
        assert len(set(shas.values())) <= 1, (c, shas)

    # ---- margins
    rotrec = {t: {c: R.get(f"{t}|z+rot{g}|{c}") for g, c in rot} for t in ("r", "h", "b3")}
    margins = {t: {sel: {vk: margin(rotrec[t], vk, FLAGGED if sel == "without_flagged" else ())
                         for vk in ("var", "var_05c")} for sel in ("all", "without_flagged")}
               for t in ("r", "h", "b3")}
    Gr = margins["r"]["all"]["var"]["Gamma2"]
    Gh = margins["h"]["all"]["var"]["Gamma2"]
    log(f"Γ̂_r² {Gr:.4f}; Γ̂² on Δfm64 {Gh:.4f}; b (corrected) {margins['b3']['all']['var']['Gamma2']:.4f}")
    flagged = {t: {c: {"T": rotrec[t][c]["T"], "lo": rotrec[t][c]["lo"], "hi": rotrec[t][c]["hi"],
                       "p_crt": rotrec[t][c].get("p_crt"),
                       "lo_gt_margin_without_flagged": bool(rotrec[t][c]["lo"]
                                                            > margins[t]["without_flagged"]["var"]["Gamma2"])}
                   for c in FLAGGED if rotrec[t].get(c) and np.isfinite(rotrec[t][c]["T"])} for t in ("r", "h")}

    # ---- tiers, BH, hits
    def bh_tiers(t, override=None):
        q = {}
        for tier, codes in tiers.items():
            cs = [c for c in codes if R.get(f"{t}|z+A|{c}") and "p_crt" in R[f"{t}|z+A|{c}"]]
            ps = [(override or {}).get(c, R[f"{t}|z+A|{c}"]["p_crt"]) for c in cs]
            for c, qq in zip(cs, gain.bh(ps) if ps else []):
                q.setdefault(c, {})[tier] = float(qq)
        return q

    q_r, q_h = bh_tiers("r"), bh_tiers("h")
    hit = {c: bool(R.get(f"r|z+A|{c}") and R[f"r|z+A|{c}"]["lo"] > Gr and c in q_r
                   and all(v < 0.05 for v in q_r[c].values())) for c in tested}

    # ---- projections (every tested code)
    proj = {}
    for c in tested:
        sp_, mt = split_of(c)
        if not all(complete(t, "z+A", c) for t in ("h", "b", "m")):
            proj[c] = None
            continue
        Mf = Ms["h", mt]
        th = {t: theta_halves(t, "z+A", c, sp_) for t in ("h", "b", "m")}
        Tf = float(th["h"][0] @ Mf @ th["h"][1])
        rec = {"T_fm": Tf}
        for x, ths in (("b", [th["b"]]), ("m", [th["m"]]), ("bm", [th["b"], th["m"]])):
            res = [th["h"][k] - np.concatenate([tt[k] for tt in ths]) @ Bmap[x] for k in (0, 1)]
            Tres = float(res[0] @ Mf @ res[1])
            rec[f"T_resid_{x}"] = Tres
            rec[f"share_{x}"] = (1 - Tres / Tf) if Tf > 0 else None
        proj[c] = rec

    # ---- artefact check (every hit)
    art = {}
    for c in [c for c in tested if hit[c]]:
        pp = np.load(files("r", "z+A", c)[2])
        rws, a = pp["rows"].astype(int), pp["a"].astype(bool)
        strata = data["z"]["setting_t1"].values[rws]
        rec = {"cart_changed": mantel_haenszel(acq[rws, 0].astype(bool), a, strata),
               "filter_changed": mantel_haenszel(acq[rws, 1].astype(bool), a, strata)}
        if not opt.report_only:
            for t in ("r", "h"):
                run(data, t, "z+A+acq", c, args, failures)
        for t in ("r", "h"):
            x = inf(t, "z+A+acq", c)
            rec[f"{t}_acq"] = x and {k: x[k] for k in ("T", "lo", "hi", "p_crt", "var")}
        if rec["r_acq"]:
            q2 = bh_tiers("r", {c: rec["r_acq"]["p_crt"]})[c]
            rec["q_acq"] = q2
            rec["leaves_hit"] = bool(rec["r_acq"]["lo"] > Gr and all(v < 0.05 for v in q2.values()))
        else:
            rec["leaves_hit"] = None
        art[c] = rec
    cache_f.write_text(json.dumps(cache))

    def klass(c):
        if not hit[c]:
            return "—"
        pr_ = proj.get(c)
        if pr_ is None or pr_["share_bm"] is None:
            return "unclassified"
        if pr_["share_bm"] >= 0.5:
            return "classical measurement missing from b"
        if art.get(c, {}).get("leaves_hit") is None:
            return "pending (artefact rerun missing)"
        return "candidate sub-threshold signature" if art[c]["leaves_hit"] else "acquisition-confounded (not a candidate)"

    lo_gt = lambda t, c, Gm: bool(R.get(f"{t}|z+A|{c}") and R[f"{t}|z+A|{c}"]["lo"] > Gm)
    n_lit, n_c1 = sum(lo_gt("r", c, Gr) for c in LIT), sum(lo_gt("r", c, Gr) for c in c1)
    tab = [[n_lit, len(LIT) - n_lit], [n_c1, len(c1) - n_c1]]
    fisher = {"table": tab, "p_one_sided_greater": float(fisher_exact(tab, alternative="greater")[1]),
              "p_two_sided": float(fisher_exact(tab)[1]), "share_literature": n_lit / len(LIT),
              "share_C1": n_c1 / len(c1)}

    declared = ([("r", "z+A", c) for c in tested] + [("r", f"z+rot{g}", c) for g, c in rot]
                + [(t, "z+A", c) for t in ("h", "b", "m") for c in tested] + [("h", f"z+rot{g}", c) for g, c in rot])
    missing = [f"{t}|{tag}|{c}" for t, tag, c in declared if not complete(t, tag, c)]
    out = {"complete": not missing, "missing_runs": missing, "settings": {"state": "[b, fm64, m]", "subset": "clean", "n_crt": N_CRT, "n_boot": N_BOOT, "seed": SEED,
                        "frozen_sha256": gain.FROZEN_SHA, "fm_sha256": fm_sha, "maps": map_info, **meta},
           "acquisition": acq_info, "noise_floors": floors, "margins": margins, "flagged": flagged,
           "results": R, "q_r": q_r, "q_h": q_h, "hits": hit, "projections": proj, "artefact": art,
           "classes": {c: klass(c) for c in tested}, "fisher": fisher, "failures": failures,
           "time_s": round(time.time() - t0, 1)}
    (EX / "excess.json").write_text(json.dumps(out, indent=1, default=float))
    report(out, tested, tiers, c1, rot)
    log(f"done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- report

def f3(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def report(o, tested, tiers, c1, rot):
    R, M_ = o["results"], o["margins"]
    Gr, Gh = M_["r"]["all"]["var"]["Gamma2"], M_["h"]["all"]["var"]["Gamma2"]
    L = ["# (d) Excess of ECG-FM over b (secondary analysis, plan revision 20)", ""]
    if not o["complete"]:
        L += [f"**PARTIAL: {len(o['missing_runs'])} declared runs missing; margins, BH and hits below are not the "
              f"result.**", ""]
    L += [
         "State [b, fm64, m], clean subset. ψ̂² = T = θ̂_A′Mθ̂_B; interval T ± 1.96 √Var(T) (bias-corrected); CRT p "
         "(500 draws). Positive controls: folds 10–14 vs 15–19; other codes: 0–9 vs 10–19. r = Δfm64 − ÂΔb.", "",
         "## Maps (ridge, stable usable pairs of folds 0–9)", "",
         "| Map | λ | Grid edge | R² in-sample | R² held-out |", "|---|---|---|---|---|"]
    for k, v in o["settings"]["maps"].items():
        if isinstance(v, dict):
            L.append(f"| Â_{k} | {v['lambda']:g} | {'yes' if v['at_grid_edge'] else 'no'} | {v['r2_in_sample']:.4f} | "
                     f"{v['r2_heldout']:.4f} |")
    L += ["", "## Margins (DerSimonian–Laird over the rotation codes)", "",
          "| Target | Codes | Variance | N | μ̂ [SE] | τ̂ | Γ̂² | Rule | Dropped |", "|---|---|---|---|---|---|---|---|---|"]
    for t, name in (("r", "r (Γ̂_r²)"), ("h", "Δfm64 (FM's own Γ̂²)"), ("b3", "Δb (comparator)")):
        for sel in ("all", "without_flagged"):
            for vk, vn in (("var", "bias-corrected"), ("var_05c", "0.5c bootstrap")):
                m = M_[t][sel][vk]
                L.append(f"| {name} | {'182' if sel == 'all' else 'without the 7 flagged'} | {vn} | {m['N']} | "
                         f"{m['mu']:.4f} [{m['se_mu']:.4f}] | {m['tau']:.4f} | {m['Gamma2']:.4f} | {m['Gamma2_rule']} | "
                         f"{len(m['dropped'])} |")
    L += ["", f"b's 0.5c margin (percentile bootstrap, pre-specified): 0.0135.", ""]

    def row(c, tier):
        x = R.get(f"r|z+A|{c}")
        if not x:
            return f"| {c} | missing |" + " |" * 10
        q = o["q_r"].get(c, {}).get(tier)
        pr = o["projections"].get(c) or {}
        sh = lambda k: "undef." if pr and pr.get(k) is None else (f"{pr[k]:.0%}" if pr else "—")
        a = o["artefact"].get(c)
        orf = lambda d: "—" if d.get("or_mh") is None else f"{d['or_mh']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"
        if a:
            ra = a.get("r_acq") or {}
            lh = {True: "still a hit", False: "not a hit", None: "rerun missing"}[a["leaves_hit"]]
            acs = (f"MH OR cart {orf(a['cart_changed'])}, filter {orf(a['filter_changed'])}; "
                   f"z+A+acq: {f3(ra.get('T'))} [{f3(ra.get('lo'))}, {f3(ra.get('hi'))}]; {lh}")
        else:
            acs = "—"
        star = "**" if x["lo"] > Gr else ""
        p_ = x.get("p_crt")
        return (f"| {c} | {x['onsets_split'][0]} / {x['onsets_split'][1]} | {star}{f3(x['T'])} [{f3(x['lo'])}, "
                f"{f3(x['hi'])}]{star} | {'—' if p_ is None else f'{p_:.3f}'} | {'—' if q is None else f'{q:.3f}'} | "
                f"{sh('share_b')} | {sh('share_m')} | {sh('share_bm')} | {'yes' if o['hits'][c] else 'no'} | {acs} | "
                f"{o['classes'][c]} |")

    for tier, codes in tiers.items():
        L += [f"## Tier: {tier} (ψ̂² on r; bold: lower bound > Γ̂_r² = {Gr:.4f})", "",
              "| Code | Onsets A / B | ψ̂² on r [interval] | CRT p | BH q | Share Δb | Share Δm | Share [Δb, Δm] | Hit | "
              "Artefact check | Class |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [row(c, tier) for c in codes] + [""]
    f = o["fisher"]
    L += [f"Pre-declared prediction: lower bound on r > Γ̂_r² for {f['table'][0][0]} of 4 literature-tier codes against "
          f"{f['table'][1][0]} of {len(c1)} C1 controls; Fisher exact p one-sided {f['p_one_sided_greater']:.3f}, "
          f"two-sided {f['p_two_sided']:.3f}.", ""]
    Gb = M_["b3"]["all"]["var"]["Gamma2"]
    Gh5, Gb5 = M_["h"]["all"]["var_05c"]["Gamma2"], M_["b3"]["all"]["var_05c"]["Gamma2"]
    L += [f"## Positive and C1 controls on Δfm64 against the FM's own Γ̂² ({Gh:.4f} corrected; {Gh5:.4f} 0.5c bootstrap) "
          f"and on r; b comparator against b's corrected Γ̂² ({Gb:.4f})", "",
          "| Code | Role | Δfm64 ψ̂² [interval], CRT p | > Γ̂² (corrected) | 0.5c percentile lower bound > Γ̂² (0.5c) | "
          "r ψ̂² [interval], CRT p | > Γ̂_r² | b ψ̂² [interval] (corrected) | > Γ̂²_b |", "|---|---|---|---|---|---|---|---|---|"]
    for c in POSITIVE + c1:
        h, r, b = R.get(f"h|z+A|{c}"), R.get(f"r|z+A|{c}"), R.get(f"b3|z+A|{c}")
        cell = lambda x: f"{f3(x['T'])} [{f3(x['lo'])}, {f3(x['hi'])}], {x['p_crt']:.3f}" if x else "missing"
        L.append(f"| {c} | {'positive' if c in POSITIVE else 'C1'} | {cell(h)} | {'yes' if h and h['lo'] > Gh else 'no'} | "
                 f"{'yes' if h and h['ci95_05c'][0] > Gh5 else 'no'} | {cell(r)} | {'yes' if r and r['lo'] > Gr else 'no'} | "
                 f"{f3(b['T']) + ' [' + f3(b['lo']) + ', ' + f3(b['hi']) + ']' if b else 'missing'} | "
                 f"{'yes' if b and b['lo'] > Gb else 'no'} |")
    L += ["", "## I44 and I45: the PR interval is in m, not in b", ""]
    for c in ("I44", "I45"):
        pr, x = o["projections"].get(c) or {}, R.get(f"r|z+A|{c}") or {}
        sh = lambda k: "—" if not pr else ("undef." if pr.get(k) is None else f"{pr[k]:.0%}")
        L.append(f"- {c}: ψ̂² on r {f3(x.get('T'))} [{f3(x.get('lo'))}, {f3(x.get('hi'))}]; hit: "
                 f"{'yes' if o['hits'][c] else 'no'}; share of its Δfm64 ψ² explained by Δb {sh('share_b')}, by Δm "
                 f"{sh('share_m')}, by [Δb, Δm] {sh('share_bm')} (T(θ_fm) = {f3(pr.get('T_fm'))}).")
    gj = json.loads((G.GATE / "gate.json").read_text())["results"]
    g = lambda rep: gj[rep]["I49"]
    L += ["", "## I49 contrast (gate numbers; nothing new run)", "",
          f"b {f3(g('b')['T'])} [{f3(g('b')['lo'])}, {f3(g('b')['hi'])}], CRT p {g('b')['p_crt']:.3f}; raw64 "
          f"{f3(g('raw64')['T'])} [{f3(g('raw64')['lo'])}, {f3(g('raw64')['hi'])}], CRT p {g('raw64')['p_crt']:.3f}; "
          f"raw128 {f3(g('raw128')['T'])}; std64 {f3(g('std64')['T'])}."]
    L += ["", "## The seven flagged C0 codes (rotation codes), against the margin without them", "",
          "| Code | r: ψ̂² [interval] | lower bound > Γ̂_r² (175) | Δfm64: ψ̂² [interval] | lower bound > Γ̂² (175) |",
          "|---|---|---|---|---|"]
    for c in FLAGGED:
        a, b = o["flagged"]["r"].get(c), o["flagged"]["h"].get(c)
        cell = lambda x: f"{f3(x['T'])} [{f3(x['lo'])}, {f3(x['hi'])}]" if x else "—"
        L.append(f"| {c} | {cell(a)} | {'yes' if a and a['lo_gt_margin_without_flagged'] else 'no'} | {cell(b)} | "
                 f"{'yes' if b and b['lo_gt_margin_without_flagged'] else 'no'} |")
    L += ["", f"Acquisition fields: {json.dumps(o['acquisition'])}", f"Failures: {o['failures']}",
          f"Noise floors: " + "; ".join(f"{k} {v['stable_pairs']:,} pairs, LW shrinkage {v['lw_shrinkage']}"
                                        for k, v in o["noise_floors"].items())]
    (EX / "excess.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
