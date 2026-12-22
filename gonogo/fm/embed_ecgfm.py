#!/usr/bin/env python3
"""
Secondary analysis, plan revision 20: ECG-FM embeddings of the ECGs of the usable cross-stay pairs.

Model: ECG-FM pretrained only (wav2vec 2.0 + CMSC + random lead masking), checkpoint
mimic_iv_ecg_physionet_pretrained.pt (HF wanglab/ecg-fm, SHA-256 checked before use), fairseq-signals.
Nothing is fine-tuned; the model runs in eval mode, fp32, without masking.

Per ECG (ECG-FM's own inference recipe, ecg-transform 0.1.3):
  Lance waveform (5000 x 12, 500 Hz, float16; stored per-lead z-scored by the monolith builder)
  -> ReorderLeads to I, II, III, aVR, aVL, aVF, V1-V6 (raise if missing) -> LinearResample(500) (no-op here)
  -> HandleConstantLeads('zero') -> Standardize (per-lead z-score over the full 10 s, eps 1e-8)
  -> SegmentNonoverlapping(2500): two 5 s segments
  -> extract_features(mask=False)["x"] (final transformer output, B x T x D)
  -> per segment: x.sum(1) / (x != 0).sum(1) (ECG-FM's pooling, ecg_transformer_classifier.py:55)
  -> mean of the two segments.

Lead order. The Lance columns are in MIMIC-IV-ECG's WFDB header order, I, II, III, aVR, aVF, aVL, V1-V6:
demo/preprocess_waveforms0.py stores wfdb p_signal without reordering, 3,000/3,000 sampled headers carry
that order, and the limb-lead identities pick it out of all 720 labellings. (The repo-wide LEADS constant,
which puts aVL before aVF, is wrong for this table.) The smoke test re-checks the order with the limb-lead
identities and stops before the model is loaded if the check fails; the full run checks every ECG
(declared order against the aVL/aVF swap) and stops on a chunk that fails.

ECG set: both ECGs of every usable pair, exactly as gonogo/part1/gain.py defines `usable` (has_b, has_m at
both ECGs, not same-episode): 118,670 pairs, 178,611 distinct ECGs. Stable pairs are a subset.

Outputs (never under paper/):
  outputs/fm/ecgfm_emb.npz   rows (Lance row), study_id, emb (n x D float32), limb_rho (n x 2: declared order,
                             aVL/aVF swapped; NaN when a limb lead is flat)
  outputs/fm/ecgfm_emb.json  provenance (checkpoint hash, HF revision, fairseq-signals commit, versions, counts)
  outputs/fm/cache/ecgfm/    resumable chunks
  outputs/fm/smoke/          --smoke outputs and report

Run (PYTHONPATH must hold the fairseq-signals checkout and the folder with ecg_transform):
  python gonogo/fm/embed_ecgfm.py --smoke 1000      # checks, then stop
  python gonogo/fm/embed_ecgfm.py                   # full run, resumable
"""

import argparse
import hashlib
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gonogo" / "part1"))
from linkage import load_z  # noqa: E402
from pairs import OUT as P1_OUT, load as load_pairs  # noqa: E402

FM_OUT = REPO / "outputs" / "fm"
LANCE_DEFAULT = "/scratch/josefernandes/data/mimic_iv_ecg.lance"
CKPT_DEFAULT = "/sonic_home/josefernandes/models/ecg-fm/mimic_iv_ecg_physionet_pretrained.pt"
CKPT_SHA256 = "4d0142bcb485eb9f0c7845e0c19ff3463f6ae9d0e458eab69136efe90ceb9b7e"
HF_REPO, HF_REVISION = "wanglab/ecg-fm", "584219ea492cdeef2e19ffbdf9c6ecc874ba427e"
FAIRSEQ_COMMIT = "6ffdec72fcb3c42b162ccf98e3e0842ab75d9f7b"

PRECORDIAL = ["V1", "V2", "V3", "V4", "V5", "V6"]
LANCE_LEADS = ["I", "II", "III", "aVR", "aVF", "aVL"] + PRECORDIAL   # WFDB header order (see docstring)
REPO_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF"] + PRECORDIAL    # repo-wide assumption, reported only
FM_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF"] + PRECORDIAL      # ECG-FM pretraining order
FS, N_SAMPLES, SEG = 500, 5000, 2500
EXPECTED_PAIRS, EXPECTED_ECGS = 118_670, 178_611                    # plan revision 20

# Limb-lead identities, sum_k c_k * lead_k = 0 on raw (mV) signals.
IDENTITIES = ({"I": 1, "II": -1, "III": 1},           # Einthoven: II = I + III
              {"aVR": 2, "I": 1, "II": 1},            # aVR = -(I + II) / 2
              {"aVL": 2, "I": -1, "III": 1},          # aVL = (I - III) / 2
              {"aVF": 2, "II": -1, "III": -1})        # aVF = (II + III) / 2
LIMB = ["I", "II", "III", "aVR", "aVL", "aVF"]
RHO_MAX, BEST_MIN = 0.05, 0.99                         # declared before the smoke test (plan revision 20)


# ---------------------------------------------------------------- ECG set

def usable_ecgs():
    """(pairs, usable mask, sorted Lance rows of both ECGs of every usable pair), as in gain.py main()."""
    pairs = load_pairs()[0]
    z = load_z()
    mz = np.load(P1_OUT / "m.npz")
    lk = pd.Series(np.arange(len(mz["rows"])), index=mz["rows"])
    has_m = mz["has_m"][lk.loc[pairs["idx_t"].values].values] & mz["has_m"][lk.loc[pairs["idx_t1"].values].values]
    usable = pairs["has_b"].values & has_m & ~z["same_episode"].values
    p = pairs[usable]
    rows = np.unique(np.concatenate([p["idx_t"].values, p["idx_t1"].values])).astype(np.int64)
    if usable.sum() != EXPECTED_PAIRS or len(rows) != EXPECTED_ECGS:
        sys.exit(f"STOP: usable pairs {usable.sum():,} / ECGs {len(rows):,}, plan says "
                 f"{EXPECTED_PAIRS:,} / {EXPECTED_ECGS:,}")
    return pairs, usable, rows


def smoke_rows(pairs, usable, n, seed=20261222):
    """n ECGs drawn from the ECGs of usable pairs in folds 0-9 (fixed seed)."""
    p = pairs[usable & (pairs["fold"].values <= 9)]
    pool = np.unique(np.concatenate([p["idx_t"].values, p["idx_t1"].values]))
    return np.sort(np.random.default_rng(seed).choice(pool, n, replace=False)).astype(np.int64)


# ---------------------------------------------------------------- lead-order check

def _coef(labels):
    """(4, 6) identity coefficients over Lance columns 0-5 labelled `labels`."""
    pos = {lead: j for j, lead in enumerate(labels)}
    c = np.zeros((len(IDENTITIES), 6))
    for i, idn in enumerate(IDENTITIES):
        for lead, v in idn.items():
            c[i, pos[lead]] = v
    return c


def limb_rho(w, labelings):
    """
    Scale-free fit of the limb-lead identities. w: (n, 5000, >=6) per-lead z-scored waveforms; the raw lead k is
    s_k * w_k + mean_k with unknown s_k > 0, so the identities hold iff some positive s makes
    sum_i ||sum_k c_ik s_k w_k||^2 ~ 0. rho = sqrt of the minimum of that energy relative to the energy of its
    terms (generalised eigenproblem on the 6 x 6 Gram matrix). Returns rho (n, L) and positive-scale flag (n, L);
    rho is NaN when a limb lead is flat (degenerate).
    """
    X = np.asarray(w[:, :, :6], np.float64)
    X = X - X.mean(1, keepdims=True)
    G = np.einsum("ntk,ntl->nkl", X, X)                                   # (n, 6, 6)
    deg = (np.diagonal(G, axis1=1, axis2=2) < 1e-6 * X.shape[1]).any(1)
    M = np.stack([(c.T @ c) for c in map(_coef, labelings)])             # (L, 6, 6)
    Q = M[None] * G[:, None]                                              # (n, L, 6, 6)
    d = np.diagonal(M, axis1=1, axis2=2)[None] * np.diagonal(G, axis1=1, axis2=2)[:, None]   # (n, L, 6)
    d = np.where(d > 0, d, 1.0)
    s = 1 / np.sqrt(d)
    lam, V = np.linalg.eigh(Q * s[..., :, None] * s[..., None, :])
    scales = V[..., :, 0] * s
    pos = (scales > 0).all(-1) | (scales < 0).all(-1)
    rho = np.sqrt(np.clip(lam[..., 0], 0, None))
    rho[deg] = np.nan
    return rho, pos


def lead_order_check(w, n_report):
    """Smoke-test hard stop: the declared Lance order must be the best positive-scale labelling of the six limb
    columns among all 720 in >= 99% of non-degenerate ECGs, and its median rho <= 0.05."""
    perms = list(itertools.permutations(LIMB))
    i_decl, i_repo = perms.index(tuple(LANCE_LEADS[:6])), perms.index(tuple(REPO_LEADS[:6]))
    rho, pos = limb_rho(w, perms)
    ok = ~np.isnan(rho[:, 0])
    r = np.where(pos, rho, np.inf)[ok]
    best = r.argmin(1)
    srt = np.sort(r, 1)
    counts = pd.Series([" ".join(perms[b]) for b in best]).value_counts()
    rep = {"n": int(len(w)), "degenerate": int((~ok).sum()),
           "declared_order": " ".join(LANCE_LEADS[:6]),
           "declared_best_frac": float((best == i_decl).mean()),
           "declared_rho_median": float(np.median(rho[ok, i_decl])),
           "declared_rho_p99": float(np.percentile(rho[ok, i_decl], 99)),
           "repo_order": " ".join(REPO_LEADS[:6]),
           "repo_best_frac": float((best == i_repo).mean()),
           "repo_rho_median": float(np.median(rho[ok, i_repo])),
           "best_labelling_counts": {k: int(v) for k, v in counts.head(n_report).items()},
           "second_over_best_median": float(np.median(srt[:, 1] / np.maximum(srt[:, 0], 1e-12))),
           "rule": f"declared best in >= {BEST_MIN:.0%} of non-degenerate ECGs and median rho <= {RHO_MAX}"}
    rep["pass"] = bool(rep["declared_best_frac"] >= BEST_MIN and rep["declared_rho_median"] <= RHO_MAX)
    return rep


# ---------------------------------------------------------------- data

def _transforms():
    from ecg_transform.inp import ECGInputSchema
    from ecg_transform.t.common import HandleConstantLeads, LinearResample, ReorderLeads
    from ecg_transform.t.cut import SegmentNonoverlapping
    from ecg_transform.t.scale import Standardize
    schema = ECGInputSchema(sample_rate=FS, expected_lead_order=FM_LEADS, required_num_samples=SEG)
    chain = [ReorderLeads(expected_order=FM_LEADS, missing_lead_strategy="raise"), LinearResample(desired_sample_rate=FS),
             HandleConstantLeads(strategy="zero"), Standardize(), SegmentNonoverlapping(segment_length=SEG)]
    return schema, chain


def preprocess(x, schema, chain):
    """x: (5000, 12) Lance waveform -> (2, 12, 2500) float32 in ECG-FM lead order."""
    from ecg_transform.inp import ECGInput, ECGMetadata
    from ecg_transform.sample import ECGSample
    meta = ECGMetadata(sample_rate=FS, num_samples=N_SAMPLES, lead_names=list(LANCE_LEADS), unit="standardized",
                       input_start=0, input_end=N_SAMPLES)
    out = ECGSample(ECGInput(np.ascontiguousarray(x.T, dtype=np.float64), meta), schema, chain).out
    assert out.shape == (2, 12, SEG), out.shape
    return out.astype(np.float32)


def read_waveforms(ds, rows):
    t = ds.take([int(r) for r in rows], columns=["study_id", "waveform"])
    w = t.column("waveform").combine_chunks().flatten().to_numpy(zero_copy_only=False)
    return t.column("study_id").to_numpy().astype(np.int64), w.reshape(len(rows), N_SAMPLES, 12).astype(np.float32)


class Items(torch.utils.data.Dataset):
    """One item = one loader batch of ECGs: (item id, rows, study ids, segments (n, 2, 12, 2500), limb rho (n, 2))."""

    def __init__(self, items, lance_path):
        self.items, self.lance_path, self.ds, self.tf = items, lance_path, None, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import lance
        if self.ds is None:
            self.ds, self.tf = lance.dataset(self.lance_path), _transforms()
        rows = self.items[i]
        sid, w = read_waveforms(self.ds, rows)
        segs = np.stack([preprocess(x, *self.tf) for x in w])
        rho, _ = limb_rho(w, [tuple(LANCE_LEADS[:6]), tuple(REPO_LEADS[:6])])
        return i, rows, sid, torch.from_numpy(segs), rho


def _as_is(item):
    return item


def loader(items, lance_path, workers):
    return torch.utils.data.DataLoader(Items(items, lance_path), batch_size=None, shuffle=False, num_workers=workers,
                                       collate_fn=_as_is,
                                       multiprocessing_context="spawn" if workers else None,
                                       persistent_workers=False, prefetch_factor=4 if workers else None)


# ---------------------------------------------------------------- model

def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bufsize):
            h.update(b)
    return h.hexdigest()


def load_model(ckpt, device, check_hash=True):
    """Weights-only unpickling (no code execution), build from the stored model config, strict load."""
    if check_hash:
        got = sha256(ckpt)
        if got != CKPT_SHA256:
            sys.exit(f"STOP: checkpoint SHA-256 {got} != {CKPT_SHA256}")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    from fairseq_signals.models import build_model
    cfg = state["cfg"]["model"]
    # from_checkpoint=True only drops config keys the dataclass lacks; checkpoint_path=None, so nothing is loaded here
    model = build_model(cfg, task=None, from_checkpoint=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval().to(device)
    info = {"model_name": cfg.get("_name"), "encoder_layers": cfg.get("encoder_layers"),
            "encoder_embed_dim": cfg.get("encoder_embed_dim"),
            "encoder_attention_heads": cfg.get("encoder_attention_heads"),
            "conv_feature_layers": cfg.get("conv_feature_layers"), "in_d": cfg.get("in_d"),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "n_state_tensors": len(state["model"]), "checkpoint_keys": sorted(state.keys())}
    del state
    return model, info


@torch.no_grad()
def embed(model, segs, device):
    """segs (n, 2, 12, 2500) -> (n, D) mean over segments of ECG-FM's pooled final transformer output;
    also the per-segment plain mean (pooling check) and the count of exact zeros in the transformer output."""
    n = segs.shape[0]
    x = segs.reshape(n * 2, 12, SEG).to(device, non_blocking=True)
    h = model.extract_features(x, None, mask=False)["x"]                 # (2n, T, D)
    pooled = h.sum(1) / (h != 0).sum(1)
    plain = h.mean(1)
    zeros = int((h == 0).sum())
    d = pooled.shape[-1]
    return pooled.reshape(n, 2, d).mean(1).float().cpu().numpy(), plain.reshape(n, 2, d).mean(1).float().cpu().numpy(), zeros, tuple(h.shape)


# ---------------------------------------------------------------- provenance

def versions():
    import scipy
    v = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "numpy": np.__version__, "scipy": scipy.__version__}
    for mod in ("lance", "omegaconf", "fairseq_signals"):
        try:
            v[mod] = getattr(__import__(mod), "__version__", "?")
        except Exception as e:                                           # noqa: BLE001
            v[mod] = f"import failed: {e!r}"
    try:
        from importlib.metadata import version
        v["ecg_transform"] = version("ecg_transform")
    except Exception:                                                    # noqa: BLE001
        v["ecg_transform"] = "0.1.3 (namespace package, no metadata)"
    for name, path in (("repo_commit", REPO), ("fairseq_signals_commit", None)):
        try:
            if path is None:
                import fairseq_signals
                path = Path(fairseq_signals.__path__[0]).parent
            v[name] = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                                     text=True, check=True).stdout.strip()
        except Exception as e:                                           # noqa: BLE001
            v[name] = f"unknown ({e!r})"
    return v


# ---------------------------------------------------------------- modes

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=CKPT_DEFAULT)
    p.add_argument("--lance", default=LANCE_DEFAULT)
    p.add_argument("--out-dir", default=str(FM_OUT))
    p.add_argument("--smoke", type=int, default=0, help="smoke test on N ECGs from folds 0-9, then stop")
    p.add_argument("--batch", type=int, default=128, help="ECGs per loader item / GPU batch (2 segments each)")
    p.add_argument("--chunk", type=int, default=4096, help="ECGs per cache file")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-hash", action="store_true", help="skip the checkpoint SHA-256 (smoke re-runs only)")
    return p.parse_args()


def smoke(args, pairs, usable, rows_all, device):
    import lance
    out = Path(args.out_dir) / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    rows = smoke_rows(pairs, usable, args.smoke)
    rep = {"n_ecgs": int(len(rows)), "selection": "ECGs of usable pairs in folds 0-9, seed 20261222",
           "usable_pairs": int(usable.sum()), "ecgs_total": int(len(rows_all))}

    # 1. lead order: hard stop before the model is loaded
    ds = lance.dataset(args.lance)
    sid, w = read_waveforms(ds, rows)
    rep["lead_order"] = lead_order_check(w, n_report=5)
    print(json.dumps(rep["lead_order"], indent=1), flush=True)
    if not rep["lead_order"]["pass"]:
        (out / "smoke_report.json").write_text(json.dumps(rep, indent=1))
        sys.exit("STOP (hard): limb-lead identities fail for the declared Lance lead order")
    rep["input"] = {"nonfinite": int((~np.isfinite(w)).sum()),
                    "per_lead_std_median": dict(zip(LANCE_LEADS, np.round(np.median(w.std(1), 0), 4).tolist()))}

    # 2. model: weights-only load, strict
    t0 = time.time()
    model, info = load_model(args.ckpt, device, check_hash=not args.skip_hash)
    rep["model"] = info | {"load_secs": round(time.time() - t0, 1), "strict_load": True,
                           "sha256_checked": not args.skip_hash}
    print(json.dumps(rep["model"], indent=1), flush=True)

    # 3. embed through the production loader, timed (first item excluded as warm-up)
    items = [rows[i:i + args.batch] for i in range(0, len(rows), args.batch)]
    embs, plains, zeros, shapes, times = [], [], 0, set(), []
    t_prev = time.time()
    for k, (i, r, s, segs, rho) in enumerate(loader(items, args.lance, args.workers)):
        if not torch.isfinite(segs).all():
            sys.exit(f"STOP: non-finite model input in item {i}")
        e, pl, zc, shp = embed(model, segs, device)
        torch.cuda.synchronize()
        embs.append(e), plains.append(pl)
        zeros += zc
        shapes.add(shp[1:])
        t_now = time.time()
        if k:
            times.append((len(r), t_now - t_prev))
        t_prev = t_now
    emb, plain = np.concatenate(embs), np.concatenate(plains)

    # determinism: first item again
    _, _, _, segs0, _ = Items(items[:1], args.lance)[0]
    e0 = embed(model, segs0, device)[0]
    n_ecg, secs = sum(t[0] for t in times), sum(t[1] for t in times)
    rate = n_ecg / secs if secs else float("nan")
    rep["output"] = {"shape": list(emb.shape), "transformer_output_shape_per_segment": [list(s) for s in shapes],
                     "nonfinite": int((~np.isfinite(emb)).sum()),
                     "exact_zeros_in_transformer_output": zeros,
                     "pooling": "per segment x.sum(1)/(x != 0).sum(1), then mean of 2 segments",
                     "pooling_vs_plain_mean_max_abs_diff": float(np.abs(emb - plain).max()),
                     "rerun_first_batch_max_abs_diff": float(np.abs(e0 - emb[:len(e0)]).max()),
                     "emb_std_median_over_dims": float(np.median(emb.std(0))),
                     "emb_norm_median": float(np.median(np.linalg.norm(emb, axis=1)))}
    rep["throughput"] = {"ecgs_per_sec": round(rate, 1), "workers": args.workers, "batch": args.batch,
                         "gpu": torch.cuda.get_device_name(device),
                         "estimate_minutes_178611": round(EXPECTED_ECGS / rate / 60, 1) if rate == rate else None}
    rep["versions"] = versions()
    np.savez(out / "ecgfm_smoke.npz", rows=rows, study_id=sid, emb=emb)
    (out / "smoke_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("output", "throughput")}, indent=1), flush=True)
    bad = rep["output"]["nonfinite"] or rep["input"]["nonfinite"] or emb.shape != (len(rows), info["encoder_embed_dim"])
    print("SMOKE " + ("FAILED" if bad else "PASSED") + f" -> {out / 'smoke_report.json'}", flush=True)
    sys.exit(1 if bad else 0)


def full(args, rows, device):
    import lance
    out = Path(args.out_dir)
    cache = out / "cache" / "ecgfm"
    cache.mkdir(parents=True, exist_ok=True)
    cfg = {"ckpt_sha256": CKPT_SHA256, "lance_leads": LANCE_LEADS, "fm_leads": FM_LEADS, "seg": SEG,
           "chunk": args.chunk, "n_rows": int(len(rows)), "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest()}
    meta_p = cache / "meta.json"
    if meta_p.exists() and json.loads(meta_p.read_text()) != cfg:
        sys.exit(f"STOP: {meta_p} was written under another configuration; move the cache away to restart")
    meta_p.write_text(json.dumps(cfg, indent=1))

    chunks = [rows[i:i + args.chunk] for i in range(0, len(rows), args.chunk)]
    todo = [c for c in range(len(chunks)) if not (cache / f"chunk_{c:04d}.npz").exists()]
    print(f"{len(rows):,} ECGs in {len(chunks)} chunks; {len(todo)} to do", flush=True)
    if todo:
        model, info = load_model(args.ckpt, device, check_hash=not args.skip_hash)
        print(json.dumps(info), flush=True)
        items, owner = [], []
        for c in todo:
            for i in range(0, len(chunks[c]), args.batch):
                items.append(chunks[c][i:i + args.batch])
                owner.append(c)
        sid_all = lance.dataset(args.lance).to_table(columns=["study_id"]).column("study_id").to_numpy()
        buf, t0, done = {}, time.time(), 0
        for i, r, s, segs, rho in loader(items, args.lance, args.workers):
            if not np.array_equal(sid_all[r], s):
                sys.exit(f"STOP: study_id mismatch in item {i}")
            if not torch.isfinite(segs).all():
                sys.exit(f"STOP: non-finite model input in item {i}, rows {r[:5]}...")
            e = embed(model, segs, device)[0]
            if not np.isfinite(e).all():
                sys.exit(f"STOP: non-finite embedding in item {i}, rows {r[np.where(~np.isfinite(e).all(1))[0]]}")
            c = owner[i]
            buf.setdefault(c, []).append((r, s, e, rho))
            if sum(len(b[0]) for b in buf[c]) == len(chunks[c]):
                rr, ss, ee, rh = (np.concatenate(x) for x in zip(*buf.pop(c)))
                ok = ~np.isnan(rh[:, 0])
                frac = float((rh[ok, 0] < rh[ok, 1]).mean())
                med = float(np.median(rh[ok, 0]))
                if frac < BEST_MIN or med > RHO_MAX:
                    sys.exit(f"STOP (hard): chunk {c} lead-order check failed (declared better than swap in "
                             f"{frac:.3f}, median rho {med:.3f})")
                np.savez(cache / f"chunk_{c:04d}.npz", rows=rr, study_id=ss, emb=ee, limb_rho=rh)
                done += len(rr)
                el = time.time() - t0
                print(f"chunk {c:04d} ({len(rr)} ECGs, declared<swap {frac:.4f}, median rho {med:.4f}); "
                      f"{done:,} ECGs in {el / 60:.1f} min, {done / el:.0f}/s", flush=True)

    parts = [np.load(cache / f"chunk_{c:04d}.npz") for c in range(len(chunks))]
    res = {k: np.concatenate([p[k] for p in parts]) for k in ("rows", "study_id", "emb", "limb_rho")}
    assert np.array_equal(res["rows"], rows) and len(np.unique(res["study_id"])) == len(rows)
    np.savez(out / "ecgfm_emb.npz", **res)
    ok = ~np.isnan(res["limb_rho"][:, 0])
    meta = {"model": "ECG-FM pretrained (wav2vec 2.0 + CMSC + RLM), no fine-tuning", "hf_repo": HF_REPO,
            "hf_revision": HF_REVISION, "ckpt": args.ckpt, "ckpt_sha256": CKPT_SHA256,
            "fairseq_signals_commit_expected": FAIRSEQ_COMMIT, "versions": versions(),
            "lance": args.lance, "lance_leads": LANCE_LEADS, "fm_leads": FM_LEADS,
            "preprocessing": "ReorderLeads(raise) -> LinearResample(500) -> HandleConstantLeads(zero) -> Standardize "
                             "-> SegmentNonoverlapping(2500)",
            "pooling": "per 5 s segment x.sum(1)/(x != 0).sum(1) over extract_features(mask=False)['x'], "
                       "then mean of the 2 segments",
            "n_ecgs": int(len(rows)), "emb_dim": int(res["emb"].shape[1]),
            "limb_check": {"degenerate": int((~ok).sum()),
                           "declared_better_than_swap": float((res["limb_rho"][ok, 0] < res["limb_rho"][ok, 1]).mean()),
                           "declared_rho_median": float(np.median(res["limb_rho"][ok, 0]))}}
    (out / "ecgfm_emb.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out / 'ecgfm_emb.npz'}: emb {res['emb'].shape}", flush=True)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("STOP: no CUDA device")
    device = torch.device("cuda")
    pairs, usable, rows = usable_ecgs()
    print(f"usable pairs {usable.sum():,}; distinct ECGs {len(rows):,}", flush=True)
    if args.smoke:
        smoke(args, pairs, usable, rows, device)
    else:
        full(args, rows, device)


if __name__ == "__main__":     # spawned DataLoader workers re-import this module
    main()
