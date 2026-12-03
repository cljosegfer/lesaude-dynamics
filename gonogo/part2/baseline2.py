"""
Baseline 2: AD-JEPA Action-Mean Centering, Trained In (Plan Revision 16)
========================================================================
li2026dueling, Eq. (1) of §3.2, with the fallback multi-label reading of revision 16:

    ŷ(x, a) = g(x) + [ f(x, a) - (1/K) Σ_k f(x, a'_k) ],   K = 64,

f the baseline-1 head (Proj_ω + Dyn_φ, baseline1.forward), g an action-free head with Dyn_φ's layout (Linear(state -> 256),
ReLU, residual block 256, Linear(256 -> dim)), and the a'_k drawn per state uniformly with replacement from the
minibatch's own action vectors (whole rows: real codes + injected labels). Trained with baseline 1's objective and
budget (MSE on the standardised change, Adam lr 1e-3, weight decay 1e-4, batch 1024, 12 epochs), 3 seeds with baseline
1's initialisations of f and minibatch orders. Score: the flip readout δ_c = ŷ(x, a_c=1) - ŷ(x, a_c=0) =
f(x, a_c=1) - f(x, a_c=0) (g and the per-state centering term cancel; Prop. 2(ii)), S_c = δ_c' M δ_c. No CRT.

Commands
--------
posthoc-check  revision 16 (b): post-hoc centering of a retrained baseline-1 fit leaves S_c unchanged (b, draw 0, γ_mix 1)
timing         one configuration (1 draw x 1 seed) per environment; scores are discarded unread; prints the times
semisynth      b, γ_mix in {1, 0}, 8 draws x 3 seeds (the datasets of baseline 1)       -> outputs/part2/baseline2/semisynth
latent         latent γ sweep, 8 draws x 3 seeds (the draws of baseline 1)               -> outputs/part2/baseline2/latent
summary        tables, C2 reading next to baseline 1, the comparison table and figure   -> outputs/part2/compare
Every run command skips configurations whose file exists (resumable).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gonogo" / "part2"))
import baseline1 as b1  # noqa: E402
from baseline1 import BATCH, DEV, H_DIM, LR, N_FLIP, WD, _lin, flip_scores, forward, init_params, to_dev  # noqa: E402

OUTD = ROOT / "outputs" / "part2" / "baseline2"
K_CENTER = 64


# ------------------------------------------------------------------------------------------------ model
def init_g(seed, s_dim, out_dim):
    gen = torch.Generator().manual_seed(int(seed))
    V, d = _lin(gen, 1, s_dim, H_DIM)
    R1, r1 = _lin(gen, 1, H_DIM, H_DIM)
    R2, r2 = _lin(gen, 1, H_DIM, H_DIM)
    Vo, do = _lin(gen, 1, H_DIM, out_dim)
    return [t[0].to(DEV).requires_grad_(True) for t in (V, d, R1, r1, R2, r2, Vo, do)]


def g_forward(G, xs):
    V, d, R1, r1, R2, r2, Vo, do = G
    h = torch.relu(xs @ V + d)
    h = torch.relu(h + torch.relu(h @ R1 + r1) @ R2 + r2)
    return h @ Vo + do


def center_term(P, xs, aR, lab, gen, K):
    """(1/K) Σ_k f(x, a'_k) per state, the a'_k drawn uniformly with replacement from the rows of (aR, lab)."""
    B = xs.shape[0]
    j = torch.randint(aR.shape[0], (B * K,), generator=gen, device=DEV)
    f_s = forward(P, xs.repeat_interleave(K, 0), aR[j], lab[j][None])[0]
    return f_s.reshape(B, K, -1).mean(1)


def train_b2(seed, xs, aR, lab, Y, epochs, order_seed, center_seed, K=K_CENTER, center=True, losses=None, optim="adam"):
    """One baseline-2 fit. f is initialised exactly as baseline 1's observed fit of this seed; g from its own stream.
    center=False gives the paper's noncentered rung g(x) + f(x, a) (diagnostics only)."""
    n = xs.shape[0]
    P = init_params([seed * 1_000_003], xs.shape[1], aR.shape[1], lab.shape[1], Y.shape[1])
    G = init_g(seed * 1_000_003 + 777_777, xs.shape[1], Y.shape[1])
    # rev 16: Adam with coupled weight decay (superseded on b by collapse); rev 17: decoupled AdamW
    opt = (torch.optim.AdamW if optim == "adamw" else torch.optim.Adam)(P + G, lr=LR, weight_decay=WD)
    g_order = torch.Generator(device="cpu").manual_seed(int(order_seed))
    g_c = torch.Generator(device=DEV).manual_seed(int(center_seed))
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g_order).to(DEV)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb, ab, lb = xs[idx], aR[idx], lab[idx]
            pred = g_forward(G, xb) + forward(P, xb, ab, lb[None])[0]
            if center:
                pred = pred - center_term(P, xb, ab, lb, g_c, K)
            loss = ((pred - Y[idx]) ** 2).mean()
            if losses is not None:
                losses.append(float(loss))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return [p.detach() for p in P], [p.detach() for p in G]


def pnorm(params):
    return float(torch.sqrt(sum((p.double() ** 2).sum() for p in params)))


def invalid_fit(f_norm, g_norm, S):
    """Revision 17 collapse criterion: ||θ_f|| < 1e-4 ||θ_g|| (when there is an action-free head) or all flips exactly 0."""
    return bool((np.isfinite(g_norm) and f_norm < 1e-4 * g_norm) or np.all(np.asarray(S) == 0))


def run_config(xs, aR, lab, Y, sd, M, epochs, flip_rows, seeds=(1, 2, 3), K=K_CENTER, cseed=0, optim="adam", model="b2"):
    """model b2: baseline 2 (g + centred f); model b1: baseline 1's observed fit alone (rev 17 sensitivity, no CRT)."""
    labs = torch.as_tensor(lab, device=DEV).half()[None]
    lab_f = labs[0].float()
    D, S, FN, GN, INV = [], [], [], [], []
    for s in seeds:
        if model == "b1":
            tr = b1.train_heads([s * 1_000_003], xs, aR, labs, Y, epochs, order_seed=100 + (s - 1), optim=optim)
            P, g_n = tr[0][1], float("nan")
        else:
            P, G = train_b2(s, xs, aR, lab_f, Y, epochs, order_seed=100 + (s - 1), center_seed=cseed + s, K=K,
                            optim=optim)
            g_n = pnorm(G)
        d_raw, Sc = flip_scores([(slice(0, 1), P)], xs, aR, labs, flip_rows, sd, M)
        D.append(d_raw[0])
        S.append(Sc[0])
        FN.append(pnorm(P))
        GN.append(g_n)
        INV.append(invalid_fit(FN[-1], g_n, Sc[0]))
    return np.stack(D), np.stack(S), np.array(FN), np.array(GN), np.array(INV)


def out_dir(model, optim):
    if model == "b1":
        return ROOT / "outputs" / "part2" / f"baseline1_{optim}"
    return OUTD if optim == "adam" else ROOT / "outputs" / "part2" / f"baseline2_{optim}"


def flip_rows_for(n):
    return torch.as_tensor(np.sort(np.random.default_rng(4096).choice(n, N_FLIP, replace=False)), device=DEV)


def epochs_fixed():
    return json.loads((b1.OUTD / "pilot.json").read_text())["best_epoch"]


# ------------------------------------------------------------------------------------------------ data
def b_config(ss, S, dr, gamma):
    Dj, lab, meta = b1.b_dataset(ss, S, dr, gamma)
    return lab, (Dj - S["D"].mean(0)) / S["sdD"], meta


def latent_config(C, dr, gamma):
    import latent_sweep as ls
    G = ls.generate(C, dr)
    cs, D = ls.dataset(G, gamma)
    lab = np.stack([c["a"] for c in cs], 1)
    sd = G["D0"].std(0)
    meta = [{"kind": c["kind"], "code": c["code"], "onsets": int(c["a"].sum()), "events": int(c["e"].sum()),
             "psi2_true": float((ls.SCALE * c["vec"]) @ G["M"] @ (ls.SCALE * c["vec"])) if c["vec"] is not None else 0.0}
            for c in cs]
    return G, lab, (D - G["D0"].mean(0)) / sd, sd, meta


# ------------------------------------------------------------------------------------------------ commands
def cmd_posthoc_check(args):
    """Post-hoc centering of baseline 1 leaves the flip score unchanged (revision 16 b)."""
    epochs = epochs_fixed()
    ss, S, state, a_ws = b1.b_setup()
    xs, aR = to_dev(state, a_ws)
    Mt = torch.as_tensor(S["M"], device=DEV, dtype=torch.float32)
    sdt = torch.as_tensor(S["sdD"], device=DEV, dtype=torch.float32)
    rows = flip_rows_for(S["n"])
    lab, Y, meta = b_config(ss, S, 0, 1.0)
    (Yt,) = to_dev(Y)
    labs = torch.as_tensor(lab, device=DEV).half()[None]
    trained = b1.train_heads([1 * 1_000_003], xs, aR, labs, Yt, epochs, order_seed=100)
    _, S_raw = flip_scores(trained, xs, aR, labs, rows, sdt, Mt)
    # post hoc: centred predictions f(x, a) - (1/K) Σ_k f(x, a'_k), the same draws for both queries of a state
    P = trained[0][1]
    gen = torch.Generator(device=DEV).manual_seed(2016)
    with torch.no_grad():
        xr, ar, lr = xs[rows], aR[rows], labs[0][rows].float()
        cen = torch.cat([center_term(P, xr[i:i + 512], aR, labs[0].float(), gen, K_CENTER)
                         for i in range(0, len(rows), 512)])
        deltas = []
        for c in range(lab.shape[1]):
            on, off = lr.clone(), lr.clone()
            on[:, c], off[:, c] = 1.0, 0.0
            y_on = forward(P, xr, ar, on[None])[0] - cen
            y_off = forward(P, xr, ar, off[None])[0] - cen
            deltas.append((y_on - y_off).mean(0))
        d_raw = torch.stack(deltas) * sdt[None]
        S_post = torch.einsum("cd,de,ce->c", d_raw, Mt, d_raw).cpu().numpy()
    saved = np.load(b1.OUTD / "semisynth" / "draw0_g1.0.npz", allow_pickle=True)["S_obs"][0]
    out = {"draw": 0, "gamma_mix": 1.0, "seed": 1, "K": K_CENTER, "epochs": epochs,
           "max_abs_diff_posthoc_vs_raw": float(np.abs(S_post - S_raw[0]).max()),
           "max_rel_diff_posthoc_vs_raw": float((np.abs(S_post - S_raw[0]) / np.maximum(np.abs(S_raw[0]), 1e-12)).max()),
           "max_abs_diff_retrained_vs_saved_baseline1": float(np.abs(S_raw[0] - saved).max()),
           "max_rel_diff_retrained_vs_saved_baseline1": float((np.abs(S_raw[0] - saved) / np.maximum(np.abs(saved), 1e-12)).max()),
           "note": "post hoc and raw use the same trained baseline-1 fit; retrained vs saved compares this retrain with "
                   "the saved baseline-1 run (batched with 500 null heads; GPU summation order may differ)"}
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "posthoc_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_timing(args):
    """Times one configuration (1 draw x 1 seed) per environment. Scores are computed and discarded unread."""
    epochs = epochs_fixed()
    times = {}
    t0 = time.time()
    ss, S, state, a_ws = b1.b_setup()
    xs, aR = to_dev(state, a_ws)
    Mt = torch.as_tensor(S["M"], device=DEV, dtype=torch.float32)
    sdt = torch.as_tensor(S["sdD"], device=DEV, dtype=torch.float32)
    rows = flip_rows_for(S["n"])
    times["b_setup_s"] = time.time() - t0
    t0 = time.time()
    lab, Y, _ = b_config(ss, S, 0, 1.0)
    (Yt,) = to_dev(Y)
    times["b_dataset_s"] = time.time() - t0
    torch.cuda.synchronize()
    t0 = time.time()
    run_config(xs, aR, lab, Yt, sdt, Mt, epochs, rows, seeds=(1,), K=args.k)
    torch.cuda.synchronize()
    times["b_one_seed_s"] = time.time() - t0
    import latent_sweep as ls
    t0 = time.time()
    C = ls.calib()
    G, lab, Y, sd, _ = latent_config(C, 0, 1.0)
    xs, Yt = to_dev(G["X"], Y)
    aR0 = torch.zeros((G["n"], 0), device=DEV)
    Mt = torch.as_tensor(G["M"], device=DEV, dtype=torch.float32)
    sdt = torch.as_tensor(sd, device=DEV, dtype=torch.float32)
    times["latent_dataset_s"] = time.time() - t0
    torch.cuda.synchronize()
    t0 = time.time()
    run_config(xs, aR0, lab, Yt, sdt, Mt, epochs, flip_rows_for(G["n"]), seeds=(1,), K=args.k)
    torch.cuda.synchronize()
    times["latent_one_seed_s"] = time.time() - t0
    b_cfg = times["b_dataset_s"] + 3 * times["b_one_seed_s"]
    l_cfg = times["latent_dataset_s"] + 3 * times["latent_one_seed_s"]
    proj = times["b_setup_s"] + 16 * b_cfg + 40 * l_cfg
    out = {"K": args.k, "epochs": epochs, **{k: round(v, 1) for k, v in times.items()},
           "b_config_s (dataset + 3 seeds)": round(b_cfg, 1), "latent_config_s (dataset + 3 seeds)": round(l_cfg, 1),
           "projected_total_min (16 b + 40 latent configs)": round(proj / 60, 1),
           "note": "scores computed and discarded unread"}
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f"timing_K{args.k}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_semisynth(args):
    epochs = epochs_fixed()
    ss, S, state, a_ws = b1.b_setup()
    xs, aR = to_dev(state, a_ws)
    Mt = torch.as_tensor(S["M"], device=DEV, dtype=torch.float32)
    sdt = torch.as_tensor(S["sdD"], device=DEV, dtype=torch.float32)
    rows = flip_rows_for(S["n"])
    outd = out_dir(args.model, args.optim) / "semisynth"
    outd.mkdir(parents=True, exist_ok=True)
    for gamma in [float(x) for x in args.gammas.split(",")]:
        for dr in range(args.draws):
            f = outd / f"draw{dr}_g{gamma}.npz"
            if f.exists():
                continue
            t0 = time.time()
            lab, Y, meta = b_config(ss, S, dr, gamma)
            (Yt,) = to_dev(Y)
            d_raw, Sc, fn, gn, inv = run_config(xs, aR, lab, Yt, sdt, Mt, epochs, rows, K=args.k,
                                                cseed=50_000 + 1000 * dr + int(gamma * 10), optim=args.optim,
                                                model=args.model)
            np.savez(f, delta_obs=d_raw, S_obs=Sc, meta=json.dumps(meta), epochs=epochs, K=args.k, f_norm=fn,
                     g_norm=gn, invalid=inv, optim=args.optim, model=args.model)
            print(f"  {args.model}/{args.optim} semisynth draw {dr} γ_mix {gamma}: {time.time() - t0:.0f} s, "
                  f"invalid fits {int(inv.sum())}/3", flush=True)


def cmd_latent(args):
    import latent_sweep as ls
    epochs = epochs_fixed()
    C = ls.calib()
    outd = out_dir(args.model, args.optim) / "latent"
    outd.mkdir(parents=True, exist_ok=True)
    for gamma in [float(x) for x in args.gammas.split(",")]:
        for dr in range(args.draws):
            f = outd / f"draw{dr}_g{gamma}.npz"
            if f.exists():
                continue
            t0 = time.time()
            G, lab, Y, sd, meta = latent_config(C, dr, gamma)
            xs, Yt = to_dev(G["X"], Y)
            aR0 = torch.zeros((G["n"], 0), device=DEV)
            Mt = torch.as_tensor(G["M"], device=DEV, dtype=torch.float32)
            sdt = torch.as_tensor(sd, device=DEV, dtype=torch.float32)
            d_raw, Sc, fn, gn, inv = run_config(xs, aR0, lab, Yt, sdt, Mt, epochs, flip_rows_for(G["n"]), K=args.k,
                                                cseed=60_000 + 1000 * dr + int(gamma * 10), optim=args.optim,
                                                model=args.model)
            np.savez(f, delta_obs=d_raw, S_obs=Sc, meta=json.dumps(meta), epochs=epochs, K=args.k, f_norm=fn,
                     g_norm=gn, invalid=inv, optim=args.optim, model=args.model)
            print(f"  {args.model}/{args.optim} latent draw {dr} γ {gamma}: {time.time() - t0:.0f} s, "
                  f"invalid fits {int(inv.sum())}/3", flush=True)


def cmd_diagnose(args):
    """Implementation check on b (draw 0, γ_mix 1, seed 1): baseline 2 at K 64 and 256, without the real codes,
    the noncentered rung g + f, and baseline 1's single fit; flip scores by code type, final training loss."""
    from sklearn.metrics import roc_auc_score
    epochs = epochs_fixed()
    ss, S, state, a_ws = b1.b_setup()
    xs, aR = to_dev(state, a_ws)
    Mt = torch.as_tensor(S["M"], device=DEV, dtype=torch.float32)
    sdt = torch.as_tensor(S["sdD"], device=DEV, dtype=torch.float32)
    rows = flip_rows_for(S["n"])
    lab, Y, meta = b_config(ss, S, 0, 1.0)
    (Yt,) = to_dev(Y)
    labs = torch.as_tensor(lab, device=DEV).half()[None]
    kinds = np.array([m["kind"] for m in meta])
    truth = np.array([m["psi2_true"] for m in meta])
    aR0 = torch.zeros((S["n"], 0), device=DEV)
    out = {}

    def report(name, P, aRv, losses):
        _, Sc = flip_scores([(slice(0, 1), P)], xs, aRv, labs, rows, sdt, Mt)
        Sc = Sc[0]
        g, u = Sc[kinds == "G"], Sc[kinds == "U"]
        out[name] = {"train_loss_last_epoch": float(np.mean(losses[-35:])) if losses else None,
                     **{f"S_median_{k}": float(np.median(Sc[kinds == k])) for k in ("G", "U", "UC", "GC")},
                     "GC_bias_median": float(np.median(np.sqrt(Sc[kinds == "GC"] / truth[kinds == "GC"]))),
                     "G_bias_median": float(np.median(np.sqrt(Sc[kinds == "G"] / truth[kinds == "G"]))),
                     "AUROC_G_vs_U": float(roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(u))], np.r_[g, u]))}
        print(name, json.dumps(out[name]), flush=True)

    lab_f = labs[0].float()
    for name, kw, aRv in (("b2_K64", {"K": 64}, aR), ("b2_K256", {"K": 256}, aR), ("b2_noA_K64", {"K": 64}, aR0),
                          ("noncentered_g_plus_f", {"center": False}, aR)):
        losses = []
        P, _ = train_b2(1, xs, aRv, lab_f, Yt, epochs, order_seed=100, center_seed=1, losses=losses, **kw)
        report(name, P, aRv, losses)
    tr = b1.train_heads([1 * 1_000_003], xs, aR, labs, Yt, epochs, order_seed=100)
    report("baseline1_single_fit", tr[0][1], aR, None)
    (OUTD / "diagnose_b_draw0_g1.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["posthoc-check", "timing", "semisynth", "latent", "summary", "diagnose"])
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--gammas", default=None)
    ap.add_argument("--k", type=int, default=K_CENTER)
    ap.add_argument("--optim", default="adam", choices=["adam", "adamw"], help="rev 16: adam (superseded); rev 17: adamw")
    ap.add_argument("--model", default="b2", choices=["b2", "b1"], help="b1: baseline 1 sensitivity fits (rev 17)")
    a_ = ap.parse_args()
    if a_.gammas is None:
        a_.gammas = "1.0,0.0" if a_.cmd == "semisynth" else "4.0,2.0,1.0,0.5,0.0"
    if a_.cmd == "summary":
        from compare_methods import main as summary_main
        summary_main()
    else:
        {"posthoc-check": cmd_posthoc_check, "timing": cmd_timing, "semisynth": cmd_semisynth,
         "latent": cmd_latent, "diagnose": cmd_diagnose}[a_.cmd](a_)
