#!/usr/bin/env python3
"""
Paired comparison of the baselines with the Part 1 estimator on the semi-synthetic test on b (report only; no new fit).

Inputs (read only):
  outputs/part2/semisynth/sweep_rows.csv              Part 1 estimator (estimator == "part1"); rev-12 sweep, 8 draws
  outputs/part2/baseline1_adamw/rows_semisynth.csv    baseline 1, AdamW: 8 draws x 3 seeds, γmix 0 and 1
  outputs/part2/baseline2_adamw/rows_semisynth.csv    baseline 2 (AdamW; the C2 entry): same design

Flag ("at the F1 threshold"), as in compare_methods.py:
  baselines   the stored column above_f1: score at or above the G-vs-U F1 threshold of its own draw, γmix and seed.
  Part 1      T at or above the draw's G-vs-U F1 threshold on T (baseline1.f1_threshold, as compare_methods.
              part1_oracle_b). The G and U codes are injected at γmix 0 and shared by every γmix of the draw.

Shares per draw (baselines averaged over their 3 seeds first):
  UC          confounded codes without an effect (6 per draw)
  effect      codes with an effect: G + GC (6 + 3 per draw); G and GC also separately
Paired difference per draw = baseline share − Part 1 share. Reported: the mean over the 8 draws, a 95% percentile
interval from 10,000 bootstrap resamples of the draws (one index matrix, seed 0, shared by every comparison), and the
number of draws in which the baseline flags more (also fewer and equal). The baselines were run at γmix 0 and 1 only,
so 0.25, 0.5 and 0.75 cannot be paired; Part 1's shares there are listed for context.

Checks: the design counts, no invalid fit listed in outputs/part2/compare/invalid_fits.csv, and the unpaired means equal
outputs/part2/compare/compare.json (b.<method>.<γ>.UC and .G).

Output: outputs/part2/paired/paired.{json,md}

Run (CPU, seconds):
  python -I gonogo/part2/paired_semisynth.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gonogo" / "part2"))
import baseline1 as b1  # noqa: E402  (f1_threshold, as used by compare_methods.py)

P2 = ROOT / "outputs" / "part2"
OUT = P2 / "paired"
BASELINES = {"baseline1_adamw": ("Baseline 1, AdamW", "baseline1_adamw"),
             "baseline2_adamw": ("Baseline 2, AdamW", "baseline2")}     # second item: key in compare.json
N_BOOT, SEED = 10_000, 0
METRICS = {"UC": ("UC",), "effect": ("G", "GC"), "G": ("G",), "GC": ("GC",)}
METRIC_LABEL = {"UC": "confounded codes without an effect (UC)", "effect": "codes with an effect (G + GC)",
                "G": "unconfounded codes with an effect (G)", "GC": "confounded codes with an effect (GC)"}
DESIGN = {"G": 6, "U": 6, "UC": 6, "GC": 3}


def part1_flags():
    """Part 1 rows with the draw's G-vs-U F1 flag; G and U rows carry no γmix (shared by every γmix)."""
    df = pd.read_csv(P2 / "semisynth" / "sweep_rows.csv")
    df = df[df.estimator == "part1"].copy()
    flags = []
    for dr, x in df.groupby("draw"):
        assert (x[x.kind == "G"].shape[0], x[x.kind == "U"].shape[0]) == (DESIGN["G"], DESIGN["U"])
        assert x[x.kind.isin(["G", "U"])].gamma_mix.isna().all()
        thr = b1.f1_threshold(x[x.kind == "G"]["T"].values, x[x.kind == "U"]["T"].values)
        flags.append(pd.Series(x["T"].values >= thr, index=x.index))
    df["flag"] = pd.concat(flags)
    return df


def part1_shares(df, gamma):
    """Per draw: share flagged for each metric at this γmix."""
    out = {}
    for dr, x in df.groupby("draw"):
        sel = {"G": x[x.kind == "G"], "UC": x[(x.kind == "UC") & (x.gamma_mix == gamma)],
               "GC": x[(x.kind == "GC") & (x.gamma_mix == gamma)]}
        assert {k: len(v) for k, v in sel.items()} == {k: DESIGN[k] for k in sel}, (dr, gamma)
        out[int(dr)] = {m: float(pd.concat([sel[k] for k in kinds]).flag.mean()) for m, kinds in METRICS.items()}
    return out


def baseline_shares(df, gamma):
    """Per draw: share flagged for each metric at this γmix, per seed, then averaged over the seeds."""
    out = {}
    x0 = df[df.gamma == gamma]
    for dr, x in x0.groupby("draw"):
        per_seed = []
        assert sorted(x.seed.unique()) == [0, 1, 2], (dr, gamma)
        for s, y in x.groupby("seed"):
            assert {k: int((y.kind == k).sum()) for k in DESIGN} == DESIGN, (dr, gamma, s)
            per_seed.append({m: float(y[y.kind.isin(kinds)].above_f1.mean()) for m, kinds in METRICS.items()})
        out[int(dr)] = {m: float(np.mean([p[m] for p in per_seed])) for m in METRICS}
    return out


def paired(base, ours, idx):
    draws = sorted(ours)
    assert sorted(base) == draws
    res = {}
    for m in METRICS:
        d = np.array([base[k][m] - ours[k][m] for k in draws])
        bs = d[idx].mean(1)
        res[m] = {"baseline_mean": float(np.mean([base[k][m] for k in draws])),
                  "part1_mean": float(np.mean([ours[k][m] for k in draws])),
                  "diff_mean": float(d.mean()),
                  "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "draws_baseline_more": int((d > 1e-12).sum()), "draws_baseline_fewer": int((d < -1e-12).sum()),
                  "draws_equal": int((np.abs(d) <= 1e-12).sum()), "n_draws": len(draws),
                  "per_draw_diff": [float(v) for v in d]}
    return res


def fmt(v):
    return f"{v:+.3f}".replace("-", "\u2212")


def main():
    inv = pd.read_csv(P2 / "compare" / "invalid_fits.csv") if (P2 / "compare" / "invalid_fits.csv").stat().st_size > 1 \
        else pd.DataFrame()
    assert inv.empty, "invalid fits are listed; exclude them as compare_methods.py does"
    cmp_b = json.loads((P2 / "compare" / "compare.json").read_text())["b"]
    p1 = part1_flags()
    gammas_p1 = sorted(float(g) for g in p1.gamma_mix.dropna().unique())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 8, size=(N_BOOT, 8))
    res = {"settings": {"n_boot": N_BOOT, "seed": SEED, "flag": "F1 threshold (compare_methods.py reading)",
                        "pairing": "by draw; baselines averaged over 3 seeds first",
                        "difference": "baseline share minus Part 1 share",
                        "metrics": METRIC_LABEL},
           "part1_only": {}, "paired": {}}
    ours = {g: part1_shares(p1, g) for g in gammas_p1}
    for g in gammas_p1:
        res["part1_only"][str(g)] = {m: float(np.mean([v[m] for v in ours[g].values()])) for m in METRICS}
    for key, (label, ckey) in BASELINES.items():
        df = pd.read_csv(P2 / key / "rows_semisynth.csv")
        assert df.above_f1.dtype == bool
        res["paired"][key] = {"label": label}
        for g in sorted(df.gamma.unique()):
            base = baseline_shares(df, g)
            r = paired(base, ours[g], idx)
            # unpaired means equal compare.json's (balanced design)
            assert abs(r["UC"]["baseline_mean"] - cmp_b[ckey][str(g)]["UC"]) < 1e-9, (key, g)
            assert abs(r["G"]["baseline_mean"] - cmp_b[ckey][str(g)]["G"]) < 1e-9, (key, g)
            assert abs(r["UC"]["part1_mean"] - cmp_b["part1"][str(g)]["UC"]) < 1e-9, g
            assert abs(r["G"]["part1_mean"] - cmp_b["part1"][str(g)]["G"]) < 1e-9, g
            res["paired"][key][str(float(g))] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired.json").write_text(json.dumps(res, indent=1))

    L = ["# Paired comparison on the semi-synthetic test on b (report only)", "",
         "Flag: at or above the G-vs-U F1 threshold (baselines: stored `above_f1`, per draw, γmix and seed; Part 1: T "
         "against the draw's threshold, as in `compare_methods.py`). Shares per draw, baselines averaged over their 3 "
         "seeds first. Difference = baseline − Part 1, paired by draw; mean over 8 draws; 95% percentile interval from "
         f"{N_BOOT:,} bootstrap resamples of the draws (seed {SEED}); draws in which the baseline flags more / fewer / "
         "the same. The baselines were run at γmix 0 and 1 only, so only those are paired. Unpaired means reproduce "
         "`outputs/part2/compare/compare.json`. No invalid fit is listed.", ""]
    for m in ("UC", "effect"):
        L += [f"## Share of {METRIC_LABEL[m]} flagged", "",
              "| γmix | Baseline | Baseline share | Part 1 share | Difference [95% CI] | Draws: baseline more / fewer / same |",
              "|---|---|---|---|---|---|"]
        for g in ("0.0", "1.0"):
            for key, (label, _) in BASELINES.items():
                r = res["paired"][key][g][m]
                L.append(f"| {float(g):g} | {label} | {r['baseline_mean']:.3f} | {r['part1_mean']:.3f} | "
                         f"{fmt(r['diff_mean'])} [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | "
                         f"{r['draws_baseline_more']} / {r['draws_baseline_fewer']} / {r['draws_equal']} |")
        L.append("")
    L += ["## Secondary: G and GC separately", "",
          "| γmix | Baseline | Codes | Baseline share | Part 1 share | Difference [95% CI] | Draws: more / fewer / same |",
          "|---|---|---|---|---|---|---|"]
    for g in ("0.0", "1.0"):
        for key, (label, _) in BASELINES.items():
            for m in ("G", "GC"):
                r = res["paired"][key][g][m]
                L.append(f"| {float(g):g} | {label} | {m} | {r['baseline_mean']:.3f} | {r['part1_mean']:.3f} | "
                         f"{fmt(r['diff_mean'])} [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | "
                         f"{r['draws_baseline_more']} / {r['draws_baseline_fewer']} / {r['draws_equal']} |")
    L += ["", "## Part 1 alone at every γmix (context; no baseline run at 0.25, 0.5, 0.75)", "",
          "| γmix | UC | G + GC | G | GC |", "|---|---|---|---|---|"]
    for g, v in res["part1_only"].items():
        L.append(f"| {float(g):g} | {v['UC']:.3f} | {v['effect']:.3f} | {v['G']:.3f} | {v['GC']:.3f} |")
    L += ["", "G codes and the F1 threshold: the threshold is chosen on the same draw's G and U codes, for every method, "
          "so the G share is partly fitted on itself. Part 1's G and U codes are injected at γmix 0 and shared by every "
          "γmix of a draw; the baselines' G codes come from each γmix file's own fit."]
    (OUT / "paired.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
