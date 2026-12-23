"""
Numbers and Table of the Method Section
=======================================
Writes paper/numbers/method_numbers.tex (one \\newcommand per number of sections/04_method.tex and of the pseudo-code
in appendix/validation_details.tex, each with its source) and paper/tables/method_roles.tex (code sets, roles and
folds, written with those macros and with \\Data* macros of numbers/data_numbers.tex).

Every number is read from an aggregate output, from a run's recorded hyperparameters, or from a default of the code
that produced the outputs; nothing is computed beyond counting, parsing and inverting the normal quantiles. The frozen
file is checked against its recorded SHA-256 and only read. Numbers the method needs but no output holds (the clinical
margin, the overlap threshold) are written as visible \\TODO placeholders and listed on stdout.

  outputs/phase05/freeze/label_sets.json            rotation set (= A), its groups, validation controls (SHA-256 checked)
  outputs/phase05/8_3d_b/gain/clean_bm_b_z+A_<code>.json
                                                    tested codes: hyperparameters (hidden units, seeds, CRT draws of the
                                                    gain, z variables, set A) of the R-learner runs
  outputs/phase05/9_3e_b/gamma.json                 margin: withheld codes, pooled DerSimonian-Laird fit, its one-sided
                                                    multiplier, tested roles and folds, the 0.5c usability threshold
  outputs/phase05/4b_rev8/results.json              selection folds (representation chosen on folds 0-9: 0-4 vs 5-9)
  outputs/phase05/10_0.5a_b/folds10_19/results.json reporting folds of the positive controls (10-14 vs 15-19)
  outputs/phase05/10_0.5a_b/folds_all_halves/results.json   halves of every other code (0-9 vs 10-19)
  outputs/gonogo_part1/controls.log                 stable usable pairs (the noise floor's pairs; also \\DataPairsStableUsable)
  outputs/part2/semisynth/sweep_rows.csv            interval multiplier ((T - lo) / sqrt(var)) and CRT draws (1 / min p - 1)
  gonogo/part2/semisynth.py                         bootstrap draws per half (default of infer(), used by every Part 2 run)
  gonogo/phase05/gamma_b.py                         bootstrap draws of the Phase 0.5 percentile intervals and of v_n
  gonogo/part1/gain.py                              number of hidden layers of the base model (module docstring)
  outputs/codemap/codemap.json                      the per-code map (plan rev. 21): its code groups, CRT and bootstrap
                                                    draws, clinical thresholds delta, clinical margin eps^2, margins
  outputs/fm/excess/excess.json                     the margin under the corrected inference (margins.b3.all.var), which
                                                    the map reads (checked equal; 182 rotation codes, none dropped)
  gonogo/codemap/codemap.py                         class thresholds (R_c, BH level) and readout bootstrap draws
  outputs/codemap/reading.json                      the readout features of each code (the family of the per-code
                                                    Benjamini-Hochberg marks, PR included)

Usage (from the repository root, with the project env): python -I paper/scripts/make_method_numbers.py
"""

import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs"
P05 = OUT / "phase05"
PAPER = REPO / "paper"
NUMBERS = PAPER / "numbers" / "method_numbers.tex"
TABLE = PAPER / "tables" / "method_roles.tex"

FROZEN = P05 / "freeze" / "label_sets.json"
FROZEN_SHA = P05 / "freeze" / "label_sets.sha256"
POSITIVE = ["I44", "I45", "I47", "I48", "I49"]
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}

macros = []        # (name, value, source)
missing = []       # (name, what)


def rel(p):
    return str(Path(p).relative_to(REPO))


def add(name, value, source):
    assert re.fullmatch(r"Method[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in {m[0] for m in macros}, f"duplicate macro {name}"
    macros.append((name, str(value), source))


def todo(name, what, source):
    add(name, f"\\TODO{{{what}}}", f"PLACEHOLDER: {source}")
    missing.append((name, what))


def grab(path, pattern, cast=str):
    m = re.search(pattern, Path(path).read_text())
    assert m, f"pattern not found in {rel(path)}: {pattern}"
    return [cast(g) for g in m.groups()]


def folds(s):
    """'0-4' -> '0--4' (en dash in LaTeX)."""
    assert re.fullmatch(r"\d+-\d+", s), s
    return s.replace("-", "--")


# ---------------------------------------------------------------- frozen file (read-only, SHA-checked)
sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
assert sha == FROZEN_SHA.read_text().split()[0], "frozen label_sets.json does not match its recorded SHA-256"
frozen = json.loads(FROZEN.read_text())
assert frozen["status"] == "frozen"
rotation = sorted(c for cs in frozen["rotation_groups"].values() for c in cs)
assert len(rotation) == frozen["counts"]["rotation"] and len(frozen["rotation_groups"]) == frozen["rule"]["rotation"]["groups"]
src_fz = f"{rel(FROZEN)} (SHA-256 {sha[:8]})"

# ---------------------------------------------------------------- R-learner runs of the tested codes (hparams)
gamma_path = P05 / "9_3e_b" / "gamma.json"
gamma = json.loads(gamma_path.read_text())
tested = gamma["tested"]
hp = {}
for c in tested:
    g = json.loads((P05 / "8_3d_b" / "gain" / f"clean_bm_b_z+A_{c}.json").read_text())
    assert g["cond"] == "z+A" and g["state"] == "bm" and g["target"] == "b" and g["subset"] == "clean"
    assert g["hparams"]["label_sets_sha256"] == sha, f"{c}: run not on the frozen sets"
    assert sorted(g["hparams"]["set_A"]) == rotation, f"{c}: set A differs from the frozen rotation set"
    hp[c] = g["hparams"]
for key in ("hidden", "seeds", "null_draws", "z_vars", "boot"):
    assert len({json.dumps(h[key]) for h in hp.values()}) == 1, f"tested runs differ in {key}"
h0 = next(iter(hp.values()))
assert h0["z_vars"] == ["log_gap", "setting_t", "setting_t1", "age", "male", "coding_t", "coding_t1"], h0["z_vars"]
src_hp = f"{rel(P05 / '8_3d_b/gain')}/clean_bm_b_z+A_<code>.json hparams (all {len(hp)} tested codes)"
(layers,) = grab(REPO / "gonogo/part1/gain.py", r"MLPs with (\w+) GELU hidden layers")
add("MethodHiddenLayers", WORDS[layers], f"{rel(REPO / 'gonogo/part1/gain.py')} docstring ('MLPs with {layers} GELU hidden layers')")
add("MethodHiddenUnits", h0["hidden"], f"{src_hp}.hidden")
add("MethodSeeds", h0["seeds"], f"{src_hp}.seeds (base-model predictions averaged over seeds)")

# ---------------------------------------------------------------- folds: selection, reporting, halves
sel = json.loads((P05 / "4b_rev8" / "results.json").read_text())
rep = json.loads((P05 / "10_0.5a_b" / "folds10_19" / "results.json").read_text())
hal = json.loads((P05 / "10_0.5a_b" / "folds_all_halves" / "results.json").read_text())
assert sel["summary"]["lw"]["clean"]["b"]["qualifies_3_of_5"], "b did not qualify on the selection folds"
(qual_min,) = [int(re.fullmatch(r"qualifies_(\d)_of_5", k).group(1)) for k in sel["summary"]["lw"]["clean"]["b"]
               if k.startswith("qualifies_")]
for name, d, key in [("Select", sel, "4b_rev8"), ("Report", rep, "10_0.5a_b/folds10_19"),
                     ("Half", hal, "10_0.5a_b/folds_all_halves")]:
    add(f"Method{name}FoldsA", folds(d["folds"]["A"]), f"{rel(P05 / key / 'results.json')} folds.A")
    add(f"Method{name}FoldsB", folds(d["folds"]["B"]), f"{rel(P05 / key / 'results.json')} folds.B")
add("MethodSelectMinPositive", qual_min,
    f"{rel(P05 / '4b_rev8/results.json')} summary key 'qualifies_{qual_min}_of_5' (choosing rule: lower bound > 0)")
# Tested codes: positive controls on the reporting quarters, every other tested code on the halves
pos = [c for c, v in tested.items() if v["role"] == "positive"]
amb = [c for c, v in tested.items() if v["role"] == "ambiguous"]
val = [c for c, v in tested.items() if v["role"] == "C1 control"]
assert sorted(pos) == POSITIVE and sorted(val) == sorted(frozen["validation_c1"]) and len(tested) == len(pos + amb + val)
assert all(tested[c]["folds"] == f"{rep['folds']['A']} vs {rep['folds']['B']}" for c in pos)
assert all(tested[c]["folds"] == f"{hal['folds']['A']} vs {hal['folds']['B']}" for c in amb + val)
assert not set(val) & set(rotation) and not set(pos + amb) & set(frozen["C0"])
add("MethodPositiveCount", len(pos), f"{rel(gamma_path)} tested, role 'positive' ({', '.join(pos)})")

# ---------------------------------------------------------------- noise floor (stable pairs, dimension of b)
n_floor, diag = gamma["noise_floor"]["all folds"]
assert n_floor == hal["noise_floor_pairs"]
(n_stable,) = grab(OUT / "gonogo_part1/controls.log", r"cardiac-stable ([\d,]+)", lambda s: int(s.replace(",", "")))
assert n_floor == n_stable, "noise-floor pairs differ from \\DataPairsStableUsable"
assert gamma["metric"].startswith("Ledoit-Wolf")

# ---------------------------------------------------------------- inference
rows = pd.read_csv(OUT / "part2/semisynth/sweep_rows.csv")
z2 = ((rows["T"] - rows["lo"]) / np.sqrt(rows["var"])).to_numpy()
assert np.allclose(z2, z2[0], atol=1e-6), "interval multiplier not constant"
z2 = round(float(z2[0]), 3)
n_crt = round(1 / rows["p_crt"].min() - 1)
assert np.allclose(rows["p_crt"] * (n_crt + 1), np.round(rows["p_crt"] * (n_crt + 1))), "p_crt not on the CRT grid"
(n_boot,) = grab(REPO / "gonogo/part2/semisynth.py", r"def infer\([^)]*n_boot=(\d+)", int)
(n_boot_real,) = grab(REPO / "gonogo/phase05/gamma_b.py", r"(?m)^N_BOOT = (\d+)", int)
assert max(v["lw"]["n_boot_finite"] for v in tested.values()) == n_boot_real
level2 = 2 * NormalDist().cdf(z2) - 1                 # two-sided interval level
add("MethodZTwoSided", f"{z2:.2f}", f"{rel(OUT / 'part2/semisynth/sweep_rows.csv')}: (T - lo) / sqrt(var), all {len(rows)} rows "
    "(gonogo/part2/semisynth.py infer)")
add("MethodCILevel", f"{100 * level2:.0f}", "normal two-sided level of \\MethodZTwoSided")
add("MethodCIErrOneSided", f"{100 * (1 - level2) / 2:.1f}", "one-sided error of that interval, 100 (1 - level) / 2")
add("MethodCRTDraws", n_crt, f"{rel(OUT / 'part2/semisynth/sweep_rows.csv')}: 1 / min p_crt - 1 (p = (1 + #) / (1 + draws)); "
    "= settings.n_crt of outputs/codemap/codemap.json (asserted below)")
add("MethodBootDraws", n_boot, f"{rel(REPO / 'gonogo/part2/semisynth.py')} infer(n_boot={n_boot}), per half (plan rev. 11); "
    "= settings.n_boot of outputs/codemap/codemap.json (asserted below)")
add("MethodBootDrawsReal", f"{n_boot_real:,}", f"{rel(REPO / 'gonogo/phase05/gamma_b.py')} N_BOOT; = n_boot_finite max in "
    f"{rel(gamma_path)} (Phase 0.5 percentile intervals and v_n)")

# ---------------------------------------------------------------- margin
pooled = gamma["pooled"]
assert pooled["N"] == len(rotation) == len(gamma["withheld"]) and not gamma["dropped"], "withheld codes != rotation set"
assert sorted(gamma["withheld"]) == rotation
z1 = (pooled["Gamma2"] - pooled["mu"]) / (pooled["tau"] if pooled["tau"] > 0 else pooled["se_mu"])
assert pooled["Gamma2_rule"].startswith(f"mu + {z1:.3f}"), pooled["Gamma2_rule"]
add("MethodZOneSided", f"{z1:.3f}", f"{rel(gamma_path)} pooled: (Gamma2 - mu) / {'tau' if pooled['tau'] > 0 else 'SE(mu)'}; "
    f"Gamma2_rule '{pooled['Gamma2_rule']}'")
level1 = NormalDist().cdf(z1)
add("MethodMarginLevel", f"{100 * level1:.0f}", "normal one-sided level of \\MethodZOneSided")
add("MethodMarginErr", f"{100 * (1 - level1):.0f}", "100 (1 - \\MethodMarginLevel / 100)")
add("MethodFalseGroundBound", f"{100 * (1 - level1) + 100 * (1 - level2) / 2:.1f}",
    "\\MethodMarginErr + \\MethodCIErrOneSided (union bound of the margin proposition)")
assert set(gamma["by_profile"]) == {"both", "admission"}

# ---------------------------------------------------------------- decision rules
(usable,) = grab(gamma_path, r"usable threshold of (\d+)", int)
gb = (REPO / "gonogo/phase05/gamma_b.py").read_text()
assert f">= {usable} positive controls clear and no C1 control clears" in gb
assert 'r["lw"]["ci95"][0] > pooled["Gamma2"]' in gb, "grounded rule is not 'lower bound > Gamma2'"
add("MethodUsableMinPositive", usable, f"{rel(gamma_path)} decision ('usable threshold of {usable}'); gonogo/phase05/gamma_b.py rule 0.5c")

# ---------------------------------------------------------------- per-code map (plan rev. 21)
cm_path = OUT / "codemap" / "codemap.json"
cm = json.loads(cm_path.read_text())
cs, mg = cm["settings"], cm["margins"]
src_cm = rel(cm_path)
assert cs["frozen_sha256"] == sha and cs["state"] == "[b, m]" and cs["cond"] == "z+A" and cs["subset"] == "clean"
assert cs["primary_split"] == f"{rep['folds']['A']} vs {rep['folds']['B']}", cs["primary_split"]
assert cs["pooled_split"].startswith(f"{hal['folds']['A']} vs {hal['folds']['B']}"), cs["pooled_split"]
assert cs["n_crt"] == n_crt and cs["n_boot"] == n_boot, "map draws differ from the validated inference"
assert cs["hparams"]["b"]["hidden"] == h0["hidden"] and cs["hparams"]["b"]["seeds"] == h0["seeds"]
groups = cm["groups"]
assert sorted(groups["positive"]) == POSITIVE and sorted(groups["C1"]) == sorted(val) and sorted(groups["ambiguous"]) == sorted(amb)
assert sum(len(v) for v in groups.values()) == len(cm["results"])
# The margin the map uses: DerSimonian-Laird over the 182 rotation codes with the bias-corrected variance
exc_path = OUT / "fm" / "excess" / "excess.json"
gm = json.loads(exc_path.read_text())["margins"]["b3"]["all"]["var"]
assert gm["N"] == len(rotation) and not gm["dropped"] and abs(gm["Gamma2"] - mg["Gamma2"]) < 1e-12
assert gm["Gamma2_rule"].startswith(f"mu + {z1:.3f}")
assert abs(mg["Gamma2_boot"] - pooled["Gamma2"]) < 1e-12, "map's bootstrap margin is not the 0.5c margin"
# Class thresholds and readout draws, from the script that applied them
cm_src = (REPO / "gonogo/codemap/codemap.py").read_text()
(rc_thr,) = grab(REPO / "gonogo/codemap/codemap.py", r"if R_c < ([\d.]+):")
(q_thr,) = grab(REPO / "gonogo/codemap/codemap.py", r"if lo > G2 and q < ([\d.]+):")
(n_feat,) = grab(REPO / "gonogo/codemap/codemap.py", r"N_CRT, N_BOOT, N_BOOT_FEAT, SEED = \d+, \d+, (\d+), \d+", int)
order = [cm_src.index(s) for s in ("if R_c <", "if lo > G2 and q <", "if hi < eps2:")]
assert order == sorted(order), "class order differs: not identifiable, grounded, ungrounded, inconclusive"
assert abs(mg["eps2"] - max(mg["eps_min"], mg["Gamma2"])) < 1e-12 and abs(mg["eps_min"] - min(mg["eps_k"].values())) < 1e-12
for k, d in cs["delta"].items():          # eps_k^2 = (delta_k / sd_k)^2 / Sigma_kk
    assert abs(mg["eps_k"][k] - (d / mg["sd_k"][k]) ** 2 / mg["Sigma_kk"][k]) < 1e-9
add("MethodMapCodes", len(cm["results"]), f"{src_cm} results (codes of the per-code map)")
add("MethodLiteratureCount", len(groups["literature (R)"]),
    f"{src_cm} groups['literature (R)'] ({', '.join(groups['literature (R)'])}; in the frozen R set)")
assert sorted(groups["other cardiac"]) == ["I82", "I87"]           # = \DataVenousCount (Data appendix)
assert all(c in frozen["R"] for c in groups["literature (R)"])
add("MethodRcThreshold", rc_thr, f"{rel(REPO / 'gonogo/codemap/codemap.py')} classify() ('if R_c < {rc_thr}')")
add("MethodBHLevel", q_thr, f"{rel(REPO / 'gonogo/codemap/codemap.py')} classify() ('q < {q_thr}')")
add("MethodDeltaHR", f"{cs['delta']['hr']:g}", f"{src_cm} settings.delta.hr (bpm)")
add("MethodDeltaQRS", f"{cs['delta']['qrs_width']:g}", f"{src_cm} settings.delta.qrs_width (ms, b's slope-threshold proxy)")
add("MethodClinicalMargin", f"{mg['eps2']:.3f}", f"{src_cm} margins.eps2 = max(min_k eps_k^2, Gamma2); set by "
    f"{min(mg['eps_k'], key=mg['eps_k'].get)} (eps_k: " + ", ".join(f"{k} {v:.3f}" for k, v in mg["eps_k"].items()) + ")")
add("MethodReadoutDraws", f"{n_feat:,}", f"{rel(REPO / 'gonogo/codemap/codemap.py')} N_BOOT_FEAT (per-feature readout)")
# Per-feature bound implied by an upper bound below eps^2: theta_k^2 <= Sigma_kk psi^2 (Cauchy-Schwarz in M, Delta in
# stable-pair units), so |theta_k| < sqrt(Sigma_kk eps^2) stable-pair SDs. Sigma is the Ledoit-Wolf covariance of the
# standardized changes, whose diagonal is 1 (target mu I with mu = tr(S) / p = 1); checked on the recorded features.
assert all(abs(v - 1) < 1e-9 for v in mg["Sigma_kk"].values()), mg["Sigma_kk"]
bound = float(np.sqrt(max(mg["Sigma_kk"].values()) * mg["eps2"]))
add("MethodFeatureBound", f"{bound:.2f}", f"sqrt(Sigma_kk eps2) from {src_cm} margins.Sigma_kk (= 1) and margins.eps2 "
    f"({bound:.4f}; stable-pair SDs of any feature's change)")
add("MethodOtherGroups", frozen["rule"]["rotation"]["groups"] - 1,
    f"{src_fz} rule.rotation.groups - 1 (groups conditioned on when one is withheld)")
rd_path = OUT / "codemap" / "reading.json"
per_code = json.loads(rd_path.read_text())["lead_groups"]["per_code"]
feats = {tuple(v.keys()) for v in per_code.values()}
assert len(feats) == 1 and sorted(per_code) == sorted(cm["results"]), "readout features differ across codes"
(feats,) = feats
assert "pr (m)" in feats
add("MethodReadoutFeatures", len(feats), f"{rel(rd_path)} lead_groups.per_code[code] keys (the BH family of the "
    f"per-code readout, PR included: {', '.join(feats)})")

# ---------------------------------------------------------------- write the numbers file
NUMBERS.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "% =============================================================================",
    "% Numbers of the Method section (sections/04_method.tex), of tables/method_roles.tex and of the pseudo-code in",
    "% appendix/validation_details.tex.",
    "% GENERATED by paper/scripts/make_method_numbers.py from aggregate outputs, run hyperparameters and code defaults;",
    "% do not edit.",
    f"% Frozen label sets: outputs/phase05/freeze/label_sets.json, SHA-256 {sha}.",
    "% \\TODO marks a number no output holds (see the source comment).",
    "% =============================================================================",
    "\\providecommand{\\TODO}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}",
    "",
]
w = max(len(n) for n, _, _ in macros)
for name, value, source in macros:
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}" + " " * (w - len(name) + 1) + f"% {source}")
NUMBERS.write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- write the table
table = r"""% GENERATED by paper/scripts/make_method_numbers.py from outputs/phase05/freeze/label_sets.json,
% outputs/phase05/9_3e_b/gamma.json, outputs/codemap/codemap.json and the fold records of
% outputs/phase05/{4b_rev8,10_0.5a_b}; do not edit.
% Counts are \Data* macros (numbers/data_numbers.tex) and \Method* macros (numbers/method_numbers.tex).
% The code-set column is l (natural width, about 64pt for "Validation controls" at \small), so no set name hyphenates;
% the table is about 226pt wide against a 241pt column (widths read from the 2026-12-23 Overleaf build).
\begin{table}[t]
\caption{Code sets, their roles and the folds of their split-half statistic. $\mathcal{A}$: the no-route codes of
$\mathcal{C}_0$ outside the validation subset. Positive controls are used twice: to choose the representation on the
selection folds, then in the per-code map on folds the choice did not use. Benjamini--Hochberg control is applied
within each set of the map.}
\label{tab:method-roles}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrp{0.34\columnwidth}l@{}}
\toprule
Code set & $n$ & Role & Folds \\
\midrule
Positive controls & \MethodPositiveCount & choose the representation & \MethodSelectFoldsA{} / \MethodSelectFoldsB \\
No-route codes $\mathcal{A}$ & \DataAnchorRotated & conditioned on for every tested code; withheld in \DataAnchorGroups{} groups to estimate $\hat\Gamma^2$ & \MethodHalfFoldsA{} / \MethodHalfFoldsB \\
\midrule
\multicolumn{4}{@{}l}{\emph{Per-code map}} \\
Positive controls & \MethodPositiveCount & detection & \MethodReportFoldsA{} / \MethodReportFoldsB \\
Validation controls & \DataValidationCount & false grounding; never conditioned on & \MethodReportFoldsA{} / \MethodReportFoldsB \\
Ambiguous codes & \DataAmbiguousCount & tested & \MethodReportFoldsA{} / \MethodReportFoldsB \\
Venous codes & \DataVenousCount & tested & \MethodReportFoldsA{} / \MethodReportFoldsB \\
AI-ECG codes & \MethodLiteratureCount & tested & \MethodReportFoldsA{} / \MethodReportFoldsB \\
\bottomrule
\end{tabular}
\end{table}
"""
TABLE.parent.mkdir(parents=True, exist_ok=True)
TABLE.write_text(table)

# ---------------------------------------------------------------- report
print(f"frozen label_sets.json SHA-256 OK ({sha[:12]}...)")
print(f"wrote {rel(NUMBERS)} ({len(macros)} macros, {len(missing)} placeholders) and {rel(TABLE)}")
print(f"noise floor: {n_floor:,} stable pairs, {diag['dims']} dims; tested: {len(pos)} positive, {len(amb)} ambiguous, "
      f"{len(val)} validation; withheld {pooled['N']} in {len(frozen['rotation_groups'])} groups")
for name, value, source in macros:
    print(f"  \\{name:<26} {value:<44} {source}")
if missing:
    print("\nPLACEHOLDERS (no output holds these numbers):")
    for name, what in missing:
        print(f"  \\{name:<26} {what}")
sys.exit(0)
