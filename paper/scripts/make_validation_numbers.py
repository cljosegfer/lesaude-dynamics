"""
Numbers and Table of the Validation Section
===========================================
Writes paper/numbers/validation_numbers.tex (one \\newcommand per number of sections/05_validation.tex, of the
Section 5 part of appendix/validation_details.tex and of the caption of figures/fig_validation_sweep.pdf, each with its
source) and paper/tables/validation_calibration.tex (coverage of the bias-corrected interval against the percentile
bootstrap, and the size of the conditional randomization test), written with those macros, and
paper/tables/validation_paired.tex (Appendix D.3: the paired differences of the semi-synthetic test with their draw
counts).

Every number is read from an aggregate output, from the analysis plan, or from a constant of the code that produced
the outputs; nothing is estimated. Beyond parsing, the script only counts, takes minima, maxima and means of stored
per-code values, and rounds. The frozen file is checked against its recorded SHA-256 and only read. Results the
section needs but no output holds are written as visible \\TODO placeholders and listed on stdout.

  outputs/part2/latent/validate_rev11.json        coverage at theta = 0 and at every effect scale (latent environment)
  outputs/part2/latent/calibration_b.json         latent environment calibrated to b (dimension, patient share, ...)
  outputs/part2/semisynth/crt_validation.json     size of the CRT on codes without an effect (real pairs)
  outputs/part2/semisynth/sweep.md / sweep_rows.csv  semi-synthetic sweep of our estimator and the oracle (test reading)
  outputs/part2/semisynth/decompose.json          input-variant decomposition at gamma_mix = 1
  outputs/part2/compare/compare.json              every method at the oracle F1 threshold, draw-bootstrap CIs, the
                                                  rev. 19 band of real codes (latent and b)
  outputs/part2/compare/driver_delta_p.json       real codes and the semi-synthetic driver on the Delta-p scale
  outputs/part2/compare/driver_delta_p.csv        per-code direction (avoids / seeks the context)
  outputs/part2/latent_sweep/summary.json         latent sweep: our estimator's test reading (lower bound > margin)
  outputs/part2/baseline1/pilot.json              baselines' epoch count
  outputs/part2/paired/paired.json                paired comparison by draw, our estimator vs. each baseline
  gonogo/part2/{latent,semisynth,baseline1,baseline2}.py   generator and baseline constants
  outputs/phase05/9_3e_b/gamma.json               the pre-specified usability check (percentile bootstrap), profile margins
  outputs/phase05/9_3e_b/margin_sensitivity.json  permuted-label check of the bootstrap, calibrated readings
  outputs/codemap/codemap.json                    the per-code map: margin, validation controls on quarters and halves
  outputs/phase05/freeze/label_sets.json          validation controls and their recording profiles (SHA-256 checked)
  gonogo/go_no_go_plan.md                         dates of the timeline; the rescaled band; the driver's onset share

Usage (from the repository root, with the project env): python -I paper/scripts/make_validation_numbers.py
"""

import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs"
P2 = OUT / "part2"
P05 = OUT / "phase05"
PAPER = REPO / "paper"
NUMBERS = PAPER / "numbers" / "validation_numbers.tex"
TABLE = PAPER / "tables" / "validation_calibration.tex"
PLAN = REPO / "gonogo" / "go_no_go_plan.md"

FROZEN = P05 / "freeze" / "label_sets.json"
FROZEN_SHA = P05 / "freeze" / "label_sets.sha256"

macros = []        # (name, value, source)
missing = []       # (name, what)


def rel(p):
    return str(Path(p).relative_to(REPO))


def add(name, value, source):
    assert re.fullmatch(r"Validation[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in {m[0] for m in macros}, f"duplicate macro {name}"
    macros.append((name, str(value), source))


def todo(name, what, source):
    add(name, f"\\TODO{{{what}}}", f"PLACEHOLDER: {source}")
    missing.append((name, what))


def grab(text, pattern, label):
    m = re.search(pattern, text)
    assert m, f"pattern not found in {label}: {pattern}"
    return m.groups()


def num(x, d):
    """Fixed decimals; a negative value gets a math minus."""
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def thousands(n):
    return f"{int(n):,}"


def iso(day_month_year):
    """'10 Nov 2026' -> '2026-11-10' (the format of \\DataAnchorFrozenDate)."""
    return datetime.strptime(day_month_year, "%d %b %Y").strftime("%Y-%m-%d")


def load(p):
    return json.loads(Path(p).read_text())


plan = PLAN.read_text()
src_plan = rel(PLAN)

# ---------------------------------------------------------------- frozen sets (checked, read only)
sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
assert sha == FROZEN_SHA.read_text().split()[0], "frozen label_sets.json does not match its recorded SHA-256"
frozen = load(FROZEN)
src_fz = f"{rel(FROZEN)} (SHA-256 {sha[:8]})"

# ================================================================ 1. calibration
vpath = P2 / "latent" / "validate_rev11.json"
v = load(vpath)
src_v = rel(vpath)
s0 = v["summary"]["0 (U codes)"]
add("ValidationCovDraws", v["draws"], f"{src_v} draws")
add("ValidationCovCodesNull", s0["n"], f"{src_v} summary['0 (U codes)'].n (codes without an effect)")
add("ValidationCovNull", num(s0["coverage"], 3), f"{src_v} summary['0 (U codes)'].coverage (bias-corrected interval)")
add("ValidationCovNullPerc", num(s0["coverage_percentile"], 3),
    f"{src_v} summary['0 (U codes)'].coverage_percentile")
scales = {"Half": "0.5\u00d7 (G codes)", "One": "1.0\u00d7 (G codes)", "Two": "2.0\u00d7 (G codes)",
          "Four": "4.0\u00d7 (G codes)"}
n_eff = {v["summary"][k]["n"] for k in scales.values()}
assert len(n_eff) == 1
add("ValidationCovCodesEffect", n_eff.pop(), f"{src_v} summary[<scale> (G codes)].n (each scale)")
for tag, key in scales.items():
    add(f"ValidationCov{tag}", num(v["summary"][key]["coverage"], 3), f"{src_v} summary['{key}'].coverage")
    add(f"ValidationCov{tag}Perc", num(v["summary"][key]["coverage_percentile"], 3),
        f"{src_v} summary['{key}'].coverage_percentile")
cov_eff = [v["summary"][k]["coverage"] for k in scales.values()]
add("ValidationCovEffectMin", num(min(cov_eff), 3), f"{src_v} min of summary[<scale> (G codes)].coverage")
add("ValidationCovEffectMax", num(max(cov_eff), 3), f"{src_v} max of summary[<scale> (G codes)].coverage")
(stop,) = grab(v["verdict"], r"\u2265 (0\.\d+)", f"{src_v} verdict")
add("ValidationCovStop", stop, f"{src_v} verdict (pre-specified stop: coverage at theta = 0 below this; plan rev. 11)")
qu = v["Q_over_df_permuted_labels"]["U"]
add("ValidationCovQdf", num(qu["Q_over_df"], 2), f"{src_v} Q_over_df_permuted_labels.U.Q_over_df (new variance)")
add("ValidationCovZsd", num(qu["z_sd"], 2), f"{src_v} Q_over_df_permuted_labels.U.z_sd")

cpath = P2 / "semisynth" / "crt_validation.json"
c = load(cpath)
src_c = rel(cpath)
add("ValidationCRTDrawSets", c["draws"], f"{src_c} draws")
add("ValidationCRTCodes", c["codes_per_estimator"], f"{src_c} codes_per_estimator (codes without an effect)")
(lvl,) = grab((P2 / "semisynth" / "crt_validation.md").read_text(), r"rejection at p < (0\.\d+)",
              "outputs/part2/semisynth/crt_validation.md")
add("ValidationCRTLevel", lvl, "outputs/part2/semisynth/crt_validation.md ('rejection at p < 0.05')")
for tag, est in (("", "part1"), ("Oracle", "oracle")):
    e = c["summary"][est]
    assert e["n"] == c["codes_per_estimator"]
    add(f"ValidationCRTRej{tag}", e["crt"]["rejections"], f"{src_c} summary.{est}.crt.rejections")
    add(f"ValidationCRTRate{tag}", num(e["crt"]["rate"], 3), f"{src_c} summary.{est}.crt.rate")
    add(f"ValidationCRTLo{tag}", num(e["crt"]["cp95"][0], 3), f"{src_c} summary.{est}.crt.cp95[0] (Clopper-Pearson)")
    add(f"ValidationCRTHi{tag}", num(e["crt"]["cp95"][1], 3), f"{src_c} summary.{est}.crt.cp95[1]")
    add(f"ValidationCRTKS{tag}", num(e["crt_p_uniform_ks"], 2),
        f"{src_c} summary.{est}.crt_p_uniform_ks (KS test of the CRT p-values against U(0, 1))")

# ================================================================ 2. latent environment
lpath = P2 / "latent" / "calibration_b.json"
cal = load(lpath)
src_l = rel(lpath)
add("ValidationLatentDims", cal["dim"], f"{src_l} dim")
add("ValidationLatentPatientShare", num(cal["patient_share_b"], 2), f"{src_l} patient_share_b")
add("ValidationLatentRSq", num(cal["r2_change_from_state"], 2), f"{src_l} r2_change_from_state")
add("ValidationLatentStable", num(cal["stable_fraction"], 2), f"{src_l} stable_fraction")
add("ValidationLatentQ", num(cal["q_ed_only_t1"], 2), f"{src_l} q_ed_only_t1 (ED-only next stay on stable pairs)")
assert cal["n_stable_pairs"] == 35009
lat_py = (REPO / "gonogo/part2/latent.py").read_text()
ka, kf = grab(lat_py, r"KAPPA_ADM, KAPPA_ED = ([\d.]+), [\d.]+ \* ([\d.]+)", "gonogo/part2/latent.py")
add("ValidationKappaAdm", ka, "gonogo/part2/latent.py KAPPA_ADM (recording probability at an admission)")
add("ValidationKappaEDFactor", kf, "gonogo/part2/latent.py KAPPA_ED = KAPPA_ADM x this factor (ED-only next stay)")
(alpha,) = grab(lat_py, r"\nALPHA = ([\d.]+)", "gonogo/part2/latent.py")
add("ValidationRiskAlpha", alpha, "gonogo/part2/latent.py ALPHA (risk-profile strength; also semisynth.py weights)")
counts = [int(x) for x in grab(lat_py, r'COUNTS = \{"I47": (\d+), "I48": (\d+), "I49": (\d+), "one-feature": (\d+), '
                                       r'"two-feature": (\d+), "diffuse": (\d+)\}', "gonogo/part2/latent.py")]
add("ValidationOnsetMin", min(counts), "gonogo/part2/latent.py COUNTS (recorded onsets per injected code; min)")
add("ValidationOnsetMax", max(counts), "gonogo/part2/latent.py COUNTS (max)")
add("ValidationVectorCount", len(counts), "gonogo/part2/latent.py COUNTS (I47, I48, I49, one-feature, two-feature, "
    "diffuse)")
sw_py = (REPO / "gonogo/part2/latent_sweep.py").read_text()
(g_grid,) = grab(sw_py, r"\nGAMMAS = \(([^)]*)\)", "gonogo/part2/latent_sweep.py")
gam = [float(x) for x in g_grid.split(",")]
fmt = lambda xs: ", ".join(f"{x:g}" for x in xs[:-1]) + f" and {xs[-1]:g}"   # noqa: E731
add("ValidationGammaGrid", fmt(gam), "gonogo/part2/latent_sweep.py GAMMAS")
add("ValidationGammaMax", f"{max(gam):g}", "gonogo/part2/latent_sweep.py max(GAMMAS)")

cmp_path = P2 / "compare" / "compare.json"
cm = load(cmp_path)
src_cm = rel(cmp_path)
lat = cm["latent"]
draws = {lat[m][g]["draws"] for m in lat for g in lat[m]}
assert draws == {8}
add("ValidationLatentDraws", draws.pop(), f"{src_cm} latent.<method>.<gamma>.draws")
(per_draw,) = grab((P2 / "latent_sweep" / "summary.md").read_text(), r"8 draws x \((6 G \+ 6 U \+ 6 UC \+ 3 GC)\)",
                   "outputs/part2/latent_sweep/summary.md")
add("ValidationCodesPerKind", 6, f"outputs/part2/latent_sweep/summary.md ('{per_draw}' per draw and gamma) and "
    "outputs/part2/semisynth/sweep.md (6 G + 6 U + 6 UC per gamma_mix)")
add("ValidationCodesGC", 3, "outputs/part2/latent_sweep/summary.md and outputs/part2/semisynth/sweep.md (3 GC)")

# ================================================================ 3. semi-synthetic test
ss_md = (P2 / "semisynth" / "sweep.md").read_text()
ss_py = (REPO / "gonogo/part2/semisynth.py").read_text()
(gm_grid,) = grab(ss_py, r"\nGAMMAS = \(([^)]*)\)", "gonogo/part2/semisynth.py")
gmix = [float(x) for x in gm_grid.split(",")]
add("ValidationGammaMixGrid", ", ".join(f"{x:g}" for x in gmix),   # a set in Appendix D.3: commas only (task 16)
    "gonogo/part2/semisynth.py GAMMAS (gamma_mix)")
(dor,) = grab(ss_py, r"\nDRIVER_OR = ([\d.]+)", "gonogo/part2/semisynth.py")
add("ValidationDriverOR", f"{float(dor):g}", "gonogo/part2/semisynth.py DRIVER_OR (onset weight at an ED-only next "
    "stay against 1 otherwise)")
sh_drv, sh_pool = grab(plan, r"(\d+)% of the driver's onsets fall at an ED-only next stay, against (\d+)% of the pool",
                       src_plan)
add("ValidationDriverShare", sh_drv, f"{src_plan} rev. 12 result 3 (share of the driver's onsets at an ED-only next "
    "stay, %)")
add("ValidationDriverPoolShare", sh_pool, f"{src_plan} rev. 12 result 3 (share of the pool, %)")
(n_draw_ss,) = grab(ss_md, r"sweep at 1\.0x, revision 12 \(Part 1 estimator and oracle only\): (\d+) draws",
                    "outputs/part2/semisynth/sweep.md")
add("ValidationSemiDraws", n_draw_ss, "outputs/part2/semisynth/sweep.md (draws)")
(g2_ss,) = grab(ss_md, r"lower bound > \u0393\u0302\u00b2 = ([\d.]+)", "outputs/part2/semisynth/sweep.md")
gpath = P05 / "9_3e_b" / "gamma.json"
gj = load(gpath)
src_g = rel(gpath)
assert f"{gj['pooled']['Gamma2']:.4f}" == g2_ss, "semi-synthetic margin is not the pooled percentile margin"
add("ValidationMarginBoot", num(gj["pooled"]["Gamma2"], 4), f"{src_g} pooled.Gamma2 (percentile-bootstrap margin; "
    "= the margin of outputs/part2/semisynth/sweep.md and of the latent sweep)")

# sweep rows: our estimator's test reading (lower bound above the margin), per kind and gamma_mix
rows = list(csv.DictReader((P2 / "semisynth" / "sweep_rows.csv").open()))
g2b = gj["pooled"]["Gamma2"]


def above(est, kind, gmx=None):
    r = [x for x in rows if x["estimator"] == est and x["kind"] == kind
         and (gmx is None or float(x["gamma_mix"]) == gmx)]
    return sum(float(x["lo"]) > g2b for x in r), len(r)


uc_counts = [above("part1", "UC", g) for g in gmix]
assert {n for _, n in uc_counts} == {48}
add("ValidationSemiUCCodes", 48, "outputs/part2/semisynth/sweep_rows.csv (UC rows per estimator and gamma_mix)")
add("ValidationSemiTestUCMax", max(k for k, _ in uc_counts), "outputs/part2/semisynth/sweep_rows.csv part1 UC: max "
    "over gamma_mix of #(lo > Gamma2_boot) (= sweep.md lo_gt_Gamma)")
k1, _ = above("part1", "UC", 1.0)
add("ValidationSemiTestUCOne", k1, "outputs/part2/semisynth/sweep_rows.csv part1 UC at gamma_mix 1: #(lo > Gamma2_boot)")
kg, ng = above("part1", "G")
add("ValidationSemiGDetect", num(kg / ng, 2), f"outputs/part2/semisynth/sweep_rows.csv part1 G: share with lo > "
    f"Gamma2_boot ({kg}/{ng}; = sweep.md 0.833)")
kgc, ngc = above("part1", "GC", 1.0)
add("ValidationSemiGCDetect", num(kgc / ngc, 2), f"outputs/part2/semisynth/sweep_rows.csv part1 GC at gamma_mix 1: "
    f"share with lo > Gamma2_boot ({kgc}/{ngc})")

# F1-threshold reading of every method on b (compare.json, draw-bootstrap CIs)
b = cm["b"]
METH = {"BOne": "baseline1_adamw", "BTwo": "baseline2", "Ours": "part1", "Oracle": "oracle"}
for tag, m in METH.items():
    for gtag, g in (("", "1.0"), ("Zero", "0.0")):
        add(f"ValidationSemiUC{tag}{gtag}", num(b[m][g]["UC"], 2), f"{src_cm} b.{m}.{g}.UC (share above the oracle "
            "F1 threshold)")
    add(f"ValidationSemiUC{tag}Lo", num(b[m]["1.0"]["UC_ci"][0], 2), f"{src_cm} b.{m}.1.0.UC_ci[0] (draw bootstrap)")
    add(f"ValidationSemiUC{tag}Hi", num(b[m]["1.0"]["UC_ci"][1], 2), f"{src_cm} b.{m}.1.0.UC_ci[1]")
    add(f"ValidationBias{tag}", num(b[m]["1.0"]["GC_bias"], 2), f"{src_cm} b.{m}.1.0.GC_bias (median "
        "sqrt(max(T, 0) / psi2_true))")
    add(f"ValidationBias{tag}Zero", num(b[m]["0.0"]["GC_bias"], 2), f"{src_cm} b.{m}.0.0.GC_bias")
add("ValidationSemiAUROCBOne", num(b["baseline1_adamw"]["1.0"]["AUROC"], 2), f"{src_cm} b.baseline1_adamw.1.0.AUROC")
add("ValidationSemiAUROCBTwo", num(b["baseline2"]["1.0"]["AUROC"], 2), f"{src_cm} b.baseline2.1.0.AUROC")
assert "Baseline 2 = decoupled AdamW" in (P2 / "compare" / "table.md").read_text()
# baseline 1 with its pre-declared optimizer (Adam): Appendix D.3 only
adam = b["baseline1"]["1.0"]["UC"]
(adam_plan,) = grab(plan, r"Baseline 1 keeps its pre-declared optimizer \(Adam\) for C2;\*\* its C2 entry stays (0\.\d+)", "plan rev. 17")
assert f"{adam:.3f}" == adam_plan, (adam, adam_plan)
assert adam > b["baseline1_adamw"]["1.0"]["UC"], "the AdamW run is no longer the more favorable one for baseline 1"
add("ValidationAppBOneAdamUC", num(adam, 2), f"{src_cm} b.baseline1.1.0.UC (baseline 1 with Adam, its pre-declared "
    f"optimizer; = plan rev. 17 item 3, {adam_plan})")

# baseline settings
b1_py = (REPO / "gonogo/part2/baseline1.py").read_text()
lr, wd, batch = grab(b1_py, r"\nLR, WD, BATCH = ([\de.-]+), ([\de.-]+), (\d+)", "gonogo/part2/baseline1.py")
(nflip,) = grab(b1_py, r"\nN_FLIP = (\d+)", "gonogo/part2/baseline1.py")
(kc,) = grab((REPO / "gonogo/part2/baseline2.py").read_text(), r"\nK_CENTER = (\d+)", "gonogo/part2/baseline2.py")
ep = load(P2 / "baseline1" / "pilot.json")["best_epoch"]
assert "12 epochs" in (P2 / "baseline2_adamw" / "summary.md").read_text() and ep == 12
expo = lambda s: f"$10^{{{round(math.log10(float(s)))}}}$"   # noqa: E731
assert float(lr) == 1e-3 and float(wd) == 1e-4
add("ValidationBaselineLR", expo(lr), "gonogo/part2/baseline1.py LR (also baseline 2)")
add("ValidationBaselineWD", expo(wd), "gonogo/part2/baseline1.py WD (decoupled under AdamW, plan rev. 17)")
add("ValidationBaselineBatch", thousands(batch), "gonogo/part2/baseline1.py BATCH")
add("ValidationBaselineEpochs", ep, "outputs/part2/baseline1/pilot.json best_epoch (fixed for both baselines)")
add("ValidationBaselineSeeds", 3, f"{src_cm} latent/b fits = 3 x draws (24 per gamma); baseline2_adamw/summary.md "
    "'3 seeds'")
assert {cm["b"][m][g]["fits"] for m in ("baseline1_adamw", "baseline2") for g in ("0.0", "1.0")} == {24}
pw, dw = grab(" ".join(b1_py.split()), r"Linear\(action -> (\d+)\).*?Linear\(state \+ \d+ -> (\d+)\)",
              "gonogo/part2/baseline1.py docstring")
add("ValidationProjWidth", pw, "gonogo/part2/baseline1.py docstring (Proj_omega: Linear(action -> 64), two more layers of 64)")
add("ValidationDynWidth", dw, "gonogo/part2/baseline1.py docstring (Dyn_phi: Linear(state + 64 -> 256), residual block 256)")
cm_py = (REPO / "gonogo/part2/compare_methods.py").read_text()
(nb,) = grab(cm_py, r"def boot_ci\(per_draw, n_boot=(\d+)", "gonogo/part2/compare_methods.py")
add("ValidationBootResamples", thousands(nb), "gonogo/part2/compare_methods.py boot_ci(n_boot) (draw bootstrap of the "
    "per-draw shares)")
(cr,) = grab(cm_py, r"a fit is invalid if \|\|\u03b8_f\|\| < ([\de.-]+) \|\|\u03b8_g\|\|", "gonogo/part2/compare_methods.py")
add("ValidationCollapseRatio", expo(cr), "gonogo/part2/compare_methods.py docstring (rev. 17 collapse criterion)")
assert set(cm["invalid_fit_counts"][k][g].split("/")[0] for k in cm["invalid_fit_counts"]
           for g in cm["invalid_fit_counts"][k]) == {"0"}, "invalid fits present"
add("ValidationFlipPairs", thousands(nflip), "gonogo/part2/baseline1.py N_FLIP (pairs of the flip readout)")
add("ValidationCenterK", kc, "gonogo/part2/baseline2.py K_CENTER (actions averaged in the centering term)")

# input-variant decomposition at gamma_mix = 1
dpath = P2 / "semisynth" / "decompose.json"
dj = load(dpath)
src_d = rel(dpath)
drow = {(r["gamma_mix"], r["variant"]): r for r in dj["table"]}
nv = drow[(1.0, "naive")]
add("ValidationDecompNaive", num(nv["UC_crt_p_lt_05"], 2), f"{src_d} gamma_mix 1, naive (b_t only): UC CRT p < 0.05")
add("ValidationDecompZ", num(drow[(1.0, "z-s")]["UC_crt_p_lt_05"], 2), f"{src_d} gamma_mix 1, z-s: UC CRT p < 0.05")
assert drow[(1.0, "z-s")]["UC_crt_p_lt_05"] == drow[(1.0, "part1")]["UC_crt_p_lt_05"] \
    == drow[(1.0, "oracle")]["UC_crt_p_lt_05"], "z-s, z-s + A and the oracle are no longer equal"
olo, ohi = (float(x) for x in grab(drow[(1.0, "oracle")]["UC_crt_cp95"], r"\[([\d.]+), ([\d.]+)\]", src_d))
add("ValidationDecompOracleLo", num(olo, 3), f"{src_d} gamma_mix 1, oracle: UC_crt_cp95[0] (Clopper-Pearson, as stored)")
add("ValidationDecompOracleHi", num(ohi, 3), f"{src_d} gamma_mix 1, oracle: UC_crt_cp95[1]")
orc = [x for x in rows if x["estimator"] == "oracle" and x["kind"] == "UC" and float(x["gamma_mix"]) == 1.0]
orate = sum(float(x["p_crt"]) < 0.05 for x in orc) / len(orc)
assert f"{orate:.3f}" == "0.062", orate                               # = outputs/part2/semisynth/sweep.md
add("ValidationSweepOracleCRT", num(orate, 2), "outputs/part2/semisynth/sweep_rows.csv oracle UC at gamma_mix 1: share "
    "with p_crt < 0.05 (= sweep.md crt_p_lt_05 0.062; the sweep's own noise draws)")

# latent sweep, F1-threshold reading (figure) and our test's reading
for tag, m in METH.items():
    for gtag, g in (("Zero", "0.0"), ("One", "1.0"), ("Two", "2.0"), ("Four", "4.0")):
        add(f"ValidationLatUC{tag}{gtag}", num(lat[m][g]["UC"], 2), f"{src_cm} latent.{m}.{g}.UC")
lsum = load(P2 / "latent_sweep" / "summary.json")
lrow = {(r["method"], r["gamma"]): r for r in lsum["table"]}
assert abs(lsum["Gamma2"] - g2b) < 5e-5, "latent sweep margin is not the pooled percentile margin"
add("ValidationLatTestFour", num(lrow[("part1", 4.0)]["UC_lo_gt_Gamma"], 2),
    "outputs/part2/latent_sweep/summary.json table part1 gamma 4 UC_lo_gt_Gamma")
low = max(lrow[("part1", g)]["UC_lo_gt_Gamma"] for g in gam if g <= 1.0)
assert low == 0
add("ValidationLatTestLowMax", num(low, 0), "outputs/part2/latent_sweep/summary.json part1 UC_lo_gt_Gamma, max over "
    "gamma <= 1")

# rev. 19 band of the real codes and the semi-synthetic driver
bd = cm["band_rev19_dp"]
dpj = load(P2 / "compare" / "driver_delta_p.json")
assert abs(dpj["summary"]["gamma_eq_adj"]["median"] - bd["median"]) < 1e-12
add("ValidationBandCodes", bd["n"], f"{src_cm} band_rev19_dp.n (5 positive controls, 9 ambiguous codes, 11 "
    "validation controls)")
add("ValidationBandMedian", num(bd["median"], 2), f"{src_cm} band_rev19_dp.median (latent gamma with the same "
    "adjusted |Delta p|)")
add("ValidationBandQOne", num(bd["q1"], 2), f"{src_cm} band_rev19_dp.q1")
add("ValidationBandQThree", num(bd["q3"], 2), f"{src_cm} band_rev19_dp.q3")
add("ValidationBandMin", num(bd["min"], 2), f"{src_cm} band_rev19_dp.min")
add("ValidationBandMax", num(bd["max"], 2), f"{src_cm} band_rev19_dp.max")
add("ValidationDriverGamma", num(bd["semi"], 2), f"{src_cm} band_rev19_dp.semi (= driver_delta_p.json "
    "semisynthetic_driver.gamma_eq)")
add("ValidationDriverDp", num(dpj["semisynthetic_driver"]["dp"], 2), "outputs/part2/compare/driver_delta_p.json "
    "semisynthetic_driver.dp")
dirs = [r["direction"] for r in csv.DictReader((P2 / "compare" / "driver_delta_p.csv").open())]
assert len(dirs) == bd["n"]
base = [float(r["base_rate_ED"]) for r in csv.DictReader((P2 / "compare" / "driver_delta_p.csv").open())]
add("ValidationBandBaseMin", num(min(base), 2), "outputs/part2/compare/driver_delta_p.csv base_rate_ED (min over the "
    "25 at-risk pools)")
add("ValidationBandBaseMax", num(max(base), 2), "outputs/part2/compare/driver_delta_p.csv base_rate_ED (max)")
add("ValidationBandAvoid", dirs.count("avoids"), "outputs/part2/compare/driver_delta_p.csv direction == 'avoids'")
rmed, rlo, rhi = grab(plan, r"rescaling each avoiding code's \|\u0394p\| to the latent q \(the share of its own maximum "
                            r"it reaches\) gives median (\d+\.\d+), range (\d+\.\d+)\u2013(\d+\.\d+)", src_plan)
add("ValidationBandRescaledMedian", rmed, f"{src_plan} rev. 19 sensitivity (|Delta p| rescaled to the latent base "
    "rate q; descriptive, no stored per-code values)")
add("ValidationBandRescaledMin", rlo, f"{src_plan} rev. 19 sensitivity (range, lower end)")
add("ValidationBandRescaledMax", rhi, f"{src_plan} rev. 19 sensitivity (range, upper end; = the latent ceiling of a "
    "fully avoiding code)")
assert rlo == num(bd["min"], 2)

# ================================================================ 4. validation on real codes
# the pre-specified usability check
t10 = grab(plan, r"\*\*3e on b: final result\*\* \((\d+ \w+) (\d\d:\d\d);", src_plan)
(y10,) = grab(plan, r"### Revision 10 \(\d+ \w+ (\d{4})\)", src_plan)
add("ValidationCheckDate", iso(f"{t10[0]} {y10}"), f"{src_plan} '3e on b: final result' ({t10[0]} {t10[1]}; year of "
    "rev. 10)")
tested = gj["tested"]
assert gj["n_positive_clear"] == 1 and gj["n_c1_clear"] == 0 and gj["decision"].startswith("too little power")
add("ValidationCheckClear", gj["n_positive_clear"], f"{src_g} n_positive_clear")
add("ValidationCheckIFortyEightLo", num(tested["I48"]["lw"]["ci95"][0], 2), f"{src_g} tested.I48.lw.ci95[0]")
c1 = frozen["validation_c1"]
assert sorted(c1) == sorted(load(OUT / "codemap" / "codemap.json")["groups"]["C1"])
lo_c1 = {k: tested[k]["lw"]["ci95"][0] for k in c1}
top = max(lo_c1, key=lo_c1.get)
# The plan's 3e summary ("the largest lower bound is J06's, -0.012") is contradicted by gamma.json: K21's lower bound
# (-0.0096) is larger than J06's (-0.0121). The text follows the stored output.
assert top == "K21", top
add("ValidationCheckTopLo", num(lo_c1[top], 3), f"{src_g} tested.K21.lw.ci95[0] (largest lower bound of the "
    f"validation controls; J06's is {lo_c1['J06']:.4f}, against the plan's 'J06, -0.012')")
assert tested["I48"]["folds"] == "10-14 vs 15-19" and tested["J06"]["folds"] == "0-9 vs 10-19"

# the bootstrap overstates the null variance
mpath = P05 / "9_3e_b" / "margin_sensitivity.json"
ms = load(mpath)
src_m = rel(mpath)
pq = [r["Q_over_df"] for r in ms["permutation_check"]]
pz = [r["sd_z"] for r in ms["permutation_check"]]
add("ValidationPermQdfMin", num(min(pq), 2), f"{src_m} permutation_check[].Q_over_df (min)")
add("ValidationPermQdfMax", num(max(pq), 2), f"{src_m} permutation_check[].Q_over_df (max)")
add("ValidationPermZsdMin", num(min(pz), 2), f"{src_m} permutation_check[].sd_z (min)")
add("ValidationPermZsdMax", num(max(pz), 2), f"{src_m} permutation_check[].sd_z (max)")
add("ValidationPermReplicates", len(pq), f"{src_m} permutation_check (replicates)")
(d11,) = grab(plan, r"### Revision 11 \((\d+ \w+ \d{4})\): user decisions, recorded before any semi-synthetic data",
              src_plan)
(d12,) = grab(plan, r"### Revision 12 \((\d+ \w+ \d{4})\)", src_plan)
assert d11 == d12
add("ValidationAdoptDate", iso(d11), f"{src_plan} headers of rev. 11 (bias-corrected variance, 'recorded before any "
    "semi-synthetic data') and rev. 12 (CRT); validation results the same day (validate_rev11 05:30, crt_validation)")
(d21,) = grab(plan, r"### Revision 21 \((\d+ \w+ \d{4})\): the per-code map on b, recorded before any map result",
              src_plan)
add("ValidationMapDate", iso(d21), f"{src_plan} rev. 21 header ('recorded before any map result'); the map ran the "
    "same day (outputs/codemap/codemap.json); no independent timestamp")

# calibrated readings
cv = ms["calibrated_variances"]
co = ms["calibrated_outcomes"]
add("ValidationCalFactor", num(cv["factor"], 2), f"{src_m} calibrated_variances.factor (mean permuted Q/df)")
add("ValidationCalQdf", num(cv["Q_over_df_real_calibrated"], 2), f"{src_m} calibrated_variances.Q_over_df_real_calibrated")
for est in ("DL", "PM", "REML"):
    add(f"ValidationCal{est}", num(cv["estimators"][est]["Gamma2"], 3), f"{src_m} calibrated_variances.estimators."
        f"{est}.Gamma2 (outcome: {co[est]['outcome_if_calibrated']})")
assert co["DL"]["outcome_if_calibrated"] == co["PM"]["outcome_if_calibrated"] == "usable"
assert co["REML"]["outcome_if_calibrated"] == "margin too small" and co["REML"]["C1 control"] == ["J06"]
assert co["DL"]["positive"] == co["PM"]["positive"] == co["REML"]["positive"] == ["I47", "I48"]
pc = ms["positive_calibrated"]
add("ValidationCalIFortySevenLo", num(pc["I47"]["lower_calibrated"], 3), f"{src_m} positive_calibrated.I47.lower_calibrated")
add("ValidationCalIFortyEightLo", num(pc["I48"]["lower_calibrated"], 2), f"{src_m} positive_calibrated.I48.lower_calibrated")
(j06cal,) = grab(plan, r"\*\*J06\*\* \(C1 control, calibrated lower bound ([\d.]+)\)", src_plan)
j = tested["J06"]["lw"]
assert f"{j['psi2'] - 1.959964 * (j['var'] * cv['factor']) ** 0.5:.3f}" == j06cal   # stored values, checked only
add("ValidationCalJZeroSixLo", j06cal, f"{src_plan} rev. 10 margin sensitivity (J06's calibrated lower bound; checked "
    f"against {src_g} tested.J06.lw and the factor)")

# validation controls in the map
cmj = load(OUT / "codemap" / "codemap.json")
src_cmj = "outputs/codemap/codemap.json"
G2 = cmj["margins"]["Gamma2"]
assert abs(cmj["margins"]["Gamma2_boot"] - g2b) < 1e-12
add("ValidationMargin", num(G2, 4), f"{src_cmj} margins.Gamma2 (the map's margin, corrected inference)")
R = cmj["results"]
qT = [R[k]["primary"]["T"] for k in c1]
add("ValidationMapQuartersMeanT", num(mean(qT), 3), f"{src_cmj} results.<validation control>.primary.T (mean over 11)")
add("ValidationMapQuartersAbove", sum(t > G2 for t in qT), f"{src_cmj} #(primary.T > Gamma2) over the validation "
    "controls")
n_lo = sum(R[k]["primary"]["lo"] > G2 for k in c1)
assert n_lo == 0 and all(R[k]["class"] != "grounded" for k in c1)
add("ValidationMapQuartersLoAbove", n_lo, f"{src_cmj} #(primary.lo > Gamma2) over the validation controls")
assert all(R[k]["class_pooled"] != "grounded" for k in c1)
hT = [R[k]["pooled"]["T"] for k in c1]
add("ValidationMapHalvesMeanT", num(mean(hT), 3), f"{src_cmj} results.<validation control>.pooled.T (mean over 11; halves)")
add("ValidationMapHalvesAbove", sum(t > G2 for t in hT), f"{src_cmj} #(pooled.T > Gamma2) over the validation controls "
    "(halves)")
jh = R["J06"]["pooled"]
assert jh["lo"] > G2 and jh["q"] >= 0.05 and R["J06"]["class_pooled"] == "ungrounded"
add("ValidationMapJZeroSixHalvesLo", num(jh["lo"], 4), f"{src_cmj} results.J06.pooled.lo (halves)")
add("ValidationMapJZeroSixHalvesQ", num(jh["q"], 3), f"{src_cmj} results.J06.pooled.q (BH within the validation "
    "controls)")
others_h = [k for k in c1 if k != "J06" and R[k]["pooled"]["lo"] > G2]
assert not others_h
k21 = R["K21"]["primary"]
assert 0 < k21["lo"] < G2 and k21["q"] < 0.05
add("ValidationMapKTwentyOneLo", num(k21["lo"], 4), f"{src_cmj} results.K21.primary.lo (quarters)")
add("ValidationMapKTwentyOneQ", num(k21["q"], 3), f"{src_cmj} results.K21.primary.q")
q_lo0 = [k for k in c1 if R[k]["primary"]["lo"] > 0 and R[k]["primary"]["q"] < 0.05]
assert q_lo0 == ["K21"], q_lo0

# recording-profile margins (percentile bootstrap only)
bp = gj["by_profile"]
add("ValidationProfileBoth", num(bp["both"]["Gamma2"], 4), f"{src_g} by_profile.both.Gamma2")
add("ValidationProfileBothN", bp["both"]["N"], f"{src_g} by_profile.both.N")
add("ValidationProfileAdmission", num(bp["admission"]["Gamma2"], 4), f"{src_g} by_profile.admission.Gamma2")
add("ValidationProfileAdmissionN", bp["admission"]["N"], f"{src_g} by_profile.admission.N")
assert gj["pooled"]["N"] == bp["both"]["N"] + bp["admission"]["N"] == 182
prof = [frozen["C0"][k]["profile"] for k in c1]
add("ValidationControlsAdmission", prof.count("admission"), f"{src_fz} C0.<validation control>.profile == 'admission'")

# ================================================================ placeholders
# ================================================================ paired comparison (outputs/part2/paired)
pj_path = P2 / "paired" / "paired.json"
pj = load(pj_path)
src_p = rel(pj_path)
assert pj["settings"]["difference"] == "baseline share minus Part 1 share"
assert pj["settings"]["metrics"]["effect"] == "codes with an effect (G + GC)"
PAIR = {"BOne": ("baseline1_adamw", "baseline1_adamw"), "BTwo": ("baseline2_adamw", "baseline2")}
for tag, (pk, ck) in PAIR.items():
    for gtag, g in (("Zero", "0.0"), ("One", "1.0")):
        for mtag, m in (("UC", "UC"), ("Eff", "effect")):
            x = pj["paired"][pk][g][m]
            n = x["n_draws"]
            assert n == int(n_draw_ss) and x["draws_baseline_more"] + x["draws_baseline_fewer"] + x["draws_equal"] == n
            lo, hi = x["ci95"]
            # the text: baseline flags more UC and fewer codes with an effect; every interval excludes zero
            assert (lo > 0 and x["diff_mean"] > 0) if m == "UC" else (hi < 0 and x["diff_mean"] < 0), (pk, g, m)
            if m == "UC":   # the unpaired means are the shares already in the text (compare.json)
                assert abs(x["baseline_mean"] - b[ck][g]["UC"]) < 1e-9 and abs(x["part1_mean"] - b["part1"][g]["UC"]) < 1e-9
            d = x["diff_mean"]
            name = f"ValidationPair{mtag}{tag}{gtag}"
            add(name, f"${d:+.2f}$", f"{src_p} paired.{pk}.{g}.{m}.diff_mean (baseline minus ours, "
                "mean over draws; baselines averaged over seeds first)")
            add(name + "Lo", num(lo, 2), f"{src_p} paired.{pk}.{g}.{m}.ci95[0] (draw bootstrap, 10,000 resamples)")
            add(name + "Hi", num(hi, 2), f"{src_p} paired.{pk}.{g}.{m}.ci95[1]")
            add(name + "Draws", f"{x['draws_baseline_more']}/{x['draws_baseline_fewer']}/{x['draws_equal']}",
                f"{src_p} paired.{pk}.{g}.{m}.draws_baseline_more/fewer/equal (of {n} draws)")

# ranges for the sentence of 5.3 (the eight values are in tables/validation_paired.tex)
dif = {m: [pj["paired"][pk][g][m]["diff_mean"] for pk, _ in PAIR.values() for g in ("0.0", "1.0")] for m in ("UC", "effect")}
assert all(d > 0 for d in dif["UC"]) and all(d < 0 for d in dif["effect"])
add("ValidationPairUCLow", f"${min(dif['UC']):+.2f}$", f"{src_p} min over baselines and gamma_mix of paired.*.UC.diff_mean")
add("ValidationPairUCHigh", f"${max(dif['UC']):+.2f}$", f"{src_p} max over baselines and gamma_mix of paired.*.UC.diff_mean")
add("ValidationPairEffNear", f"${max(dif['effect']):+.2f}$", f"{src_p} paired.*.effect.diff_mean closest to zero")
add("ValidationPairEffFar", f"${min(dif['effect']):+.2f}$", f"{src_p} paired.*.effect.diff_mean farthest from zero")

# ---------------------------------------------------------------- write the numbers file
NUMBERS.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "% =============================================================================",
    "% Numbers of the Validation section (sections/05_validation.tex), of tables/validation_calibration.tex, of the",
    "% Section 5 part of appendix/validation_details.tex and of the caption of figures/fig_validation_sweep.pdf.",
    "% GENERATED by paper/scripts/make_validation_numbers.py from aggregate outputs, the analysis plan and code",
    "% constants; do not edit.",
    f"% Frozen label sets: outputs/phase05/freeze/label_sets.json, SHA-256 {sha}.",
    "% \\TODO marks a result no output holds (see the source comment).",
    "% =============================================================================",
    "\\providecommand{\\TODO}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}",
    "",
]
w = max(len(n) for n, _, _ in macros)
for name, value, source in macros:
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}" + " " * (w - len(name) + 1) + f"% {source}")
NUMBERS.write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- write the table
table = r"""% GENERATED by paper/scripts/make_validation_numbers.py from outputs/part2/latent/validate_rev11.json and
% outputs/part2/semisynth/crt_validation.json; do not edit. Values are \Validation* macros (numbers/validation_numbers.tex).
% Row-group headers are short ("Coverage", "CRT size"; the caption names the settings): with "Coverage, latent
% environment" the table was 9.3pt wider than the column in the 2026-12-24 Overleaf build (raw.log).
\begin{table}[t]
\caption{Calibration where the truth is known. Top: coverage of nominal \MethodCILevel\% intervals for $\psi_c^2$ in
the latent environment, with labels recorded without error so that $\theta_c$ is known (\ValidationCovDraws{} draws;
our estimator on halves). Bottom: size of the CRT at level \ValidationCRTLevel{} on real pairs with injected labels
and no injected effect (\ValidationCRTDrawSets{} draws), with Clopper--Pearson 95\% intervals and the
Kolmogorov--Smirnov p-value of the CRT p-values against the uniform distribution. The oracle also receives the
withheld context.}
\label{tab:validation-calibration}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrl@{}}
\toprule
Coverage & Codes & Bias-corr. & Percentile \\
\midrule
No effect ($\theta_c=0$) & \ValidationCovCodesNull & \ValidationCovNull & \ValidationCovNullPerc \\
Effect, scale $0.5\times$ & \ValidationCovCodesEffect & \ValidationCovHalf & \ValidationCovHalfPerc \\
Effect, scale $1\times$ & \ValidationCovCodesEffect & \ValidationCovOne & \ValidationCovOnePerc \\
Effect, scale $2\times$ & \ValidationCovCodesEffect & \ValidationCovTwo & \ValidationCovTwoPerc \\
Effect, scale $4\times$ & \ValidationCovCodesEffect & \ValidationCovFour & \ValidationCovFourPerc \\
\midrule
CRT size & Codes & Rejected & Rate [95\% CI], KS $p$ \\
\midrule
Our estimator & \ValidationCRTCodes & \ValidationCRTRej & \ValidationCRTRate{} [\ValidationCRTLo, \ValidationCRTHi], \ValidationCRTKS \\
Oracle & \ValidationCRTCodes & \ValidationCRTRejOracle & \ValidationCRTRateOracle{} [\ValidationCRTLoOracle, \ValidationCRTHiOracle], \ValidationCRTKSOracle \\
\bottomrule
\end{tabular}
\end{table}
"""
TABLE.parent.mkdir(parents=True, exist_ok=True)
TABLE.write_text(table)

PAIRED = PAPER / "tables" / "validation_paired.tex"
rows_t = []
for mtag, mname in (("UC", "Confounded codes without an effect"), ("Eff", "Codes with an effect")):
    rows_t.append(f"\\midrule\n\\multicolumn{{4}}{{@{{}}l}}{{{mname}}} \\\\")
    for tag, bname in (("BOne", "Baseline~1"), ("BTwo", "Baseline~2")):
        for gtag, gval in (("Zero", "0"), ("One", "1")):
            n = f"\\ValidationPair{mtag}{tag}{gtag}"
            rows_t.append(f"{bname} & {gval} & {n}{{}} [{n}Lo, {n}Hi] & {n}Draws \\\\")
PAIRED.write_text(
    "% GENERATED by paper/scripts/make_validation_numbers.py from outputs/part2/paired/paired.json; do not edit.\n"
    "% Values are \\ValidationPair* macros (numbers/validation_numbers.tex). Input in appendix/validation_details.tex (D.3).\n"
    "\\begin{table}[t]\n"
    "\\caption{Paired comparison on the semi-synthetic test: the share of codes each baseline flagged minus the share our\n"
    "estimator flagged, each method at its own answer-key threshold, paired by draw (\\ValidationSemiDraws{} draws; the\n"
    "baselines averaged over their \\ValidationBaselineSeeds{} seeds first), with draw-bootstrap \\MethodCILevel\\% intervals and the\n"
    "number of draws in which the baseline flagged more, fewer or the same share. The baselines were run at\n"
    "$\\gamma_{\\mathrm{mix}}=0$ and $1$ only.}\n"
    "\\label{tab:validation-paired}\n"
    "\\small\n"
    "\\setlength{\\tabcolsep}{4pt}\n"
    "\\begin{tabular}{@{}lccc@{}}\n"
    "\\toprule\n"
    "Baseline & $\\gamma_{\\mathrm{mix}}$ & Difference [\\MethodCILevel\\% CI] & More/fewer/same \\\\\n"
    + "\n".join(rows_t) + "\n"
    "\\bottomrule\n"
    "\\end{tabular}\n"
    "\\end{table}\n")

print(f"wrote {rel(NUMBERS)} ({len(macros)} macros), {rel(TABLE)} and {rel(PAIRED)}")
for name, what in missing:
    print(f"  TODO \\{name}: {what}")
