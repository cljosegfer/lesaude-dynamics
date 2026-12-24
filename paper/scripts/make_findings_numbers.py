"""
Numbers and Figure of the Findings Section
==========================================
Writes paper/numbers/findings_numbers.tex (one \\newcommand per number of sections/06_findings.tex and of the caption of
its figure, each with its source) and copies the newest per-code map figure, outputs/codemap/fig_codemap_v<k>.pdf, to
paper/figures/fig_findings_codemap.pdf (the source path and SHA-256 are printed for MANIFEST.md).

Every number is read from an aggregate output or from the analysis plan; nothing is estimated. Beyond parsing, the
script only counts, compares stored values with stored margins, takes minima and maxima, forms the ratios that the
stored notes already state (and checks them against those notes), and rounds. Claims of the text that rest on stored
values (who is grounded where, which codes would change class with a smaller margin, which margins I48 and E87
clear) are asserted, so the script fails if an output changes. Numbers that Sections 4 and 5 already define are used
there as \\Method* and \\Validation* macros and not repeated here. Results the section needs but no output holds are
written as visible \\TODO placeholders and listed on stdout.

  outputs/codemap/codemap.json        the per-code map: classes (primary, halves, bootstrap), intervals, readouts
  outputs/codemap/reading.json        two-axis reading, post hoc precision qualifier, heart-rate coupling, I50 T note
  outputs/codemap/alignment.json      no common bias direction among the rotated no-route codes; I50's T effects
  outputs/codemap/caption.txt         figure v4 caption (axis threshold, colour clip, coupling shares as stated)
  outputs/phase05/9_3e_b/gamma.json, margin_sensitivity.json   margin variants of Section 5 (checked, not re-reported)
  outputs/phase05/8_3d_b/task2.json   real pairs: the no-route codes as a substitute for the withheld care setting
  outputs/gonogo_part1/noise_floor.json            patient share of h
  outputs/gonogo_part1/gain/clean_bhm_{b,h}_z_I48.json  I48's excess gain on Delta b and Delta h (ratio only)
  outputs/phase05/10_0.5a_b/h_vs_b.json, distance_ratio.json    h against b; changed-to-stable distance ratios
  outputs/fm/gate/gate.json, outputs/fm/excess/excess.md, outputs/fm/readout/readout.md   secondary ECG-FM analysis
  gonogo/go_no_go_plan.md             the stated ratio ("about 25 times") and the substitution rows

Usage (from the repository root, with the project env): python -I paper/scripts/make_findings_numbers.py
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs"
CM = OUT / "codemap"
PAPER = REPO / "paper"
NUMBERS = PAPER / "numbers" / "findings_numbers.tex"
FIG = PAPER / "figures" / "fig_findings_codemap.pdf"
PLAN = REPO / "gonogo" / "go_no_go_plan.md"

macros = []        # (name, value, source)
missing = []       # (name, what)


def rel(p):
    return str(Path(p).relative_to(REPO))


def add(name, value, source):
    assert re.fullmatch(r"Findings[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in {m[0] for m in macros}, f"duplicate macro {name}"
    macros.append((name, str(value), source))


def todo(name, what, source):
    add(name, f"\\TODO{{{what}}}", f"PLACEHOLDER: {source}")
    missing.append((name, what))


def num(x, d):
    """Fixed decimals; a negative value gets a math minus."""
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def signed(x, d):
    """Explicit sign, in math mode (for effects and cosines)."""
    return f"${x:+.{d}f}$"


def load(p):
    return json.loads(Path(p).read_text())


plan = PLAN.read_text()


def existing(name):
    """Value of a macro that make_data_numbers.py / make_method_numbers.py / make_validation_numbers.py already define
    (reused in the text, not redefined here; asserted equal to what this script reads)."""
    for f in ("data_numbers", "method_numbers", "validation_numbers"):
        m = re.search(r"^\\newcommand\{\\" + name + r"\}\{([^}]*)\}", (PAPER / "numbers" / f"{f}.tex").read_text(), re.M)
        if m:
            return m.group(1)
    raise KeyError(name)


# ================================================================ 6.1 the per-code map (codemap.json, reading.json)
cmp = CM / "codemap.json"
cm = load(cmp)
src = rel(cmp)
R = cm["results"]
grp = cm["groups"]
cnt = cm["counts"]["class"]
assert len(R) == sum(cnt.values()) == int(existing("MethodMapCodes"))     # the text uses \\MethodMapCodes
for k, name in (("grounded", "Grounded"), ("ungrounded", "Ungrounded"), ("inconclusive", "Inconclusive"),
                ("not identifiable", "NotIdentifiable")):
    add(f"Findings{name}", cnt[k], f"{src} counts.class['{k}'] (primary: quarters 10-14 vs 15-19)")
assert cm["settings"]["primary_split"] == "10-14 vs 15-19"
assert cm["settings"]["pooled_split"].startswith("0-9 vs 10-19 (includes the selection folds)")
rc = [r["primary"]["R_c"] for r in R.values()]
assert min(rc) > 0.89          # no code near the 0.1 threshold (NOTE.md: R_c 0.90-1.00)

rjp = CM / "reading.json"
rj = load(rjp)
src_r = rel(rjp)
ph = rj["precision_post_hoc"]["primary"]
assert ph["counts_before"] == cnt and sorted(ph["flagged"]) == ["I27", "I45", "I69"]
for k, name in (("grounded", "Grounded"), ("ungrounded", "Ungrounded"), ("inconclusive", "Inconclusive"),
                ("not identifiable", "NotIdentifiable")):
    add(f"FindingsPrecision{name}", ph["counts_after"][k], f"{src_r} precision_post_hoc.primary.counts_after['{k}'] "
        "(POST HOC: ungrounded also requires the interval within +-eps2)")

pos = grp["positive"]
gq = [c for c in pos if R[c]["class"] == "grounded"]
gh = [c for c in pos if R[c]["class_pooled"] == "grounded"]
assert gq == ["I48"] and gh == ["I47", "I48", "I49"], (gq, gh)
assert len(pos) == int(existing("MethodPositiveCount"))                  # the text uses \\MethodPositiveCount
add("FindingsPositiveGroundedQuarters", len(gq), f"{src} results.<positive>.class == grounded ({', '.join(gq)})")
add("FindingsPositiveGroundedHalves", len(gh), f"{src} results.<positive>.class_pooled == grounded ({', '.join(gh)}; "
    "halves 0-9 vs 10-19 include the selection folds)")

# two axes: I48 above eps2, E87 grounded with its whole interval below eps2
G2, E2 = cm["margins"]["Gamma2"], cm["margins"]["eps2"]
i48, e87 = R["I48"]["primary"], R["E87"]["primary"]
assert i48["lo"] > E2 and G2 < e87["lo"] and e87["hi"] < E2
assert rj["two_axis"]["I48"]["reading"] == "grounded, above clinical margin"
assert rj["two_axis"]["E87"]["reading"] == "grounded, below clinical margin"
add("FindingsIFortyEightT", num(i48["T"], 2), f"{src} results.I48.primary.T")
add("FindingsIFortyEightLo", num(i48["lo"], 2), f"{src} results.I48.primary.lo")
add("FindingsIFortyEightHi", num(i48["hi"], 2), f"{src} results.I48.primary.hi")
add("FindingsEEightySevenT", num(e87["T"], 3), f"{src} results.E87.primary.T")
add("FindingsEEightySevenLo", num(e87["lo"], 3), f"{src} results.E87.primary.lo")
add("FindingsEEightySevenHi", num(e87["hi"], 3), f"{src} results.E87.primary.hi")


def feat(code, name, source):
    f = [x for x in R[code]["features"] if x["feature"] == name and x["source"] == source]
    assert len(f) == 1, (code, name, source)
    return f[0]


def feature_macros(prefix, code, name, source, d, label):
    f = feat(code, name, source)
    add(prefix, signed(f["theta"], d), f"{src} results.{code}.features[{name}, {source}].theta ({label})")
    add(prefix + "Lo", num(f["ci95"][0], d), f"{src} results.{code}.features[{name}, {source}].ci95[0]")
    add(prefix + "Hi", num(f["ci95"][1], d), f"{src} results.{code}.features[{name}, {source}].ci95[1]")
    return f


feature_macros("FindingsIFortyEightHR", "I48", "hr", "b", 1, "bpm")
assert feat("I48", "rr_irr", "b")["excludes_0"]                         # named in the text, not quantified
feature_macros("FindingsJZeroSixHR", "J06", "hr", "b", 1, "bpm")
# I44: QRS duration only (outputs/codemap/NOTE.md: its HR and QTc marks are not relied on; never PR); I45: both
for code, tag in (("I44", "IFortyFour"), ("I45", "IFortyFive")):
    q = feature_macros(f"Findings{tag}QRSd", code, "qrs duration (m)", "m", 1, "ms, machine QRS duration")
    assert q["excludes_0"] and R[code]["class"] != "grounded"
t = feature_macros("FindingsIFortyFiveQTc", "I45", "qtc (m)", "m", 1, "ms, Bazett")
assert t["excludes_0"]

# halves sensitivity: which codes change class
moves = {c: (R[c]["class"], R[c]["class_pooled"]) for c in R if R[c]["class"] != R[c]["class_pooled"]}
assert moves == {"I45": ("ungrounded", "inconclusive"), "I47": ("inconclusive", "grounded"),
                 "I49": ("inconclusive", "grounded"), "I50": ("inconclusive", "ungrounded"),
                 "I82": ("inconclusive", "ungrounded"), "I87": ("inconclusive", "ungrounded"),
                 "K57": ("inconclusive", "ungrounded"), "K64": ("inconclusive", "ungrounded"),
                 "K80": ("inconclusive", "ungrounded"), "N40": ("inconclusive", "ungrounded")}, moves
add("FindingsHalvesToUngrounded", sum(v == ("inconclusive", "ungrounded") for v in moves.values()),
    f"{src} results.<code>: class inconclusive, class_pooled ungrounded (I50, I82, I87, K57, K64, K80, N40)")

# percentile-bootstrap sensitivity (Sections 4.3 and 4.4)
cb = cm["counts"]["class_bootstrap"]
for k, name in (("grounded", "Grounded"), ("ungrounded", "Ungrounded"), ("inconclusive", "Inconclusive")):
    add(f"FindingsBoot{name}", cb[k], f"{src} counts.class_bootstrap['{k}'] (percentile bootstrap, margin Gamma2_boot)")
assert cb["not identifiable"] == 0
assert [c for c in R if R[c]["class_bootstrap"] == "grounded"] == ["I48", "E87"]
assert [c for c in R if R[c]["class_pooled"] == "grounded"] == ["I47", "I48", "I49", "E87"]
assert abs(cm["margins"]["Gamma2_boot"] - 0.013542994596287777) < 1e-12   # = \ValidationMarginBoot (0.0135)

# ================================================================ 6.2 what depends on the margin
gj = load(OUT / "phase05" / "9_3e_b" / "gamma.json")
ms = load(OUT / "phase05" / "9_3e_b" / "margin_sensitivity.json")
variants = {"corrected (map)": G2, "percentile bootstrap": cm["margins"]["Gamma2_boot"],
            "profile both": gj["by_profile"]["both"]["Gamma2"], "profile admission": gj["by_profile"]["admission"]["Gamma2"]}
variants.update({f"calibrated {e}": ms["calibrated_variances"]["estimators"][e]["Gamma2"] for e in ("DL", "PM", "REML")})
pm = variants["calibrated PM"]
assert max(variants.values()) == pm
assert all(i48["lo"] > v for v in variants.values())                                   # I48 clears every variant
assert [k for k, v in variants.items() if not e87["lo"] > v] == ["calibrated PM"]       # E87 all but PM
assert e87["lo"] > variants["profile admission"] > variants["profile both"]
for k, mac in (("calibrated PM", "ValidationCalPM"), ("profile admission", "ValidationProfileAdmission"),
               ("percentile bootstrap", "ValidationMarginBoot")):
    assert f"{variants[k]:.{len(existing(mac).split('.')[1])}f}" == existing(mac), (k, mac)  # the text cites these
# E87's percentile-bootstrap lower bound, the inference the profile margins were built with, clears the admission-only
# margin only narrowly (0.0292 against 0.0289); stated in the text (task 12)
e87b = R["E87"]["bootstrap"]["lo"]
assert variants["profile admission"] < e87b < variants["profile admission"] + 0.001
add("FindingsEEightySevenBootLo", num(e87b, 4), f"{src} results.E87.bootstrap.lo (percentile bootstrap; against "
    "\\ValidationProfileAdmission, gamma.json by_profile.admission.Gamma2 0.0289)")

# which classes would change with a smaller margin (margin -> 0, BH unchanged): ungrounded or inconclusive codes with
# lower bound > 0 and q < 0.05
def at_zero(split):
    out = []
    for c, r in R.items():
        cl = r["class"] if split == "primary" else r["class_pooled"]
        x = r[split]
        if cl != "grounded" and x["lo"] > 0 and x["q"] < 0.05:
            out.append((c, cl))
    return out


assert at_zero("primary") == [("K21", "ungrounded")], at_zero("primary")
assert at_zero("pooled") == [("I25", "ungrounded")], at_zero("pooled")
i25 = R["I25"]["pooled"]
add("FindingsITwentyFiveHalvesLo", num(i25["lo"], 3), f"{src} results.I25.pooled.lo (halves)")
add("FindingsITwentyFiveHalvesQ", num(i25["q"], 3), f"{src} results.I25.pooled.q (halves)")

apth = CM / "alignment.json"
al = load(apth)
src_a = rel(apth)
a = al["a"]
assert a["shared_direction_detected"] is False and a["n_codes"] == 182
assert a["mean_cos_crossfit_ci"][0] < 0 < a["mean_cos_crossfit_ci"][1]
assert a["n_codes"] == int(existing("DataAnchorRotated"))                # the text uses \\DataAnchorRotated
assert abs(cm["margins"]["Gamma2"] - float(existing("ValidationMargin"))) < 5e-5
add("FindingsAlignCos", signed(a["mean_cos_crossfit"], 3), f"{src_a} a.mean_cos_crossfit (cross-fitted mean pairwise cosine)")
add("FindingsAlignCosLo", num(a["mean_cos_crossfit_ci"][0], 3), f"{src_a} a.mean_cos_crossfit_ci[0]")
add("FindingsAlignCosHi", signed(a["mean_cos_crossfit_ci"][1], 3), f"{src_a} a.mean_cos_crossfit_ci[1]")
add("FindingsAlignNorm", signed(a["norm2_crossfit"], 3), f"{src_a} a.norm2_crossfit (|d|^2, cross-fitted d_A . d_B)")
add("FindingsAlignNormLo", num(a["norm2_crossfit_ci"][0], 3), f"{src_a} a.norm2_crossfit_ci[0]")
add("FindingsAlignNormHi", signed(a["norm2_crossfit_ci"][1], 3), f"{src_a} a.norm2_crossfit_ci[1]")

# K21: the no-route codes were in the conditioning set (cond z + A), so the margin, not they, kept it out
assert cm["settings"]["cond"] == "z+A" and R["K21"]["primary"]["lo"] > 0 and R["K21"]["primary"]["q"] < 0.05
assert R["K21"]["primary"]["lo"] < G2 and R["K21"]["class"] == "ungrounded"

# real pairs: the no-route codes as a substitute for the withheld care setting (pre-specified rerun on b)
t2p = OUT / "phase05" / "8_3d_b" / "task2.json"
t2 = load(t2p)
src_t2 = rel(t2p)
rows_t2 = [c for c, v in t2.items() if v["removal by setting(t+1)"]["ci"][0] > 0]
assert rows_t2 == ["I50", "K22"], rows_t2
assert "Rows whose setting-only removal CI excludes 0" in plan
for c, tag in (("I50", "IFifty"), ("K22", "KTwentyTwo")):
    v = t2[c]["recovered by A | setting(t+1) withheld"]
    assert not v["unstable"]
    add(f"FindingsSubst{tag}", num(v["point"], 2), f"{src_t2} {c}['recovered by A | setting(t+1) withheld'].point "
        "(share of the removal by setting(t+1) recovered by A; gain scale)")
    add(f"FindingsSubst{tag}Lo", num(v["ci"][0], 2), f"{src_t2} {c}[...].ci[0]")
    add(f"FindingsSubst{tag}Hi", num(v["ci"][1], 2), f"{src_t2} {c}[...].ci[1]")

# ================================================================ 6.3 signatures (reading.json, alignment.json)
co = rj["coupling"]["per_family"]
qa = co["QRS amplitude"]
add("FindingsCouplingPer", 10, f"{src_r} coupling: the slope's unit (per 10 bpm), as NOTE.md and caption.txt state it")
add("FindingsCouplingSlope", num(-qa["slope_hr"]["median"] * 10, 2), f"{src_r} coupling.per_family['QRS amplitude']"
    ".slope_hr.median x 10 (lead SD per 10 bpm, sign dropped: 'falls by'); label-free, folds 0-9 stable pairs")
add("FindingsCouplingRsqMin", num(qa["r2_hr"]["min"], 2), f"{src_r} coupling.per_family['QRS amplitude'].r2_hr.min")
add("FindingsCouplingRsqMax", num(qa["r2_hr"]["max"], 2), f"{src_r} coupling.per_family['QRS amplitude'].r2_hr.max")
stt = max(co["ST"]["r2_hr"]["max"], co["T"]["r2_hr"]["max"])
add("FindingsCouplingSTTMax", num(stt, 2), f"{src_r} coupling.per_family[ST, T].r2_hr.max (max of the two)")
cap = (CM / "caption.txt").read_text()
ex = rj["expected_from_hr"]
fam = {c: ex[c]["per_family"]["QRS amplitude"] for c in ("I48", "I47", "J06", "E87")}
o48, e48 = fam["I48"]["mean_observed"], fam["I48"]["mean_expected"]
assert abs(e48) >= abs(o48)                                     # 'all of it'
assert "all of I48's mean QRS-amplitude change" in cap
add("FindingsIFortyEightQRSObs", num(o48, 2), f"{src_r} expected_from_hr.I48.per_family['QRS amplitude'].mean_observed (lead SD)")
add("FindingsIFortyEightQRSExp", num(e48, 2), f"{src_r} expected_from_hr.I48.per_family['QRS amplitude'].mean_expected")
for c, tag in (("I47", "IFortySeven"), ("J06", "JZeroSix"), ("E87", "EEightySeven")):
    share = fam[c]["mean_expected"] / fam[c]["mean_observed"]
    pct = round(100 * share)
    assert f"{pct}\\% of {c}'s" in cap, (c, pct)               # the shares as stated in caption.txt
    add(f"FindingsShare{tag}", pct, f"{src_r} expected_from_hr.{c}.per_family['QRS amplitude'] mean_expected / "
        f"mean_observed (percent; = caption.txt)")
i50 = al["i50_note"]
add("FindingsIFiftyTObs", num(i50["mean_t_observed"], 2), f"{src_a} i50_note.mean_t_observed (lead SD)")
add("FindingsIFiftyTExp", num(i50["mean_t_expected"], 2), f"{src_a} i50_note.mean_t_expected (from its HR effect)")
add("FindingsIFiftyTLeads", sum(i50["t_excl0"].values()), f"{src_a} i50_note.t_excl0 (leads whose interval excludes 0)")
add("FindingsLeads", len(i50["t_excl0"]), f"{src_a} i50_note.t_excl0 (leads)")

# ================================================================ 6.4 representations
nf = load(OUT / "gonogo_part1" / "noise_floor.json")
add("FindingsHPatientShare", num(nf["patient_share_of_h"], 2), "outputs/gonogo_part1/noise_floor.json patient_share_of_h "
    "(one-way random-effects ANOVA over patients)")
E = {}
for t in ("b", "h"):
    g = load(OUT / "gonogo_part1" / "gain" / f"clean_bhm_{t}_z_I48.json")
    assert g["code"] == "I48" and g["cond"] == "z" and g["subset"] == "clean"
    E[t] = g["rlearner"]["G"] - g["rlearner"]["crt"]["mean"]     # excess over the conditional randomization null
assert f"{E['h'] * 1e5:.1f}" == "5.7" and f"{E['b'] * 1e5:.1f}" == "143.4"            # = plan Phase 0, Table 1
(stated,) = re.search(r"I48's gain is about (\d+) times larger on `Δb` than on `Δh`", plan).groups()
assert round(E["b"] / E["h"]) == int(stated)
add("FindingsHGainRatio", stated, "outputs/gonogo_part1/gain/clean_bhm_{b,h}_z_I48.json rlearner: (G - crt.mean) per "
    "target dimension, Delta b 143.4 / Delta h 5.7 (x1e-5; gain scale, not psi^2); plan Phase 0 ('about 25 times')")
hb = load(OUT / "phase05" / "10_0.5a_b" / "h_vs_b.json")
d_hb = [v[0] for k, v in hb.items() if k.endswith("|h - b")]
assert len(d_hb) == 4 and max(d_hb) < 0
add("FindingsHMinusBMin", num(min(d_hb), 2), "outputs/phase05/10_0.5a_b/h_vs_b.json '<folds>|<subset>|h - b'[0] (min of 4; "
    "paired difference in median psi-hat^2 of the positive controls)")
add("FindingsHMinusBMax", num(max(d_hb), 2), "outputs/phase05/10_0.5a_b/h_vs_b.json '<folds>|<subset>|h - b'[0] (max of 4)")
dr = load(OUT / "phase05" / "10_0.5a_b" / "distance_ratio.json")["between-episode items"]
for key, tag in (("b", "B"), ("h", "H"), ("g", "View"), ("intra", "Segment")):
    add(f"FindingsDist{tag}", num(dr[key]["median_ratio"], 2), f"outputs/phase05/10_0.5a_b/distance_ratio.json "
        f"between-episode items.{key}.median_ratio (changed over stable)")
    add(f"FindingsDist{tag}Lo", num(dr[key]["median_ratio_ci95"][0], 2), f"... {key}.median_ratio_ci95[0]")
    add(f"FindingsDist{tag}Hi", num(dr[key]["median_ratio_ci95"][1], 2), f"... {key}.median_ratio_ci95[1]")
assert dr["g"]["median_ratio_ci95"][0] < 1 < dr["g"]["median_ratio_ci95"][1]
assert dr["intra"]["median_ratio_ci95"][0] < 1 < dr["intra"]["median_ratio_ci95"][1]

# secondary ECG-FM analysis
gate = (OUT / "fm" / "gate" / "gate.md").read_text()
m_fm = re.search(r"\| raw64 \| primary \| ([A-Z0-9, ]+) \((\d)\) \| yes \|", gate)
m_b = re.search(r"\| b \| comparator \| ([A-Z0-9, ]+) \((\d)\) \|", gate)
assert m_fm and m_b and m_fm.group(1) == "I44, I47, I48" and m_b.group(1) == "I48"
assert int(existing("DataDimFMPC")) == 64                                # the text uses \\DataDimFMPC (raw64)
exm = (OUT / "fm" / "excess" / "excess.md").read_text()
# one criterion for positive and validation controls: lower bound above the representation's own corrected margin
# (Delta fm64 against the FM's Gamma2 0.0094, b against b's 0.0115); positive controls on quarters, validation on halves
pc = re.findall(r"^\| (I4\d) \| positive \| .*? \| (yes|no) \| (?:yes|no) \| .*? \| (?:yes|no) \| .*? \| (yes|no) \|$", exm, re.M)
assert [c for c, _, _ in pc] == ["I44", "I45", "I47", "I48", "I49"], pc
fm_pc = [c for c, f, _ in pc if f == "yes"]
b_pc = [c for c, _, bb in pc if bb == "yes"]
assert fm_pc == ["I44", "I47", "I48"] and b_pc == ["I48"], (fm_pc, b_pc)
assert fm_pc == m_fm.group(1).split(", ") and b_pc == [m_b.group(1)]   # the gate's lower-bound-above-zero rule agrees
add("FindingsFMPositive", len(fm_pc), "outputs/fm/excess/excess.md controls table: positive controls whose Delta fm64 "
    "lower bound > the FM's corrected Gamma2 (0.0094): I44, I47, I48 (quarters; = gate.md raw64, lower bound > 0)")
add("FindingsFMPositiveB", len(b_pc), "outputs/fm/excess/excess.md controls table: positive controls whose b lower bound "
    "> b's corrected Gamma2 (0.0115): I48 (quarters; = gate.md b comparator)")
c1 = re.findall(r"^\| ([A-Z]\d\d) \| C1 \| .*? \| (yes|no) \| (?:yes|no) \| .*? \| (?:yes|no) \| .*? \| (yes|no) \|$", exm, re.M)
assert len(c1) == 11, c1
fm_c1 = [c for c, f, _ in c1 if f == "yes"]
b_c1 = [c for c, _, bb in c1 if bb == "yes"]
assert fm_c1 == [] and b_c1 == ["J06"], (fm_c1, b_c1)
add("FindingsFMValidation", len(fm_c1), "outputs/fm/excess/excess.md controls table: validation controls whose Delta fm64 "
    "lower bound > the FM's corrected Gamma2 (0.0094)")
add("FindingsFMValidationB", len(b_c1), "outputs/fm/excess/excess.md controls table: validation controls whose b lower "
    "bound > b's corrected Gamma2 (0.0115): J06 (halves)")
ex_j = load(OUT / "fm" / "excess" / "excess.json")
hits = [c for c, v in ex_j["hits"].items() if v]
assert sorted(hits) == ["E87", "I44", "I48", "I95"], hits
rd = (OUT / "fm" / "readout" / "readout.md").read_text()
add("FindingsFMHits", len(hits), "outputs/fm/excess/excess.json hits (lower bound on r = Delta fm64 - A Delta b above "
    "Gamma2_r: I44, I48, I95, E87)")
for c in hits:
    assert re.search(rf"^\| {c} \| [^|]*\| .*classical signature visible in b/m \|$", rd, re.M), c
# ECG-FM is cited as \\citep{mckeen2024ecgfm} (refs.bib, % VERIFY; task 12); no placeholder left

# ================================================================ figure caption numbers (caption.txt)
(lin,) = re.search(r"symmetric-logarithmic with linear threshold ([\d.]+)", cap).groups()
add("FindingsAxisLinear", lin, "outputs/codemap/caption.txt (symmetric-log axis, linear threshold)")
(clip,) = re.search(r"colours clipped at \$\\pm ([\d.]+)\$", cap).groups()
add("FindingsColorClip", clip, "outputs/codemap/caption.txt (heatmap colours clipped)")
(shown,) = re.search(r"over 18 features \(the (\d+) shown and PR\)", cap).groups()
assert int(shown) + 1 == int(existing("MethodReadoutFeatures"))
add("FindingsShownFeatures", shown, "outputs/codemap/caption.txt (features shown; BH over 18 = \\MethodReadoutFeatures, PR included)")

# ---------------------------------------------------------------- the figure
figs = sorted(CM.glob("fig_codemap_v*.pdf"), key=lambda p: int(re.search(r"_v(\d+)\.pdf$", p.name).group(1)))
src_fig = figs[-1]
FIG.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(src_fig, FIG)
sha = hashlib.sha256(FIG.read_bytes()).hexdigest()
assert sha == hashlib.sha256(src_fig.read_bytes()).hexdigest()

# ---------------------------------------------------------------- write the numbers file
NUMBERS.parent.mkdir(parents=True, exist_ok=True)
w = max(len(n) for n, _, _ in macros) + 14
lines = ["% GENERATED by paper/scripts/make_findings_numbers.py; do not edit. One macro per number of",
         "% sections/06_findings.tex and of its figure caption, each with its source. Placeholders are \\TODO.", "",
         "\\providecommand{\\TODO}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}", ""]
for n, v, s in macros:
    defn = "\\newcommand{\\" + n + "}{" + v + "}"
    lines.append(f"{defn.ljust(w)}% {s}")
NUMBERS.write_text("\n".join(lines) + "\n")
print(f"wrote {rel(NUMBERS)} ({len(macros)} macros)")
print(f"copied {rel(src_fig)} -> {rel(FIG)} (sha256 {sha})")
for n, what in missing:
    print(f"  TODO \\{n}: {what}")
