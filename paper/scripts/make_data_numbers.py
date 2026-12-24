"""
Numbers and Table of the Data Section
=====================================
Writes paper/numbers/data_numbers.tex (one \\newcommand per number of sections/02_data.tex, each with its source) and
paper/tables/data_recording_route.tex (the recording-route table, written with those macros).

Inputs are aggregate outputs (run logs, JSON summaries, the frozen label sets), plus, for the pair accounting only,
three per-ECG or per-pair files that are read and never written: the ECG table and the pair index of configs/data.yaml
(lance_path, pairs_path: subject, time, stay number and the 76 labels of each ECG; the pair index's pair types) and the
linkage's outputs/gonogo_part1/{ecg_context,z}.parquet. Only counts leave the script: nothing per ECG, per pair or per
patient is written. Nothing is computed beyond counting, rounding and taking medians of reported aggregates. The frozen
file is checked against its recorded SHA-256 and is only read.

  ECG table (lance_path)                      all consecutive ECG pairs of each patient, the share with an ECG outside
                                              any stay, the pairs among them whose labels differ (artefacts)
  pair index (pairs_path)                     within-stay pairs and those whose labels differ; cross-stay count check
  outputs/gonogo_part1/ecg_context.parquet    outside-stay flag check; encounter of each ECG (within-stay check)
  outputs/gonogo_part1/z.parquet              coding system at both ends of each cross-stay pair (switch count)

  outputs/gonogo_part1/linkage.log            ECGs, full code vocabulary, same-episode and between-episode pairs,
                                              coding-system rule agreement
  outputs/gonogo_part1/pairs.log              cross-stay pairs and patients
  outputs/gonogo_part1/code_counts.csv        the cardiac vocabulary (one row per code)
  outputs/gonogo_part1/controls.log           usable between-episode pairs, stable usable pairs
  outputs/gonogo_part1/recording_route.json   recording-route odds ratios and rates (gonogo/part1/recording_route.py)
  outputs/gonogo_part1/gain_c1.log            clean onsets and groups of the cardiac codes (Phase 0, label counts only)
  outputs/gonogo_part1/gain/clean_bhm_{h,m}_z_I48.json   dimensions of h and m
  outputs/fm/ecgfm_emb.json, outputs/fm/gate/proj_raw64.npz   ECG-FM embedding size and its 64 principal components
                                              (loadings only; the secondary analysis of Section 6)
  outputs/gonogo_part1/measurements.log       share of cross-stay ECGs with no PR interval and the median PR that fills
                                              it (gonogo/part1/measurements.py, lines 110-111)
  gonogo/part1/control_roles.json             recording profile of the 33 pool codes (label statistics, 2026-10-25)
  outputs/phase05/freeze/label_sets.json      the frozen anchor rule and sets (SHA-256 checked)
  outputs/phase05/3a_provenance_auroc/{results.json,run.log}   usable pairs, patients, next-setting share, AUROC
  outputs/phase05/8_3d_b/gain/clean_bm_b_z_<code>.json         positive-control clean onsets, dimension of b
  outputs/phase05/9_3e_b/gamma.json           ambiguous codes and their clean onsets

Numbers the plan states but no output holds are written as visible placeholders (\\DataTODO) and listed on stdout.

Usage (from the repository root, with the project env, on a node that holds the ECG table and pair index of
configs/data.yaml, e.g. gorgona10): python -I paper/scripts/make_data_numbers.py
"""

import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import lance
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs"
P1 = OUT / "gonogo_part1"
P05 = OUT / "phase05"
PAPER = REPO / "paper"
NUMBERS = PAPER / "numbers" / "data_numbers.tex"
TABLE = PAPER / "tables" / "data_recording_route.tex"

FROZEN = P05 / "freeze" / "label_sets.json"
FROZEN_SHA = P05 / "freeze" / "label_sets.sha256"

POSITIVE = ["I44", "I45", "I47", "I48", "I49"]
ROUTE_CODES = [("I10", "HTN", "hypertension"), ("I25", "IHD", "chronic IHD"), ("I50", "HF", "heart failure"),
               ("I48", "AF", "AF or flutter")]
POOL_CHRONIC_CARDIAC = {"I10", "I25", "I50", "I48"}

macros = []        # (name, value, source)
missing = []       # (name, what, plan value)


def rel(p):
    return str(Path(p).relative_to(REPO))


def add(name, value, source):
    assert re.fullmatch(r"Data[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in {m[0] for m in macros}, f"duplicate macro {name}"
    macros.append((name, str(value), source))


def todo(name, what, plan_value, plan_ref):
    add(name, f"\\DataTODO{{{what}}}", f"PLACEHOLDER: not in any output; {plan_ref} states {plan_value}")
    missing.append((name, what, plan_value, plan_ref))


def grab(path, pattern, cast=str):
    text = Path(path).read_text()
    m = re.search(pattern, text)
    assert m, f"pattern not found in {rel(path)}: {pattern}"
    return [cast(g) for g in m.groups()]


num = lambda s: int(s.replace(",", ""))
thousands = lambda n: f"{n:,}"
pct = lambda x, d=1: f"{100 * x:.{d}f}"


def fmt_or(x):
    """Odds ratios: integers from 10, one decimal from 1, two decimals below 1."""
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}"


def fmt_ci(lo, hi, f=fmt_or):
    return f"[{f(lo)}, {f(hi)}]"


def pair_accounting(n_ecg, n_cross, n_between):
    """Counts over the ECG table, the pair index and the linkage's per-ECG and per-pair outputs. These files are only
    read; only the counts returned here leave the function."""
    cfg = yaml.safe_load((REPO / "configs" / "data.yaml").read_text())
    meta = lance.dataset(cfg["lance_path"]).to_table(columns=["subject_id", "ecg_time", "ecg_no_within_stay", "icd"])
    n = meta.num_rows
    assert n == n_ecg, "ECG table differs from the linkage log"
    y = meta.column("icd").combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(n, -1).astype(np.int8)
    assert y.shape[1] == 76
    subj = meta.column("subject_id").to_numpy()
    t = meta.column("ecg_time").to_numpy().astype(np.float64)                # seconds; used for ordering only
    outside = meta.column("ecg_no_within_stay").to_numpy() == -1             # in no stay: labels missing, stored as 0
    ctx = pd.read_parquet(P1 / "ecg_context.parquet", columns=["setting", "hadm_id", "ed_stay_id"])
    assert ((ctx["setting"].values == "outside") == outside).all(), "outside flag differs from the linkage"

    # All consecutive ECGs of each patient, ordered by time, ties kept in table order
    order = np.lexsort((np.arange(n), t, subj))
    adj = subj[order][1:] == subj[order][:-1]
    i, j = order[:-1][adj], order[1:][adj]
    assert len(i) == n - len(np.unique(subj))
    any_out = outside[i] | outside[j]
    differ = (y[i] != y[j]).any(1)

    # Within-stay pairs of the pair index; the encounter of each ECG as the linkage defines it (admission when taken
    # during one, else the ED stay)
    idx = lance.dataset(cfg["pairs_path"]).to_table(columns=["idx_t", "idx_t1", "pair_type"]).to_pandas()
    assert set(idx["pair_type"]) == {"within_stay", "cross_stay"}
    assert (idx["pair_type"] == "cross_stay").sum() == n_cross, "pair index differs from pairs.log"
    w = idx[idx["pair_type"] == "within_stay"]
    wt, wt1 = w["idx_t"].values, w["idx_t1"].values
    w_differ = (y[wt] != y[wt1]).any(1)
    inpatient = ctx["setting"].values == "inpatient"
    enc = np.where(inpatient, "h" + ctx["hadm_id"].astype(str).values, "e" + ctx["ed_stay_id"].astype(str).values)
    w_other_enc = enc[wt] != enc[wt1]

    # Coding-system switch on between-episode pairs (ICD-9 at one end, ICD-10 at the other; unknown excluded)
    z = pd.read_parquet(P1 / "z.parquet", columns=["same_episode", "coding_t", "coding_t1"])
    zb = z[~z["same_episode"].values]
    assert len(zb) == n_between, "z.parquet differs from the linkage log"
    known = zb["coding_t"].isin(["icd9", "icd10"]) & zb["coding_t1"].isin(["icd9", "icd10"])
    switch = known & (zb["coding_t"] != zb["coding_t1"])
    unknown = (zb["coding_t"] == "unknown") | (zb["coding_t1"] == "unknown")
    return {"all": int(len(i)), "outside": int(any_out.sum()), "artefact_pairs": int((any_out & differ).sum()),
            "artefact_code_changes": int(np.abs(y[j][any_out].astype(np.int16) - y[i][any_out]).sum()),
            "ties": int((t[order][1:][adj] == t[order][:-1][adj]).sum()),
            "within": int(len(w)), "within_changed": int(w_differ.sum()),
            "within_changed_other_encounter": int((w_differ & w_other_enc).sum()),
            "switch": int(switch.sum()), "between": int(len(zb)), "unknown": int(unknown.sum())}


# ---------------------------------------------------------------- frozen file (read-only, SHA-checked)
sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
recorded = FROZEN_SHA.read_text().split()[0]
assert sha == recorded, f"frozen label_sets.json does not match its recorded SHA-256 ({sha} vs {recorded})"
frozen = json.loads(FROZEN.read_text())
assert frozen["status"] == "frozen"

# ---------------------------------------------------------------- (a) cohort and linkage
link = P1 / "linkage.log"
(n_ecg,) = grab(link, r"checked against the Lance table \(([\d,]+) ECGs", num)
(n_full,) = grab(link, r"codes_full\.npz \(([\d,]+) 3-character codes\)", num)
(agree,) = grab(link, r"agrees with diagnoses_icd on ([\d.]+)", float)
with open(P1 / "code_counts.csv") as fh:
    n_cardiac = sum(1 for _ in csv.DictReader(fh))
prov = json.loads((P05 / "3a_provenance_auroc" / "results.json").read_text())
(n_folds,) = grab(P05 / "3a_provenance_auroc" / "results.json", r"cross-fitted over (\d+) folds", int)
assert prov["frozen_sha256"] == sha

add("DataECGsTotal", thousands(n_ecg), f"{rel(link)} (Ext-ICD join checked against the ECG table)")
add("DataCodesFull", thousands(n_full), f"{rel(link)} (three-character codes of the full Ext-ICD labels)")
add("DataCodesCardiac", n_cardiac, f"{rel(P1 / 'code_counts.csv')} (rows = cardiac vocabulary I00-I99)")
add("DataFolds", n_folds, f"{rel(P05 / '3a_provenance_auroc/results.json')} (model: cross-fitted over 20 folds)")
add("DataCodingRuleAgreement", pct(agree), f"{rel(link)} (anchor-year rule vs diagnoses_icd, admissions it decides)")

# ---------------------------------------------------------------- (b) transition pairs
pairs_log = P1 / "pairs.log"
n_cross, n_cross_pat = grab(pairs_log, r"cross-stay pairs ([\d,]+) \(([\d,]+) patients\)", num)
n_cross2, n_same, share_same = grab(link, r"cross-stay pairs ([\d,]+): same episode ([\d,]+) \(([\d.]+)%\)",
                                    lambda s: s)
n_cross2, n_same = num(n_cross2), num(n_same)
stable_same, stable_between, n_between = grab(
    link, r"stable ([\d.]+) within same-episode pairs vs ([\d.]+) between episodes \(([\d,]+) pairs\)", lambda s: s)
n_between = num(n_between)
assert n_cross2 == n_cross and n_cross - n_same == n_between
run3a = P05 / "3a_provenance_auroc" / "run.log"
n_usable, share_ed_next, n_usable_pat = grab(
    run3a, r"usable between-episode pairs ([\d,]+); ED-only at t\+1 ([\d.]+)%; patients ([\d,]+)", lambda s: s)
n_usable, n_usable_pat = num(n_usable), num(n_usable_pat)
assert n_usable == prov["pairs"]
ctl = P1 / "controls.log"
n_usable2, n_stable_usable = grab(ctl, r"usable between-episode pairs ([\d,]+); cardiac-stable ([\d,]+)", num)
assert n_usable2 == n_usable

acc = pair_accounting(n_ecg, n_cross, n_between)
src_ecg = "ECG table (configs/data.yaml lance_path; subject_id, ecg_time, ecg_no_within_stay, icd; read-only)"
src_idx = "pair index (configs/data.yaml pairs_path; read-only)"
add("DataPairsAllConsecutive", thousands(acc["all"]),
    f"{src_ecg}: consecutive ECGs of each patient by time (ties in table order) = ECGs - patients")
add("DataShareOutsideEncounter", pct(acc["outside"] / acc["all"]),
    f"{src_ecg}: % of those pairs with an ECG in no stay (ecg_no_within_stay -1 = setting 'outside' of "
    f"{rel(P1 / 'ecg_context.parquet')}; {acc['outside']:,} pairs)")
add("DataPairsArtefact", thousands(acc["artefact_pairs"]),
    f"{src_ecg}: pairs with an ECG in no stay whose 76-code label vectors differ "
    f"({acc['artefact_code_changes']:,} code-level onsets and resolutions)")
add("DataPairsWithinStay", thousands(acc["within"]), f"{src_idx}: pair_type within_stay")
add("DataPairsWithinStayChanged", acc["within_changed"],
    f"{src_idx}: within_stay pairs whose label vectors differ ({acc['within_changed_other_encounter']} of them with the "
    f"two ECGs in different encounters by {rel(P1 / 'ecg_context.parquet')})")
add("DataPairsCrossStay", thousands(n_cross), f"{rel(pairs_log)}")
add("DataPatientsCrossStay", thousands(n_cross_pat), f"{rel(pairs_log)}")
add("DataPairsSameEpisode", thousands(n_same), f"{rel(link)}")
add("DataShareSameEpisode", share_same, f"{rel(link)} (% of cross-stay pairs)")
add("DataStableSameEpisode", pct(float(stable_same)), f"{rel(link)} (% stable within same-episode pairs)")
add("DataPairsBetweenEpisodes", thousands(n_between), f"{rel(link)}")
add("DataStableBetweenEpisodes", pct(float(stable_between)), f"{rel(link)} (% stable between episodes)")
add("DataPairsUsable", thousands(n_usable), f"{rel(run3a)}; {rel(ctl)}")
add("DataPatientsUsable", thousands(n_usable_pat), f"{rel(run3a)}")
add("DataPairsStableUsable", thousands(n_stable_usable), f"{rel(ctl)} (cardiac-stable usable pairs)")
add("DataNextEDOnlyShare", f"{float(share_ed_next):.1f}", f"{rel(run3a)} (% of usable pairs, ED-only at t+1)")

# ---------------------------------------------------------------- (c) recording route
rr_path = P1 / "recording_route.json"
rr = json.loads(rr_path.read_text())
assert all(rr[c]["n_pairs"] == n_between for c in rr), "recording route not on the between-episode pairs"
src_rr = rel(rr_path)
ed_adm_or = []
for code, key, _ in ROUTE_CODES:
    res, ons = rr[code]["resolution"], rr[code]["onset"]
    o, lo, hi = res["odds_ratio"]["t+1 ED only"]
    add(f"DataRoute{key}ResolvedED", pct(res["rate_by_setting_t1"]["ed_only"], 0),
        f"{src_rr} {code}.resolution.rate_by_setting_t1.ed_only")
    add(f"DataRoute{key}ResolvedAdm", pct(res["rate_by_setting_t1"]["inpatient"], 0),
        f"{src_rr} {code}.resolution.rate_by_setting_t1.inpatient (reference category)")
    add(f"DataRoute{key}ResolutionOR", fmt_or(o), f"{src_rr} {code}.resolution.odds_ratio['t+1 ED only'][0]")
    add(f"DataRoute{key}ResolutionCI", fmt_ci(lo, hi), f"{src_rr} {code}.resolution.odds_ratio['t+1 ED only'][1:]")
    add(f"DataRoute{key}OnsetOR", f"{ons['odds_ratio']['t+1 ED only'][0]:.2f}",
        f"{src_rr} {code}.onset.odds_ratio['t+1 ED only'][0]")
    ed_adm_or.append(res["odds_ratio"]["t+1 ED then admitted"][0])
add("DataRouteEDAdmORMin", f"{min(ed_adm_or):.2f}", f"{src_rr} min over I10/I25/I50/I48 of resolution OR 't+1 ED then admitted'")
add("DataRouteEDAdmORMax", f"{max(ed_adm_or):.2f}", f"{src_rr} max of the same")

# Pool-wide: the 33 non-cardiac pool codes of the 2026-10-25 approval, by recording profile
roles_path = REPO / "gonogo" / "part1" / "control_roles.json"
roles = json.loads(roles_path.read_text())
cat = {c: v["category"] for c, v in roles["codes"].items()}
pool = [c for c in rr if c not in POOL_CHRONIC_CARDIAC]
assert set(pool) == set(cat), "recording-route pool differs from the 33 pool codes"
rate = lambda c, s: rr[c]["resolution"]["rate_by_setting_t1"][s]
adm = [c for c in pool if cat[c] == "admission"]
both = [c for c in pool if cat[c] == "both"]
src_pool = f"{src_rr} + {rel(roles_path)} (category)"
add("DataPoolCodes", len(pool), src_pool)
add("DataPoolAdmissionCodes", len(adm), src_pool)
add("DataPoolBothCodes", len(both), src_pool)
add("DataPoolAdmissionResolvedED", pct(statistics.median(rate(c, "ed_only") for c in adm), 0),
    f"{src_pool}: median over 'admission' codes of the ED-only resolution rate")
add("DataPoolAdmissionResolvedEDMin", pct(min(rate(c, "ed_only") for c in adm)),
    f"{src_pool}: minimum of the same")
add("DataPoolAdmissionResolvedAdm", pct(statistics.median(rate(c, "inpatient") for c in adm), 0),
    f"{src_pool}: median over 'admission' codes of the inpatient resolution rate")
add("DataPoolBothResolvedED", pct(statistics.median(rate(c, "ed_only") for c in both), 0),
    f"{src_pool}: median over 'both' codes of the ED-only resolution rate")
add("DataPoolBothResolvedAdm", pct(statistics.median(rate(c, "inpatient") for c in both), 0),
    f"{src_pool}: median over 'both' codes of the inpatient resolution rate")
for code, name in [("R10", "DataOnsetORAbdominalPain"), ("R51", "DataOnsetORHeadache")]:
    add(name, f"{rr[code]['onset']['odds_ratio']['t+1 ED only'][0]:.1f}",
        f"{src_rr} {code}.onset.odds_ratio['t+1 ED only'][0]")

# Coding-system switch
src_z = f"{rel(P1 / 'z.parquet')} (read-only)"
add("DataPairsSwitch", thousands(acc["switch"]),
    f"{src_z}: between-episode pairs coded ICD-9 at one end and ICD-10 at the other (unknown system excluded)")
add("DataShareSwitch", pct(acc["switch"] / acc["between"]), f"{src_z}: % of the {acc['between']:,} between-episode pairs")
for code, key in [("I48", "AF"), ("I50", "HF")]:
    o, lo, hi = rr[code]["onset"]["odds_ratio"]["ICD-9 -> ICD-10"]
    add(f"DataSwitchOR{key}", f"{o:.2f}", f"{src_rr} {code}.onset.odds_ratio['ICD-9 -> ICD-10'][0]")
    add(f"DataSwitchCI{key}", f"[{lo:.2f}, {hi:.2f}]", f"{src_rr} {code}.onset.odds_ratio['ICD-9 -> ICD-10'][1:]")
changed = [c for c in rr if not (rr[c]["onset"]["odds_ratio"]["ICD-9 -> ICD-10"][1] <= 1
                                 <= rr[c]["onset"]["odds_ratio"]["ICD-9 -> ICD-10"][2])]
add("DataSwitchCodesChanged", len(changed), f"{src_rr}: codes whose switch onset-OR CI excludes 1")
add("DataSwitchCodesTested", len(rr), f"{src_rr}: codes in the file")

# Provenance revealed by the label vector (0.5b statistic 1, label-only, pre-specified)
A = prov["results"]["A"]
add("DataProvenanceCodes", A["n_codes"], f"{rel(P05 / '3a_provenance_auroc/results.json')} results.A.n_codes")
add("DataProvenanceAUROC", f"{A['auroc']:.3f}", f"{rel(P05 / '3a_provenance_auroc/results.json')} results.A.auroc")
add("DataProvenanceCI", f"[{A['ci95'][0]:.3f}, {A['ci95'][1]:.3f}]",
    f"{rel(P05 / '3a_provenance_auroc/results.json')} results.A.ci95")

# ---------------------------------------------------------------- (d) code groups
onsets_pos = {}
for c in POSITIVE:
    g = json.loads((P05 / "8_3d_b" / "gain" / f"clean_bm_b_z_{c}.json").read_text())
    assert g["subset"] == "clean"
    onsets_pos[c] = g["n_onsets"]
src_pos = rel(P05 / "8_3d_b/gain") + "/clean_bm_b_z_<code>.json n_onsets"
add("DataPositiveOnsetsMin", min(onsets_pos.values()), f"{src_pos} (min over I44-I49)")
add("DataPositiveOnsetsMax", max(onsets_pos.values()), f"{src_pos} (max over I44-I49)")

threshold = roles["rules"]["min_onsets"]
add("DataEventThreshold", threshold, f"{rel(roles_path)} rules.min_onsets (the plan's event threshold, §2.2)")
gamma = json.loads((P05 / "9_3e_b" / "gamma.json").read_text())
ambiguous = [c for c, v in gamma["tested"].items() if v["role"] == "ambiguous"]
amb_onsets = {c: sum(gamma["tested"][c]["onsets"]) for c in ambiguous}
assert min(amb_onsets.values()) >= threshold
# Phase 0 log: every cardiac code with >= threshold clean onsets and its group (label counts, encoder-independent)
c1log = (P1 / "gain_c1.log").read_text()
passing = {}
for m in re.finditer(r"^\s*clean\s+bhm\s+h\s+dt\s+(I\d\d)\s+(\w+)\s+(\d+)\s", c1log, re.M):
    passing[m.group(1)] = (m.group(2), int(m.group(3)))
for c in ambiguous:
    assert passing[c] == ("ambiguous", amb_onsets[c]), f"onset count of {c} differs between Phase 0 and 3e"
venous = sorted(c for c, (grp, n) in passing.items() if grp == "venous" and n >= threshold)
others = sorted(c for c, (grp, n) in passing.items()
                if n >= threshold and c not in POSITIVE and c not in ambiguous and c not in venous)
assert not others, f"cardiac codes above threshold in no group: {others}"
add("DataAmbiguousCount", len(ambiguous), f"{rel(P05 / '9_3e_b/gamma.json')} tested, role 'ambiguous'")
add("DataAmbiguousOnsetsMin", min(amb_onsets.values()), f"{rel(P05 / '9_3e_b/gamma.json')} (sum of halves, min)")
add("DataAmbiguousOnsetsMax", thousands(max(amb_onsets.values())), f"{rel(P05 / '9_3e_b/gamma.json')} (max)")
add("DataVenousCount", len(venous), f"{rel(P1 / 'gain_c1.log')} (group venous, clean onsets >= threshold)")

counts = frozen["counts"]
src_fz = f"{rel(FROZEN)} (SHA-256 {sha[:8]})"
assert counts["validation_c1"] == len(frozen["validation_c1"])
add("DataValidationCount", counts["validation_c1"], f"{src_fz} counts.validation_c1")
add("DataAnchorCandidates", counts["candidates"], f"{src_fz} counts.candidates")
add("DataAnchorScreenFailed", counts["screen_failed"], f"{src_fz} counts.screen_failed")
add("DataAnchorCount", counts["C0"], f"{src_fz} counts.C0")
add("DataAnchorBoth", counts["C0_profile"]["both"], f"{src_fz} counts.C0_profile.both")
add("DataAnchorAdmission", counts["C0_profile"]["admission"], f"{src_fz} counts.C0_profile.admission")
add("DataAnchorRotated", counts["rotation"], f"{src_fz} counts.rotation")
add("DataAnchorGroups", frozen["rule"]["rotation"]["groups"], f"{src_fz} rule.rotation.groups")
add("DataAnchorMinTransitions", frozen["rule"]["frequency"]["min_transitions"],
    f"{src_fz} rule.frequency.min_transitions")
max_fold = int(re.search(r"folds <= (\d+)", frozen["rule"]["frequency"]["pairs"]).group(1))
add("DataAnchorTrainFolds", max_fold + 1, f"{src_fz} rule.frequency.pairs ('folds <= {max_fold}', i.e. folds 0-{max_fold})")
add("DataAnchorMaxOR", frozen["rule"]["separation"]["max_or"], f"{src_fz} rule.separation.max_or")
min_ed = int(re.fullmatch(r">= (\d+) clean onsets into ED-only stays", frozen["rule"]["profile"]["both"]).group(1))
add("DataAnchorMinEDOnsets", min_ed, f"{src_fz} rule.profile.both")
add("DataAnchorFrozenDate", frozen["frozen"], f"{src_fz} frozen")
add("DataAnchorSHA", sha[:8], f"{rel(FROZEN_SHA)} (first 8 hex digits)")
assert counts["C0"] == counts["validation_c1"] + counts["rotation"]
assert counts["C0"] == counts["C0_profile"]["both"] + counts["C0_profile"]["admission"]
assert counts["C0"] == counts["candidates"] - counts["screen_failed"]

# ---------------------------------------------------------------- (e) representations
dims = {}
for t, f in [("b", P05 / "8_3d_b/gain/clean_bm_b_z_I48.json"), ("m", P1 / "gain/clean_bhm_m_z_I48.json"),
             ("h", P1 / "gain/clean_bhm_h_z_I48.json")]:
    g = json.loads(f.read_text())
    assert g["target"] == t
    dims[t] = (g["dims"], rel(f))
assert dims["b"][0] == gamma["noise_floor"]["all folds"][1]["dims"]
add("DataDimB", dims["b"][0], f"{dims['b'][1]} dims")
add("DataDimM", dims["m"][0], f"{dims['m'][1]} dims")
add("DataDimH", dims["h"][0], f"{dims['h'][1]} dims")
# ECG-FM (secondary analysis): embedding size and the principal components of stable-pair changes it is reduced to
fm_meta = json.loads((OUT / "fm" / "ecgfm_emb.json").read_text())
with np.load(OUT / "fm" / "gate" / "proj_raw64.npz") as proj:
    w_shape = proj["W"].shape                                   # loadings only, (embedding size, components)
assert w_shape == (fm_meta["emb_dim"], 64)
add("DataDimFM", fm_meta["emb_dim"], "outputs/fm/ecgfm_emb.json emb_dim (ECG-FM pretrained checkpoint, mean-pooled "
    "final-layer output)")
add("DataDimFMPC", w_shape[1], "outputs/fm/gate/proj_raw64.npz W.shape[1] (raw64, the primary variant: centred PCA of "
    "the embedding changes of the stable usable between-episode pairs of folds 0-9; plan rev. 20, 'PCA')")
# m's PR: missing where the device reports no P onset, filled with the median (gonogo/part1/measurements.py:110-111)
mlog = P1 / "measurements.log"
(pr_missing,) = [float(x) for x in re.search(r"missing \(cross-stay ECGs\):.*?\bpr ([\d.]+)", mlog.read_text()).groups()]
(pr_median,) = [float(x) for x in re.search(r"valid ECGs, percentiles 1/50/99:.*?\bpr [\d.]+/([\d.]+)/", mlog.read_text()).groups()]
assert pr_median == int(pr_median)
mpy = (REPO / "gonogo/part1/measurements.py").read_text()
assert 'm[k] = m[k].fillna(m[k].median() if k == "pr" else m[k].mean())' in mpy, "PR fill rule changed"
add("DataPRMissingShare", pct(pr_missing), f"{rel(mlog)} ('missing (cross-stay ECGs): ... pr {pr_missing}'), % of ECGs")
add("DataPRMedian", int(pr_median), f"{rel(mlog)} (median PR, ms: the value that fills a missing PR)")

# ---------------------------------------------------------------- write the numbers file
NUMBERS.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "% =============================================================================",
    "% Numbers of the Data section (sections/02_data.tex) and of tables/data_recording_route.tex.",
    "% GENERATED by paper/scripts/make_data_numbers.py from aggregate outputs and read-only pair counts; do not edit.",
    f"% Frozen label sets: outputs/phase05/freeze/label_sets.json, SHA-256 {sha}.",
    "% \\DataTODO marks a number the plan states but no output holds (see the source comment).",
    "% =============================================================================",
    "\\providecommand{\\DataTODO}[1]{\\textcolor{red}{\\textbf{[#1?]}}}",
    "",
]
w = max(len(n) for n, _, _ in macros)
for name, value, source in macros:
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}" + " " * (w - len(name) + 1) + f"% {source}")
NUMBERS.write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- write the table
TABLE.parent.mkdir(parents=True, exist_ok=True)
rows = []
for code, key, label in ROUTE_CODES:
    rows.append(f"{code} {label} & \\DataRoute{key}ResolvedED & \\DataRoute{key}ResolvedAdm & "
                f"\\DataRoute{key}ResolutionOR{{}} \\DataRoute{key}ResolutionCI & \\DataRoute{key}OnsetOR \\\\")
table = r"""% GENERATED by paper/scripts/make_data_numbers.py from outputs/gonogo_part1/recording_route.json; do not edit.
% Values are the \DataRoute* macros of numbers/data_numbers.tex.
\begin{table}[t]
\caption{Recording route of four chronic cardiac codes on between-episode pairs. \emph{Resolved}: share of pairs
whose earlier encounter carries the code and whose later encounter does not, when the later encounter is an
ED-only stay or an admission (ECG recorded during the admission, the reference category). \emph{OR}: odds ratio of
an ED-only later encounter against an admission, for resolution (with 95\% CI, patient-clustered) and for onset (code
absent at the earlier encounter, present at the later one). Logistic models adjust for the earlier setting, the
time gap, age, sex and a change of coding system. ED visits that led to an admission carry hospital codes and
behave like admissions (resolution OR \DataRouteEDAdmORMin--\DataRouteEDAdmORMax). IHD: ischemic heart disease;
AF: atrial fibrillation.}
\label{tab:data-recording-route}
\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Resolved (\%)} & \multicolumn{2}{c}{OR, ED-only vs.\ admission} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Code & ED-only & Adm. & Resolution [95\% CI] & Onset \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
TABLE.write_text(table)

# ---------------------------------------------------------------- report
print(f"frozen label_sets.json SHA-256 OK ({sha[:12]}...)")
print(f"wrote {rel(NUMBERS)} ({len(macros)} macros, {len(missing)} placeholders) and {rel(TABLE)}")
print(f"ambiguous ({len(ambiguous)}): {', '.join(ambiguous)}; venous above threshold: {', '.join(venous)}")
print(f"validation controls: {', '.join(frozen['validation_c1'])}")
print(f"positive-control clean onsets: {onsets_pos}")
print(f"switch changes onsets of: {', '.join(changed)}")
print(f"pair accounting: {json.dumps(acc)}")
for name, value, source in macros:
    print(f"  \\{name:<34} {value:<40} {source}")
if missing:
    print("\nPLACEHOLDERS (no output holds these numbers):")
    for name, what, plan_value, plan_ref in missing:
        print(f"  \\{name:<34} {what:<28} plan value {plan_value} ({plan_ref})")
sys.exit(0)
