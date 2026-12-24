"""
Numbers of the Encoder Appendix
===============================
Writes paper/numbers/encoder_numbers.tex: one \\newcommand per number of appendix/encoder.tex (Appendix C) that no
other numbers file defines, each with its source. The distance ratios of Section 6.4 are reused there as
\\FindingsDist* macros and not repeated here.

Every number is read from a stored output, from the training configuration of h's run, from the code that fixed an
objective, or from the analysis plan; nothing is estimated. Beyond parsing, the script only counts parameters of a
stored checkpoint, converts samples to seconds at 500 Hz, and rounds. Stated relations (the sanity bar equals h's
probe minus the tolerance; which candidate qualifies; that both single-recording encoders fail the bar) are asserted,
so the script fails if an output changes.

  runs/runs/20261019/182223/646e2795c834/hparams.yaml          h's training configuration (run 20261019/182223)
  runs/runs/20261019/182223/646e2795c834/checkpoints/pretrain_zeroactions.ckpt   the exported checkpoint (epoch,
                                                                parameter counts)
  src/dataset/dataset.py                                        folds <= 17 train, 18 validation
  stable_pretraining/optim/lr_scheduler.py (installed package)  LinearWarmupCosineAnnealing: warmup 1% of the steps
  scripts/pretrain.py                                           SINGLE_AUG (views), INTRA (segment windows)
  outputs/gonogo_part1/h_zeroactions_memorization.json         h's relative pair distance by fold group
  outputs/phase05/5_diag_g/probe.json, shortcut.json            common clean probe and retrieval (h, view encoder,
                                                                random init)
  outputs/phase05/6_intra_report/report.json                    the same for the segment encoder; the frozen bar
  outputs/phase05/4b_rev8/results.json                          folds 0-9: b, h, [h; b]
  outputs/phase05/10_0.5a_b/intra_folds0_9/results.json         folds 0-9: segment encoder, [segment; b] (exploratory)
  outputs/phase05/10_0.5a_b/folds10_19/results.json             folds 10-19: b's count (reporting, not selection)
  gonogo/go_no_go_plan.md                                       sanity rule, decision rule, earlier metric (2 -> 3)

Usage (from the repository root, with the project env): python -I paper/scripts/make_encoder_numbers.py
"""

import json
import re
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs"
P05 = OUT / "phase05"
PAPER = REPO / "paper"
NUMBERS = PAPER / "numbers" / "encoder_numbers.tex"
PLAN = REPO / "gonogo" / "go_no_go_plan.md"
RUN = REPO / "runs" / "runs" / "20261019" / "182223" / "646e2795c834"
HZ = 500          # MIMIC-IV-ECG sampling rate (src/models/vit1d.py docstring: patch_size=25 is 50 ms at 500 Hz)
SAMPLES = 5000    # 10 s recordings (plan, diagnosis of g, step 1c: "10 s at 500 Hz with no crop")

macros = []        # (name, value, source)
missing = []       # (name, what)


def rel(p):
    return str(Path(p).relative_to(REPO))


def add(name, value, source):
    assert re.fullmatch(r"Encoder[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in {m[0] for m in macros}, f"duplicate macro {name}"
    macros.append((name, str(value), source))


def todo(name, what, source):
    add(name, f"\\TODO{{{what}}}", f"PLACEHOLDER: {source}")
    missing.append((name, what))


def num(x, d):
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def load(p):
    return json.loads(Path(p).read_text())


plan = PLAN.read_text()

# ================================================================ h: architecture and training (hparams.yaml)
hp_path = RUN / "hparams.yaml"
hp = yaml.safe_load(hp_path.read_text())
src = rel(hp_path)
assert hp["backbone"] == "vit1d" and hp["use_actions"] is False and hp["pair_types"] == ["cross_stay"]
assert hp["embedding_dim"] == 256
vit = hp["vit"]
add("EncoderPatchSamples", vit["patch_size"], f"{src} vit.patch_size")
add("EncoderPatchMs", round(1000 * vit["patch_size"] / HZ), f"{src} vit.patch_size at {HZ} Hz")
assert SAMPLES % vit["patch_size"] == 0
tokens = SAMPLES // vit["patch_size"]
assert f"of the {tokens} tokens" in plan                       # plan, intra retrain: "112 of the 200 tokens"
add("EncoderTokens", tokens, f"{SAMPLES} samples (10 s at {HZ} Hz) / vit.patch_size; plan states 'of the {tokens} tokens'")
add("EncoderWidth", vit["dim"], f"{src} vit.dim")
add("EncoderDepth", vit["depth"], f"{src} vit.depth")
add("EncoderHeads", vit["num_heads"], f"{src} vit.num_heads")
add("EncoderPredHidden", hp["predictor_hidden_dim"], f"{src} predictor_hidden_dim (DynamicsPredictor, src/models/dynamics.py)")
add("EncoderLambda", hp["lambda_reg"], f"{src} lambda_reg")
add("EncoderSlices", f"{hp['n_slices']:,}", f"{src} n_slices (SlicedEppsPulley, src/models/dynamics.py)")
assert hp["lr"] == 1e-3
add("EncoderLR", "$10^{-3}$", f"{src} lr (AdamW, scripts/pretrain.py)")
add("EncoderWD", hp["weight_decay"], f"{src} weight_decay")
add("EncoderBatch", f"{hp['batch_size']:,}", f"{src} batch_size")
add("EncoderEpochs", hp["max_epochs"], f"{src} max_epochs")
add("EncoderSeed", hp["seed"], f"{src} seed")
add("EncoderWarmupPct", 1, "scripts/pretrain.py scheduler 'LinearWarmupCosineAnnealing'; stable_pretraining/optim/lr_scheduler.py "
    "defaults: peak_step = 1% of the estimated steps, start_factor 0.01, cosine to end_lr 0")
dataset_py = (REPO / "src" / "dataset" / "dataset.py").read_text()
assert '"fold <= 17" if split == "train" else ("fold = 18" if split == "val" else "fold = 19")' in dataset_py
add("EncoderTrainFolds", "0--17", "src/dataset/dataset.py line 65 (train split: fold <= 17)")
add("EncoderValFold", 18, "src/dataset/dataset.py line 65 (val split: fold = 18)")

# ---------------------------------------------------------------- the exported checkpoint
ck_path = RUN / "checkpoints" / "pretrain_zeroactions.ckpt"
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
src = rel(ck_path)
assert ck["epoch"] == 339 and "epoch 339 of 405" in plan
add("EncoderSelectedEpoch", ck["epoch"], f"{src} epoch (ModelCheckpoint on val/loss; plan: 'epoch 339 of 405')")
sd = ck["state_dict"]
n_enc = sum(v.numel() for k, v in sd.items() if k.startswith("backbone."))
n_pred = sum(v.numel() for k, v in sd.items() if k.startswith("projector.pred."))
assert n_enc == 865_320 and n_pred == 919_296
add("EncoderParams", f"{n_enc / 1e6:.2f}", f"{src} parameters under backbone.* ({n_enc:,}; ViT1d docstring: 0.87M)")
add("EncoderPredParams", f"{n_pred / 1e6:.2f}", f"{src} parameters under projector.pred.* ({n_pred:,})")

# ---------------------------------------------------------------- memorization check of h's training pairs
mp = OUT / "gonogo_part1" / "h_zeroactions_memorization.json"
mem = load(mp)
src = rel(mp)
add("EncoderRelDistTrain", num(mem["train folds <= 17, stable"]["rel_dist_mean"], 2),
    f"{src} 'train folds <= 17, stable' rel_dist_mean (||h_t+1 - h_t||^2 / E||h_i - h_j||^2)")
add("EncoderRelDistTest", num(mem["test fold 19, stable"]["rel_dist_mean"], 2), f"{src} 'test fold 19, stable' rel_dist_mean")

# ================================================================ single-recording encoders: objectives
pre = (REPO / "scripts" / "pretrain.py").read_text()
assert 'SINGLE_AUG = {"shift": 250, "scale": 0.05, "noise": 0.05, "mask": 250}' in pre
assert 'INTRA = {"target_patches": 80, "gap_patches": 4}' in pre
add("EncoderViewAmp", 5, "scripts/pretrain.py SINGLE_AUG scale 0.05 (one global amplitude factor, +-5%)")
add("EncoderViewShift", num(250 / HZ, 1), f"scripts/pretrain.py SINGLE_AUG shift 250 samples at {HZ} Hz")
add("EncoderViewNoise", 5, "scripts/pretrain.py SINGLE_AUG noise 0.05 (of each lead's SD)")
add("EncoderViewMask", num(250 / HZ, 1), f"scripts/pretrain.py SINGLE_AUG mask 250 samples at {HZ} Hz")
add("EncoderSegTarget", round(80 * vit["patch_size"] / HZ), "scripts/pretrain.py INTRA target_patches 80 (x 25 samples at 500 Hz)")
add("EncoderSegGap", num(4 * vit["patch_size"] / HZ, 1), "scripts/pretrain.py INTRA gap_patches 4 (x 25 samples at 500 Hz)")

# ================================================================ sanity rule: common clean probe, retrieval
pp = P05 / "5_diag_g" / "probe.json"
probe = load(pp)
rp = P05 / "6_intra_report" / "report.json"
rep = load(rp)
sp = P05 / "5_diag_g" / "shortcut.json"
sc = load(sp)
p_h, p_view, p_rand = (probe[k]["test_macro_auroc"] for k in ("zeroactions", "single_last", "random_init"))
p_seg = rep["offline_probe"]["test_macro_auroc"]
bar = rep["bar"]
assert rep["h_offline_probe_frozen"] == p_h and abs(bar - (p_h - 0.05)) < 1e-9
assert p_view < bar and p_seg < bar and rep["sanity"].startswith("training failed")
assert probe["zeroactions"]["codes_scored"] == rep["offline_probe"]["codes_scored"]
add("EncoderProbeTol", "0.05", "gonogo/go_no_go_plan.md, sanity rule (revision 9): probe AUROC within 0.05 of h")
add("EncoderProbeBar", num(bar, 3), f"{rel(rp)} bar (h's offline probe minus 0.05, frozen 9 Nov 2026)")
add("EncoderProbeH", num(p_h, 3), f"{rel(pp)} zeroactions test_macro_auroc (fold 19)")
add("EncoderProbeView", num(p_view, 3), f"{rel(pp)} single_last test_macro_auroc (fold 19, last checkpoint)")
add("EncoderProbeSegment", num(p_seg, 3), f"{rel(rp)} offline_probe test_macro_auroc (fold 19, last checkpoint)")
add("EncoderProbeRandom", num(p_rand, 3), f"{rel(pp)} random_init test_macro_auroc (untrained ViT)")
add("EncoderProbeCodes", probe["zeroactions"]["codes_scored"], f"{rel(pp)} codes_scored (macro AUROC)")
rr = rep["retrieval_and_rank"]
assert rr["h"]["same_patient_top1"] == sc["h"]["same_patient_top1"] and rep["same_items_as_step3"]
add("EncoderRetrN", f"{sc['n']:,}", f"{rel(sp)} n (held-out fold-19 items, the same for every encoder)")
add("EncoderRetrH", num(sc["h"]["same_patient_top1"], 3), f"{rel(sp)} h same_patient_top1")
add("EncoderRetrView", num(sc["g_last"]["same_patient_top1"], 3), f"{rel(sp)} g_last same_patient_top1")
add("EncoderRetrSegment", num(rr["intra_last"]["same_patient_top1"], 3), f"{rel(rp)} retrieval_and_rank.intra_last same_patient_top1")
rid = [sc["h"]["recording_id_top1"], sc["g_last"]["recording_id_top1"], rr["intra_last"]["recording_id_top1"]]
add("EncoderRecIDMin", num(min(rid), 3), f"{rel(sp)}, {rel(rp)} recording_id_top1, minimum over h, view and segment encoders "
    f"({', '.join(f'{x:.3f}' for x in rid)}; chance {sc['h']['chance_top1']})")

# ================================================================ choice on folds 0-9 (Ledoit-Wolf, clean subset)
sel_p = P05 / "4b_rev8" / "results.json"
sel = load(sel_p)
seg_p = P05 / "10_0.5a_b" / "intra_folds0_9" / "results.json"
seg = load(seg_p)
for d in (sel, seg):
    assert d["folds"]["A"] == "0-4" and d["folds"]["B"] == "5-9" and d["metrics"]["lw"] == "primary"
S, G = sel["summary"]["lw"]["clean"], seg["summary"]["lw"]["clean"]
assert S["b"] == G["b"]                                         # b is the same estimate in both files
assert [k for k, v in {**S, **G}.items() if v["qualifies_3_of_5"]] == ["b"]
for key, name, d, p in (("b", "B", S, sel_p), ("h", "H", S, sel_p), ("[h; b]", "HB", S, sel_p),
                        ("intra", "Seg", G, seg_p), ("[intra; b]", "SegB", G, seg_p)):
    add(f"EncoderSel{name}Count", d[key]["n_lower_above_0"], f"{rel(p)} summary.lw.clean['{key}'].n_lower_above_0 (of 5)")
    add(f"EncoderSel{name}Median", num(d[key]["median_psi2"], 2), f"{rel(p)} summary.lw.clean['{key}'].median_psi2")
lo44 = sel["results"]["lw"]["clean"]["b"]["I44"]["ci95"][0]
assert 0 < lo44 < 0.05
add("EncoderSelBIFortyFourLo", num(lo44, 2), f"{rel(sel_p)} results.lw.clean.b.I44.ci95[0] (b's third qualifying control)")
assert "it changed whether b qualified (2 → 3 of 5)" in plan
add("EncoderSelBEarlier", 2, "gonogo/go_no_go_plan.md 0.5a, revision-7 note: the metric change made after the folds-0-9 "
    "references had been seen 'changed whether b qualified (2 → 3 of 5)'")
rep_p = P05 / "10_0.5a_b" / "folds10_19" / "results.json"
R = load(rep_p)
assert R["folds"]["A"] == "10-14" and R["folds"]["B"] == "15-19"
add("EncoderReportBCount", R["summary"]["lw"]["clean"]["b"]["n_lower_above_0"],
    f"{rel(rep_p)} summary.lw.clean.b.n_lower_above_0 (folds 10-19, which the choice did not use)")

# ---------------------------------------------------------------- write the numbers file
NUMBERS.parent.mkdir(parents=True, exist_ok=True)
w = max(len(n) for n, _, _ in macros) + 14
lines = ["% GENERATED by paper/scripts/make_encoder_numbers.py; do not edit. One macro per number of",
         "% appendix/encoder.tex that no other numbers file defines, each with its source. Placeholders are \\TODO.", "",
         "\\providecommand{\\TODO}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}", ""]
for n, v, s in macros:
    defn = "\\newcommand{\\" + n + "}{" + v + "}"
    lines.append(f"{defn.ljust(w)}% {s}")
NUMBERS.write_text("\n".join(lines) + "\n")
print(f"wrote {rel(NUMBERS)} ({len(macros)} macros)")
for n, what in missing:
    print(f"  TODO \\{n}: {what}")
