# Review checklist

Written for the user, who routes each line to the clinician or the advisor and authors. This file is not for Overleaf.
It lists every CLINICIAN, AUTHORS and VERIFY mark and every TODO in `paper/`, one line each: the section and location, the sentence or field the mark concerns, and the question to answer. Line numbers are those of 2026-12-24 (task 17).
Some hits are not marks and are left out: the header comments that only explain the marks ("Lines marked CLINICIAN need a cardiologist's check"), the generators' docstrings and the `\providecommand{\TODO}` definitions in `numbers/`. No number placeholder (`\TODO` or `\DataTODO` value) is left in any numbers file.

## The clinician (29)

- **Abstract** (`sigconf.tex:98`): the short names "atrial fibrillation and flutter" (I48) and "fluid and electrolyte disorders" (E87). Are these short names right for the two ICD-10 categories?
- **§1, Figure 1 caption** (`sections/01_intro.tex:21`): the later encounter's care setting and acuity change the ECG through clinical events and decide which codes are written. Is this causal structure clinically right?
- **§1, paragraph 2** (`sections/01_intro.tex:29`): "the care setting drives both the ECG change and the coding"; "some codes have established electrical signatures, while for many the link to the ECG is indirect or unknown". Are both fair as background?
- **§1, contributions** (`sections/01_intro.tex:36`): short names for I48 and E87; I45 called "a conduction disorder". Are these names right?
- **§2, Cohort and linkage** (`sections/02_data.tex:21`): an ED-only stay carries the ED discharge diagnoses; an admission, or the ED visit that led to it, carries the hospital discharge diagnoses. Is this how MIMIC-IV-ECG-Ext-ICD assigns diagnoses?
- **§2, How labels are produced** (`sections/02_data.tex:30`): I10, I25, I50 and I48 seldom truly resolve between two encounters, so most "resolutions" into ED-only stays reflect a change of labeling document. Is this plausible, given that I48 can be paroxysmal and heart failure can improve?
- **§2, Figure 2 caption** (`sections/02_data.tex:40`): "chronic cardiac code" for all four codes, and the labeling sources the caption names. Do both hold?
- **§2, provenance paragraph** (`sections/02_data.tex:46`): the setting goes with ECG changes because admitted patients are, on average, more acutely ill. Is this acceptable as stated?
- **§2, Code groups** (`sections/02_data.tex:53`): the names of E87, D64 and D50; the two cited AI-ECG models detect hyperkalemia and anemia from the 12-lead ECG. Are the names and the two claims right?
- **§2, Code groups** (`sections/02_data.tex:54`): the five positive-control signatures (I45 groups conduction disorders that do not all widen the QRS); the nine ambiguous codes as having indirect or uncertain ECG correlates; the abbreviated names (I12, I27, I69, I73, K59, Z96); no direct ECG route for the eleven validation controls (J06 fever; K21 and K59 drugs). Do you agree with each of these?
- **§2, Code groups** (`sections/02_data.tex:55`): I44: AV block prolongs PR, left bundle-branch block widens the QRS; I48: atrial fibrillation replaces P waves with an irregular rhythm, flutter with flutter waves, often at a regular rate; PR and P waves are measured only in m. Are these signatures right?
- **§2, Signal representations** (`sections/02_data.tex:64`): the median-beat features (QRS peak-to-peak amplitude, ST level 70-110 ms and T-wave extreme 150-450 ms after the QRS fiducial) and the machine measurements. Are they described correctly?
- **§3** (`sections/03_problem.tex:17`): the later encounter's care setting and acuity change the ECG through clinical events and decide which codes are written. Is this right?
- **§3** (`sections/03_problem.tex:21`): θ_c is the effect of the recorded episode (diagnosis, treatment and acute state together), not of the disease. Is this reading clinically sound?
- **§4.4** (`sections/04_method.tex:102`): the rotated no-route codes (listed in Appendix B) have no plausible route to the ECG. Does any of them have one?
- **§4.5** (`sections/04_method.tex:119`): the clinical thresholds, 10 bpm of heart rate and 10 ms of QRS width (b's slope-threshold proxy, not the guideline measurement). Are they clinically meaningful, and which source should we cite (candidates: the AHA/ACCF/HRS recommendations on ECG standardization and interpretation, 2007-2009; the 60 and 100 bpm definitions)?
- **§5.4** (`sections/05_validation.tex:83`): J06 and K21 as validation controls. Could J06 raise heart rate through fever, so that its lower bound on halves is an effect rather than residual confounding?
- **§6, Figure 4** (`sections/06_findings.tex:30`): the short clinical names in the map's row labels. Are they right?
- **§6.1** (`sections/06_findings.tex:37`): our clinical reading: paroxysmal and intermittent rhythms (I47, I49) are often absent from the next encounter's resting 10-second ECG, and AV block (I44) acts partly through PR. Is this reading right? The text marks it as untested.
- **§6.1** (`sections/06_findings.tex:41`): E87's onsets may come with acute illness, which the design cannot separate from an electrolyte effect. Is this reasonable?
- **§6.3** (`sections/06_findings.tex:67`): relative T-wave flattening (inferolateral leads) with I50 onsets, beyond what their heart-rate change predicts, stated as an association. Is this plausible?
- **§6.3** (`sections/06_findings.tex:68`): J06 could raise heart rate through fever, stated only as a possibility. Is this acceptable?
- **§6.3** (`sections/06_findings.tex:72`): QRS-duration changes of I44 (+7.6 ms) and I45 (+9.6 ms), and I45's QTc change (+22.8 ms), all missed by b's QRS-width proxy. Are these plausible for the two codes?
- **§7, paragraph 2** (`sections/07_discussion.tex:21`): treatment and acute state accompany onsets (fluid and electrolyte correction in E87; fever or illness in J06); θ_c as the effect of the recorded episode. Is this sound?
- **Limitations** (`sections/08_limitations_ethics.tex:20`): I44 and I45 change QRS duration. Is a change of about 10 ms clinically meaningful?
- **Appendix A** (`appendix/data_details.tex:14`): the names of I82 and I87; venous thrombosis travels with pulmonary embolism, which has ECG signs. Are the names right, and is this why the venous codes need their own group?
- **Appendix A** (`appendix/data_details.tex:19`): the device measurements (fiducial points, Bazett correction); a missing P onset is expected mostly in atrial fibrillation or flutter and some conduction disorders. Are both right?
- **Appendix A, Label provenance beyond Figure 2** (`appendix/data_details.tex:38`): abdominal pain (R10) and headache (R51) as typical ED complaints coded at ED discharge; higher I48 and I50 onset odds across the ICD-9 to ICD-10 switch read as a coding effect. Is this plausible?
- **Appendix D.2** (`appendix/validation_details.tex:62`): the two concentrated effect vectors take I44's QRS-width component and I48's heart-rate and RR-irregularity components. Are these the characteristic ECG features of each code?

## The advisor or authors (12)

- **Title** (`sigconf.tex:63`): \title{TODO: Title}; three domain-first options in the comment at the top of the file. Which title? Pick one of the three or give another (at most 12 words).
- **Authors** (`sigconf.tex:65`): authors, institutions, cities, countries and \shortauthors (TODO placeholders). Who are the authors, in what order, with which affiliations? The track is single-blind.
- **Acknowledgments** (`sigconf.tex:121`): "TODO: funding and thanks.". Which funding and thanks go here?
- **Acknowledgments, GenAI disclosure** (`sigconf.tex:122`): \TODO{assistants and models}. Which assistants and models were used, with versions?
- **Acknowledgments, GenAI disclosure** (`sigconf.tex:122`): \TODO{tasks, for example analysis code, figures, drafting and revising text, literature search}. For which tasks were they used?
- **Acknowledgments, GenAI disclosure** (`sigconf.tex:122`): \TODO{What data the tools could access, and how compliance with the PhysioNet data use agreement was ensured.}. What data could the tools access, and how was the PhysioNet data use agreement respected?
- **Acknowledgments, GenAI disclosure** (`sigconf.tex:124`): the AUTHORS comment's six points. Is "The authors checked every number against the stored outputs" true as written? Does the KDD 2027 call or ACM want the disclosure in the acknowledgments or in its own section?
- **Limitations, ethics paragraph** (`sections/08_limitations_ethics.tex:23`): "collected retrospectively, with the approval of the source's institutional review boards and a waiver of consent". Does this match the MIMIC-IV and MIMIC-IV-ECG documentation? Does any file released with the paper hold individual-level data?
- **§1, paragraph 1** (`sections/01_intro.tex:25`): "as our earlier workshop version \TODO{workshop} did". Was that workshop archival (with proceedings)? The answer decides how the overlap must be declared at submission.
- **§2, last sentence** (`sections/02_data.tex:62`): "The code, the frozen code sets and the aggregate outputs will be released at \TODO{repository URL}." (AUTHORS). Is this release what you intend? Do you confirm that the released aggregates hold no individual-level data?
- **CCS concepts** (`sigconf.tex:100`): the CCSXML block and \ccsdesc lines (TODO comment). Which ACM CCS concepts? Generate them at dl.acm.org/ccs.
- **Rights information** (`sigconf.tex:34`): \setcopyright, \acmDOI, \acmISBN (TODO comment). These are filled in from the KDD '27 rights form after acceptance. The date and venue are already set from the call.

## The user (7)

- **§1, paragraph 1** (`sections/01_intro.tex:23`): \TODO{workshop}. Add the workshop paper's refs.bib entry and replace the placeholder with \citep{<key>}.
- **§2, last sentence** (`sections/02_data.tex:61`): \TODO{repository URL}. Put in the repository URL. A real URL is longer than the placeholder and will probably add a line to §2; offset it in §2.
- **refs.bib** (`refs.bib:166`): lipsitch2010negative, pages={383--388} (VERIFY). Check the pages against the article (Epidemiology 21(3), 2010), then remove the VERIFY comment.
- **§2, Code groups** (`sections/02_data.tex:52`): galloway2019hyperkalemia and kwon2020anemia, "added from memory on 2026-12-22" (VERIFY). This mark is probably stale, since every entry was verified on 2026-12-24. Confirm, then delete it.
- **§4.5** (`sections/04_method.tex:119`): the VERIFY inside this CLINICIAN mark (source of the clinical thresholds). After the clinician names the source, add its refs.bib entry and a citation in §4.5.
- **§6.4, source NOTE** (`sections/06_findings.tex:80`): "cited as mckeen2024ecgfm (refs.bib, % VERIFY)". Stale: the entry was replaced by the published version and verified. Delete "% VERIFY" from the note (the same stale remark is in scripts/make_findings_numbers.py:352).
- **Appendix B, header comment** (`appendix/anchors.tex:10`): "TODO: point them at the deconfounding and assumptions subsections". Stale: anchors.tex no longer references sec:method. Delete the TODO.
