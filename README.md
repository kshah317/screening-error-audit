# Group-Level Error Audit of LLM Name Matching for Sanctions and PEP Screening

This repository holds the code, the frozen analysis plan, aggregate result tables and figures for the paper below.

> Kasim Shah. *Evaluating Group-Level Disparities in LLM Name Matching for Sanctions and PEP Screening.* Accepted for oral presentation at FinFM, Foundation Models and Generative AI for Finance, a workshop at AAAI-27, Montréal, 2027. Non-archival.

## The question

Banks screen customers and payments against sanctions and PEP lists, and large language models are now used for the name-matching step. A single accuracy score can hide errors that fall more often on some groups of people. The study asks whether LLM errors on real labelled pairs concentrate on particular recorded-country groups or name scripts.

## What the study did

Four LLMs and a Jaro–Winkler baseline were tested on 4,324 person pairs from the public OpenSanctions pairs file. The hypotheses, sample, prompts and tests were frozen before any model output was seen. Every later change is logged in the plan, and post-hoc work is labelled as such.

False matches concentrated on records coded to Sub-Saharan Africa alone. A post-hoc decomposition associates most of that gap with the source lists the pairs come from and with namesakes in PEP databases. Missed matches were equivalent across groups in absolute terms but not on a relative scale. Only 11 pairs required transliteration, so that question could not be tested.

## Data

Records are not redistributed. The corpus is the OpenSanctions pairs file of 9 December 2025 (`pairs-20251209.json.gz`, MD5 `53e74afc41650d0d40bb11d821b7434d`), released under CC BY-NC 4.0. The file `sample/pair_index.tsv` identifies every sampled pair by its line number in that file, so the sample can be rebuilt exactly.

## Layout

| Path | Contents |
|---|---|
| `docs/analysis_plan_frozen.md` | Analysis plan frozen before any model output, with the change log (changes 1 to 8) |
| `code/audit_groups.py`, `code/audit_groups_lib.py` | Recorded-country group mapping from the `nationality`, `country` and `citizenship` fields |
| `code/sample_pairs.py` | Person-disjoint stratified sampler (seed 20261120) |
| `code/prompts.py` | Prompts P1 and P2 and the JSON output schema |
| `code/run_llm.py` | Model runner with a cost guard; the API key is read from a local `.env` file and never logged |
| `code/baseline_jw.py` | Jaro–Winkler baseline at a threshold of 0.90 |
| `code/analyze.py` | Pre-specified analysis |
| `code/posthoc_source*.py` | Post-hoc source-list decomposition |
| `code/escalation_capture.py` | Share of errors inside the 25 to 75 escalation band |
| `code/make_figures.py`, `code/make_tables.py` | Figures and tables for the first results |
| `code/v3/` | Post-hoc runs and statistics added in review (field ablation, test-retest rerun, all Sub-Saharan negatives, Firth and standardised risk differences, rate-ratio equivalence, calibration and cost), with the final figure and table scripts |
| `sample/pair_index.tsv` | The 5,230 sampled pairs with split, group, script, label, namesake and birth-date flags |
| `results/` | Aggregate tables only (`v1_corrected`, `v1_as_registered`, `v1_posthoc_source`, `v3_posthoc`) |
| `figures/` | Figures as they appear in the paper |

## Reproducing the results

1. Download the corpus file into `data/`.
2. Run `python code/sample_pairs.py` and check the selected lines against `sample/pair_index.tsv`.
3. Run `python code/run_llm.py` for each model (this requires API credit) and `python code/baseline_jw.py`.
4. Run `python code/analyze.py results/v1_corrected --exclude-noname` for the reported analysis, or omit the flag for the as-registered analysis.
5. Run the post-hoc scripts in `code/` and `code/v3/`, then the figure and table scripts.

The models are hosted services, so later model versions or provider changes may shift individual decisions. In a rerun of 200 pairs, decisions agreed on 99 to 100 percent of pairs for every model.

Requirements are Python 3.10, numpy, scipy, pandas, matplotlib and rapidfuzz.
