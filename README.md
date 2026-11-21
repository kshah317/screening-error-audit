# Group-level error audit of LLM sanctions name matching (anonymous review copy)

Code, frozen analysis plan, aggregate result tables and figures for the submitted paper. Records are not redistributed; the corpus is the public OpenSanctions pairs file of 2025-12-09 (CC BY-NC 4.0, `pairs-20251209.json.gz`, MD5 `53e74afc41650d0d40bb11d821b7434d`).

## Layout
- `docs/analysis_plan_frozen.md` — analysis plan frozen before any model output was seen, with the change log (changes 1–7).
- `code/audit_groups.py`, `code/audit_groups_lib.py` — recorded-country group mapping (ISO codes in `nationality`, `country`, `citizenship`).
- `code/sample_pairs.py` — person-disjoint stratified sampler (seed 20261120). Rebuilds `sample/sample_records.jsonl` from the corpus file placed in `data/`.
- `code/prompts.py` — prompts P1 and P2 and the JSON output schema.
- `code/run_llm.py` — model runner with cost guard (reads an API key from `.env`, never logged).
- `code/baseline_jw.py` — Jaro–Winkler baseline (rapidfuzz), threshold 0.90.
- `code/analyze.py` — pre-specified analysis; `python code/analyze.py results/v1_corrected --exclude-noname` (corrected) or without the flag (as registered).
- `code/posthoc_source*.py` — **post-hoc** source-list decomposition.
- `code/escalation_capture.py` — share of errors inside the 25–75 escalation band.
- `code/make_figures.py`, `code/make_tables.py` — figures and tables.
- `sample/pair_index.tsv` — the 5,230 sampled pairs by line number in the corpus file, with split, group, script, label, namesake and both-DOB flags, and left/right swap.
- `results/` — aggregate tables (`v1_corrected`, `v1_as_registered`, `v1_posthoc_source`).

## Reproduce
1. Download the corpus file into `data/`.
2. `python code/sample_pairs.py` and check the lines against `sample/pair_index.tsv`.
3. `python code/run_llm.py ...` per model (requires API credit), `python code/baseline_jw.py`.
4. `python code/analyze.py results/v1_corrected --exclude-noname`; then the post-hoc scripts and figure scripts.

Requirements: Python 3.10, numpy, scipy, pandas, matplotlib, rapidfuzz.
