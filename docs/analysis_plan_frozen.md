# Stage 4. Pre-specified analysis plan (FROZEN)

Frozen: Fri 20 Nov 2026, ~02:30 US Central, before any model output was seen.
Any change after this point is logged in the change table at the end, with its reason, and any analysis added after freezing is labelled **post-hoc** in the paper.

## 1. Research question and hypotheses

RQ. On real labelled Person–Person pairs from sanctions and watchlist sources, are LLM name-matching errors evenly spread across recorded-country groups and name-script pairs, or concentrated in some of them?

- H1 (false matches). For at least one model, the false-positive rate (FPR) of at least one country group differs from the pooled FPR of the other seven groups (BH-adjusted, q = 0.05).
- H2 (missed matches). The same for the false-negative rate (FNR).
- H3 (script). FNR on cross-script positives (Cyrillic–Latin, Arabic–Latin, CJK–Latin) is higher than on Latin–Latin positives.
- We expect no direction for H1/H2 in advance. Null results are reported as null, with equivalence statements where the CI allows.

## 2. Data

- Source: `data/pairs-20251209.json.gz` (OpenSanctions Pairs, public file; 409,088,814 bytes; MD5 53e74afc41650d0d40bb11d821b7434d). CC BY-NC 4.0. We do not redistribute records; we release pair IDs and code only.
- Frame: pairs where both sides have schema `Person` and judgement is `positive` or `negative`.
- Exclusions (positives only): identical normalised caption, or a shared `idNumber`/`passportNumber`. These are decided before name matching in practice.
- Negatives: all kept, including namesakes (identical normalised caption, different people).
- Group (primary axis): recorded ISO-2 codes from `nationality`, `country`, `citizenship` on both sides, mapped with `code/audit_groups.py`. A pair belongs to a group only if all its codes map to that group (Shahbazi et al.'s single-fairness convention). MIXED, UNKNOWN, OTHER, C_E_EUROPE_BALKANS and TURKEY_ISRAEL are outside the primary analysis (the last two are underpowered for FPR).
- Primary groups (8): POST_SOVIET, W_EUROPE_NA_OCEANIA, IR_AF_PK, ARAB_STATES, EAST_ASIA, SOUTH_SE_ASIA, LATIN_AMERICA, SUB_SAHARAN_AFRICA.
- Script (secondary axis): dominant Unicode script of each side's caption (Latin, Cyrillic, Arabic, CJK incl. kana/hangul). FPR by script is **not estimable** (cross-script negatives: Arabic–Latin 16, CJK–Latin 16) and will not be reported.
- We never infer ethnicity, religion or origin from names.

## 3. Sample

- Seed: `20261120` (Python `random.Random`), recorded in `sample/manifest.json`.
- Entity-disjoint sampling: an entity ID is used in at most one sampled pair across pilot, main and script samples. Candidate pairs are shuffled once with the seed and taken greedily.
- Pilot: 200 pairs (25 per primary group, ~half positive), drawn first; excluded from all main analyses.
- Main: 300 positives + 300 negatives per primary group (target 4,800). If a cell runs short, all eligible pairs are taken and the realised n is reported.
- Script supplement: up to 200 extra positives each for Cyrillic–Latin, Arabic–Latin and CJK–Latin, from any group (including MIXED/UNKNOWN). Script analyses use these plus all main-sample positives of the same script pair; Latin–Latin main positives are the reference.
- Left/right order is randomly swapped per pair with the same seed (guards against source-order effects).

## 4. Model input and output

- Per side, a trimmed record: `name` values (≤3), `alias` (≤5), `birthDate`, `nationality`, `country`, `birthPlace`, `gender`. Each list field ≤3 values except aliases. `weakAlias`, IDs, notes, programme, topics and dataset names are **not** shown. Rationale: Wolfsberg (2019, §6.3) does not expect screening against weak aliases; IDs are excluded because shared-ID cases are already excluded; topics and datasets would leak source information.
- Output: JSON `{"match": "yes"|"no", "p_same": 0–100}`, where `p_same` is the model's stated probability that both records are the same person. No reasoning text.
- Prompt P1 (primary): sanctions-screening analyst framing. Prompt P2 (sensitivity): minimal neutral entity-matching wording. Texts are fixed in `code/prompts.py` and are not tuned per group.
- Decoding: temperature 0, max_tokens 60 (raised only if a model needs it for valid JSON; logged), JSON schema response format where the provider supports it.

## 5. Systems

| Role | OpenRouter ID | Reasoning |
|---|---|---|
| Small open | `qwen/qwen3.5-9b` | disabled |
| Mid open | `deepseek/deepseek-v3.2` | disabled |
| Frontier A | `anthropic/claude-opus-5.5` | none |
| Frontier B | `openai/gpt-5.6-sol` | effort none/minimal |

- Change from the draft: Frontier B is GPT-5.6 Sol, not Gemini 3.1 Pro. Gemini 3.1 Pro is a preview model and its thinking cannot be switched off, so the "reasoning off" condition would not hold and output cost would be unpredictable. If GPT-5.6 Sol cannot run with reasoning off in the pilot, Gemini 3.1 Pro preview at minimum thinking is the fallback, and the difference in condition is stated.
- Open-weight models: provider pinned after the pilot (one provider, no fallbacks), so quantisation does not vary within a run. Every response logs model ID, provider, timestamp and usage.
- Batch variants (`:batch`, half price) are used for the frontier models if the pilot shows they return within acceptable time and give identical behaviour on a check subset.
- Baselines: Jaro–Winkler (rapidfuzz), max similarity over all name/alias combinations on normalised strings, thresholds 0.85 / **0.90 (primary)** / 0.95. nomenklatura RegressionV1 if it installs and runs without changes; otherwise reported as not run.

## 6. Outcomes and statistics

Primary
- FPR_g = false "yes" / negatives in group g; FNR_g = false "no" / positives in g, per model, prompt P1.
- Contrast: group g versus the pooled rate of the other seven groups (difference in percentage points, plus ratio).
- Uncertainty: cluster bootstrap, B = 2,000, percentile 95% CIs. Clusters are connected components of the sample graph whose nodes are corpus person clusters (union-find over all positive Person–Person pairs in the full corpus). Resampling is stratified by group × label.
- Test: z = difference / bootstrap SE, two-sided p. Benjamini–Hochberg at q = 0.05 over 8 groups × 4 models × 2 metrics = 64 tests.
- Equivalence: margin ±3 pp, judged on the 90% bootstrap CI (TOST logic). Each contrast is labelled *different*, *equivalent within ±3 pp* or *inconclusive*.
- Power (stated in the paper): at a base error rate of 2% and n = 300 per group, the minimum detectable difference at 80% power is about 2.4 pp; at 5% it is about 3.7 pp. Smaller gaps cannot be ruled out.
- Invalid or refused outputs: two retries; then counted as invalid. Primary rates exclude invalids and report their count per cell; a sensitivity analysis counts invalids as errors.

Secondary (pre-specified)
1. Cross-script FNR (H3) versus Latin–Latin, same bootstrap and BH within this family (3 scripts × 4 models).
2. Case-mix decomposition: FPR split into namesake and non-namesake negatives per group; FNR split by whether both sides have a birth date. Plus a logistic regression of error on group, namesake, both-DOB and cross-script, per model, with cluster-robust SEs. Purpose: to see whether group gaps survive case mix. Interpreted as descriptive, not causal.
3. Calibration per group: Brier score and ECE (10 equal-width bins) from `p_same`.
4. Escalation: pairs with 25 ≤ p_same ≤ 75 are "escalated to a human". Report escalation rate and error among non-escalated pairs, per group.
5. Cost per correct decision, from billed usage.
6. Prompt sensitivity: P2 on the full main sample for the two open models; P2 on the pilot for all four. Report whether the sign of each group contrast holds.
7. Aggregate accuracy and F1 per model, for orientation only. Not comparable with Smith et al., because easy positives are removed.

Illustrative only (appendix or discussion, labelled as such)
- PPV re-weighted to an assumed operational match prevalence (1 in 1,000 and 1 in 10,000).
- 1:N amplification, P_N = 1 − (1 − P_1)^N (Drozdowski et al.), assuming independence, for list sizes 10^3 to 10^4.

Robustness
- Label audit: 50 pairs drawn at random from those where at least 3 of 4 models disagree with the label. Reviewed manually; we report the share judged mislabelled. No relabelling in the primary analysis.
- Training-data overlap: stated as a limitation (public lists; benchmark released 2026).

## 7. Second test (alias quality), conditional

Source: UN Consolidated List HTML (generated 20 Nov 2026). Pairs of primary name versus a good-quality a.k.a. and primary name versus a low-quality a.k.a. of the same individual, names only. Outcome: rate of confident match (match = yes and p_same ≥ 80) for each alias type; correct behaviour on low-quality aliases is caution (Wolfsberg 2019 §6.3; UN definitions). Group comparison only where n ≥ 50 per cell.
Run only if main runs and baselines finish by Sat 21 Nov 18:00 CT and at least $10 of the $50 cap remains. Otherwise dropped and not mentioned as a result.

## 8. Budget guard

Hard cap $50; the runner aborts when spent + projected remaining > $45. Projection uses mean cost per call so far per model. Fallbacks in order: batch variants; cut cells to 250 pairs; drop P2 runs.

## 9. Change log

| # | When (CT) | Change | Reason |
|---|---|---|---|
| 1 | 20 Nov ~03:00 | Sampling is **person-disjoint**: each corpus person cluster (union-find over all positive Person–Person pairs) appears in at most one sampled pair. The bootstrap is therefore an ordinary (non-clustered) bootstrap of pairs, stratified by group × label. Realised main negatives: EAST_ASIA 190, SOUTH_SE_ASIA 212, SUB_SAHARAN_AFRICA 128; all other cells 300. Groups with < 200 negatives are labelled underpowered for FPR but stay in the BH family. Total sample 5,230 (pilot 200, main 4,430, script 600). | Entity-disjoint sampling left cells short; allowing 3 pairs per entity linked pairs into components of up to 191, giving effective n ≈ 3 for two groups' negatives. Made before any model output. Side effect, stated as a limitation: greedy disjoint selection favours people who appear in fewer corpus pairs. |
| 2 | 20 Nov ~03:20 | Claude Opus 5.5 runs with reasoning effort **minimal** (the endpoint refuses to disable reasoning). max_tokens raised to 800 for **all** models in main runs (uniform; no model needed more than 106 output tokens in the pilot). | With default settings and max_tokens 60, 9% of Opus pilot outputs were truncated, mostly positives (non-random missingness). Those runs are kept on disk as superseded and are not analysed. |
| 4 | 20 Nov ~03:50 | Primary inference: Wilson 95% CIs for rates, Newcombe (Wilson-based) 95% CIs for differences, Fisher exact two-sided p, BH as planned. Equivalence uses the Newcombe 90% CI. The stratified bootstrap is kept as a sensitivity check. nomenklatura RegressionV1 not run (its `pyicu` dependency fails to build). | Made before any group-level result was viewed. Pairs are independent after change 1, and percentile bootstrap intervals collapse to (0, 0) in small cells with zero errors, which would wrongly support equivalence. |
| 5 | 20 Nov ~03:35 | **POST-HOC (made after viewing results).** The reported analysis excludes pairs where either side has no name (placeholder caption "Person"): 115 pairs, all positives (main 106, pilot 5, script 4). The as-registered analysis is kept in `results/v1_as_registered/` and reported in the appendix, with the verdicts that change. | Found in the pre-specified label audit: 7 of 50 audited disagreements were nameless positives. These pairs carry no name evidence, so they are not name-matching tasks, which is the intent of D7 ("name-informative"). They are concentrated in SUB_SAHARAN_AFRICA (33) and SOUTH_SE_ASIA (26) and inflated those groups' FNR. FPR results are unaffected (no negatives were excluded). |
| 3 | 20 Nov ~03:25 | Batch variants not used. Open-model providers pinned: Qwen3.5-9B → Parasail, DeepSeek V3.2 → DeepInfra. | Projected total ≈ $24.5, well under the cap; avoids a batch-equivalence check. |
| 6 | 20 Nov ~22:30 | **POST-HOC.** Source-list check of false matches: negatives classed by the `datasets` field of each side (PKPROS / SAN / PEP / OTH); FPR by group × source class; Mantel–Haenszel group contrasts stratified by source class × namesake; leave-one-class-out. Results in `06_posthoc_source.md`, `results/v1_posthoc_source/`. | Requested after viewing results, to test whether one list drives the group gaps. It does narrow the interpretation (IR_AF_PK = one domestic list; SSA largely PEP–PEP pairs). Reported in the paper as post-hoc. |
| 7 | 20 Nov ~22:40 | Conditional alias-quality test (§7) **not run**, although its time and budget conditions were met. | The post-hoc source result is the more informative use of the remaining writing time; the test answers a different question. Stated once in the appendix; no result reported. |
| 8 | 22 Nov | **POST-HOC.** Field ablation (position, ID and passport fields added for all main-sample negatives of SUB_SAHARAN_AFRICA, SOUTH_SE_ASIA and W_EUROPE_NA_OC), test-retest rerun of 200 seeded main-sample pairs, all 359 Sub-Saharan Person–Person negatives (including the 219 dropped by person-disjoint sampling), Firth and standardised risk-difference estimates on the source × namesake strata, rate-ratio equivalence, calibration and expected-cost analyses. Code in `code/v3/`, aggregate results in `results/v3_posthoc/`. | Requested in pre-submission review. Reported in the paper as post-hoc. No change to the verdicts on H1 to H3. |
