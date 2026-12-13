"""latex fragments for the v3 appendix, generated from results/ (no hand-typed numbers)."""
import json, os, csv, collections, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
ROOT = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.join(ROOT, "v3", "paper")
V3 = os.path.join(ROOT, "results", "v3_posthoc"); PH = os.path.join(ROOT, "results", "v1_posthoc_source")
GL = {"W_EUROPE_NA_OCEANIA": r"W.\ Eur./N.\ Am./Oc.", "POST_SOVIET": "Post-Soviet", "IR_AF_PK": "Iran/Afgh./Pak.",
      "ARAB_STATES": "Arab states", "EAST_ASIA": "East Asia", "SOUTH_SE_ASIA": "South/SE Asia",
      "LATIN_AMERICA": "Latin America", "SUB_SAHARAN_AFRICA": "Sub-Saharan Africa"}
G = list(GL); L4 = ["Qwen3.5-9B", "DeepSeek-V3.2", "Claude-Opus-5.5", "GPT-5.6-Sol"]; S5 = L4 + ["JW-0.90"]
SH = {"Qwen3.5-9B": "Qwen", "DeepSeek-V3.2": "DeepSeek", "Claude-Opus-5.5": "Claude", "GPT-5.6-Sol": "GPT", "JW-0.90": "JW"}
def wr(name, s): open(os.path.join(OUT, name), "w").write(s)
f = lambda x, d=2: f"{x:.{d}f}"
# D1 composition
rows = list(csv.DictReader(open(os.path.join(PH, "t1_composition.tsv")), delimiter="\t"))
cls = ["SAN-SAN", "PEP-PEP", "PKPROS-PKPROS", "PEP-SAN", "OTH-PEP", "OTH-OTH", "OTH-SAN", "OTH-PKPROS", "PKPROS-SAN"]
lab = {"SAN-SAN": "San--San", "PEP-PEP": "PEP--PEP", "PKPROS-PKPROS": "PK--PK", "PEP-SAN": "PEP--San", "OTH-PEP": "Oth--PEP", "OTH-OTH": "Oth--Oth", "OTH-SAN": "Oth--San", "OTH-PKPROS": "Oth--PK", "PKPROS-SAN": "PK--San"}
s = "\\begin{tabular}{l r " + "r" * len(cls) + "}\n\\toprule\nGroup & $n_-$ & " + " & ".join(lab[c] for c in cls) + "\\\\\n\\midrule\n"
for r in rows: s += GL[r["group"]] + " & " + r["n_neg"] + " & " + " & ".join(r.get(c, "0") for c in cls) + "\\\\\n"
wr("tabD_comp.tex", s + "\\bottomrule\n\\end{tabular}\n")
# D2 ssa stratified
st = {x["system"]: x for x in json.load(open(os.path.join(V3, "summary.json")))["ssa_stratified"]}
ci = lambda v: f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"
s = "\\begin{tabular}{l ccccc}\n\\toprule\n & Qwen3.5-9B & DeepSeek-V3.2 & Claude Opus 5.5 & GPT-5.6 Sol & Jaro--Winkler\\\\\n\\midrule\n"
s += "Std.\\ risk difference (pp) & " + " & ".join(f"{st[m]['std_rd_pp'][0]:.1f} [{st[m]['std_rd_pp'][1]:.1f}, {st[m]['std_rd_pp'][2]:.1f}]" for m in S5) + "\\\\\n"
s += "MH odds ratio & " + " & ".join(ci(st[m]["mh"]) for m in S5) + "\\\\\n"
s += "MH $p$ & " + " & ".join(f"{st[m]['mh'][3]:.2g}" for m in S5) + "\\\\\n"
s += "Firth, same strata & " + " & ".join(ci(st[m]["firth_strata"]) for m in S5) + "\\\\\n"
s += "Firth, main effects & " + " & ".join(ci(st[m]["firth_main_effects_allothers"]) for m in S5) + "\\\\\n"
s += "Firth, group dummies$^\\ast$ & " + " & ".join(ci(st[m]["firth_groupdummies_weur_ref"]) for m in S5) + "\\\\\n"
s += "Breslow--Day $p$ & " + " & ".join(f"{st[m]['breslow_day'][2]:.3f}" for m in S5) + "\\\\\n"
s += "Leave one stratum out & " + " & ".join(f"{st[m]['loso_range'][0]:.2f}--{st[m]['loso_range'][1]:.2f}" for m in S5) + "\\\\\n"
wr("tabD_ssa.tex", s + "\\bottomrule\n\\end{tabular}\n")
# D3 pre-specified logit (fpr)
lg = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "casemix_logit.tsv")), delimiter="\t"))
L = {(r["system"], r["term"]): r for r in lg if r["outcome"] == "FPR"}
terms = [("SUB_SAHARAN_AFRICA", "Sub-Saharan Africa"), ("IR_AF_PK", "Iran/Afgh./Pak."), ("SOUTH_SE_ASIA", "South/SE Asia"), ("EAST_ASIA", "East Asia"), ("namesake", "Namesake"), ("both_dob", "Both birth dates")]
s = "\\begin{tabular}{l cccc}\n\\toprule\nTerm & Qwen3.5-9B & DeepSeek-V3.2 & Claude Opus 5.5 & GPT-5.6 Sol\\\\\n\\midrule\n"
for t, n in terms: s += n + " & " + " & ".join(f"{float(L[(m, t)]['odds_ratio']):.2f}" for m in L4) + "\\\\\n"
wr("tabD_logit.tex", s + "\\bottomrule\n\\end{tabular}\n")
# E ppv (from v2 fragment logic) + expected cost ratio
ill = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "illustrative.tsv")), delimiter="\t"))
P = {(r["system"], r["group"], float(r["param"])): float(r["value"]) for r in ill if r["quantity"] == "PPV@prev"}
s = "\\begin{tabular}{l ccccc}\n\\toprule\nGroup & Qwen3.5-9B (\\%) & DeepSeek-V3.2 (\\%) & Claude Opus 5.5 (\\%) & GPT-5.6 Sol (\\%) & Jaro--Winkler (\\%)\\\\\n\\midrule\n"
for g in G: s += GL[g] + " & " + " & ".join(f"{100*P[(m, g, 1e-3)]:.2f} / {100*P[(m, g, 1e-4)]:.3f}" for m in S5) + "\\\\\n"
wr("tabE_ppv.tex", s + "\\bottomrule\n\\end{tabular}\n")
ec = list(csv.DictReader(open(os.path.join(V3, "expected_cost.tsv")), delimiter="\t"))
E = {(r["system"], r["group"], int(r["cost_ratio"]), float(r["prevalence"])): float(r["cost_per_1000"]) for r in ec}
s = "\\begin{tabular}{l rrr rrr}\n\\toprule\n & \\multicolumn{3}{c}{All groups} & \\multicolumn{3}{c}{Sub-Saharan / Latin America}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nSystem & $R{=}100$ & $10^3$ & $10^4$ & $R{=}100$ & $10^3$ & $10^4$\\\\\n\\midrule\n"
for m in S5:
    s += {"Claude-Opus-5.5": "Claude Opus 5.5", "GPT-5.6-Sol": "GPT-5.6 Sol", "JW-0.90": "Jaro--Winkler"}.get(m, m) + " & " + " & ".join(f"{E[(m, 'ALL', R, 1e-3)]:.0f}" for R in (100, 1000, 10000)) + " & " + " & ".join(f"{E[(m, 'SUB_SAHARAN_AFRICA', R, 1e-3)]/E[(m, 'LATIN_AMERICA', R, 1e-3)]:.1f}" for R in (100, 1000, 10000)) + "\\\\\n"
wr("tabE_cost.tex", s + "\\bottomrule\n\\end{tabular}\n")
# F calibration
cm = list(csv.DictReader(open(os.path.join(V3, "calibration_murphy.tsv")), delimiter="\t"))
C = {(r["system"], r["group"]): r for r in cm}
s = "\\begin{tabular}{l cccc cccc}\n\\toprule\n & \\multicolumn{4}{c}{Calibration in the large} & \\multicolumn{4}{c}{Reliability ($\\times 10^3$)}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nGroup & Qwen & DeepSeek & Claude & GPT & Qwen & DeepSeek & Claude & GPT\\\\\n\\midrule\n"
for g in G + ["ALL"]:
    s += (GL.get(g, "All groups")) + " & " + " & ".join(f"{float(C[(m, g)]['citl']):+.3f}" for m in L4) + " & " + " & ".join(f"{1000*float(C[(m, g)]['reliability']):.1f}" for m in L4) + "\\\\\n"
wr("tabF_cal.tex", s + "\\bottomrule\n\\end{tabular}\n")
# G ablation
ab = list(csv.DictReader(open(os.path.join(V3, "ablation.tsv")), delimiter="\t"))
A = {(r["system"], r["group"], r["subset"]): r for r in ab}
s = "\\begin{tabular}{l l cccc}\n\\toprule\nGroup & Subset & Qwen3.5-9B & DeepSeek-V3.2 & Claude Opus 5.5 & GPT-5.6 Sol\\\\\n\\midrule\n"
for g in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA"):
    for sub, sl in (("all", "All negatives"), ("PEP-PEP namesake", "PEP--PEP namesakes"), ("not PEP-PEP", "Not PEP--PEP")):
        r0 = A[(L4[0], g, sub)]
        s += (GL[g] if sub == "all" else "") + f" & {sl} ({r0['n']}) & " + " & ".join(f"{float(A[(m, g, sub)]['fpr_before']):.1f} $\\to$ {float(A[(m, g, sub)]['fpr_after']):.1f}" for m in L4) + "\\\\\n"
wr("tabG_abl.tex", s + "\\bottomrule\n\\end{tabular}\n")
R = json.load(open(os.path.join(V3, "summary_runs.json")))
s = "\\begin{tabular}{l cccc}\n\\toprule\n & Qwen3.5-9B & DeepSeek-V3.2 & Claude Opus 5.5 & GPT-5.6 Sol\\\\\n\\midrule\n"
s += "Retest: decision agreement (\\%) & " + " & ".join(f"{100*R['retest'][m]['decision_agree']:.1f}" for m in L4) + "\\\\\n"
s += "Retest: Cohen's $\\kappa$ & " + " & ".join(f"{R['retest'][m]['kappa']:.2f}" for m in L4) + "\\\\\n"
s += "Retest: identical probability (\\%) & " + " & ".join(f"{100*R['retest'][m]['p_same_identical']:.0f}" for m in L4) + "\\\\\n"
s += "SSA, 140 person-disjoint (\\%) & " + " & ".join(f"{R['ssa_all'][m]['fpr_orig140']:.1f}" for m in L4) + "\\\\\n"
s += "SSA, 219 added (\\%) & " + " & ".join(f"{R['ssa_all'][m]['fpr_extra_only']:.1f}" for m in L4) + "\\\\\n"
s += "SSA, all 359 (\\%) & " + " & ".join(f"{R['ssa_all'][m]['fpr_all']:.1f}" for m in L4) + "\\\\\n"
s += "\\quad cluster-robust 95\\% CI & " + " & ".join(f"[{R['ssa_all'][m]['ci_cluster'][0]:.1f}, {R['ssa_all'][m]['ci_cluster'][1]:.1f}]" for m in L4) + "\\\\\n"
s += "Other groups, main sample (\\%) & " + " & ".join(f"{R['ssa_all'][m]['others_main']:.1f}" for m in L4) + "\\\\\n"
wr("tabG_runs.tex", s + "\\bottomrule\n\\end{tabular}\n")
print("ok")
