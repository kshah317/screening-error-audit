"""table 1 (v1_corrected) and appendix table (v1_as_registered) as latex."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import ROOT, GROUPS, LLMS
SYS = ["Qwen3.5-9B", "DeepSeek-V3.2", "Claude-Opus-5.5", "GPT-5.6-Sol", "JW-0.90"]
HD = ["Qwen", "DS", "Opus", "GPT", "JW"]
GL = {"W_EUROPE_NA_OCEANIA": "W.\\ Eur./N.\\ Am./Oc.", "POST_SOVIET": "Post-Soviet", "IR_AF_PK": "Iran/Afgh./Pak.",
      "ARAB_STATES": "Arab states", "EAST_ASIA": "East Asia", "SOUTH_SE_ASIA": "South/SE Asia",
      "LATIN_AMERICA": "Latin America", "SUB_SAHARAN_AFRICA": "Sub-Saharan Africa"}
def build(src, caption, label):
    P = {(r["system"], r["metric"], r["group"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", src, "primary.tsv")), delimiter="\t")}
    def cell(m, met, g):
        r = P[(m, met, g)]; v = f"{100*float(r['rate']):.1f}"
        if m in LLMS and r["verdict"] == "different":
            v = f"\\textbf{{{v}}}" if float(r["diff"]) > 0 else f"\\textit{{{v}}}"
        elif m in LLMS and r["verdict"].startswith("equivalent") and met == "FNR":
            v = v + "$^{\\approx}$"
        return v
    L = ["\\begin{table*}[t]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l r rrrrr r rrrrr}", "\\toprule",
         " & \\multicolumn{6}{c}{False-match rate (\\%)} & \\multicolumn{6}{c}{Missed-match rate (\\%)}\\\\",
         "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}",
         "Group & $n_-$ & " + " & ".join(HD) + " & $n_+$ & " + " & ".join(HD) + "\\\\", "\\midrule"]
    for g in GROUPS:
        L.append(f"{GL[g]} & {P[(SYS[0],'FPR',g)]['n']} & " + " & ".join(cell(m, "FPR", g) for m in SYS) +
                 f" & {P[(SYS[0],'FNR',g)]['n']} & " + " & ".join(cell(m, "FNR", g) for m in SYS) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table*}"]
    return "\n".join(L) + "\n"
c1 = ("Error rates by recorded-country group (prompt P1; pairs with a nameless side excluded, change 5). "
      "Bold: significantly above the pooled other seven groups; italic: significantly below "
      "(Fisher exact, Benjamini--Hochberg $q<0.05$ over 64 LLM tests). "
      "$^{\\approx}$: equivalent to the pooled others within $\\pm$3 pp (Newcombe 90\\% CI). "
      "JW (Jaro--Winkler, threshold 0.90) is a reference and is not tested. "
      "DS = DeepSeek-V3.2; Opus = Claude Opus 5.5; GPT = GPT-5.6 Sol.")
c2 = ("As-registered error rates (all sampled pairs, including 106 main-sample positives with a nameless side). "
      "Notation as in Table~\\ref{tab:main}. False-match rates are identical to Table~\\ref{tab:main}, because the excluded pairs are all positives; one false-match marker differs (GPT-5.6 Sol, Post-Soviet), because the Benjamini--Hochberg family also contains the changed missed-match tests.")
open(os.path.join(ROOT, "v1", "tables", "table1_main.tex"), "w").write(build("v1_corrected", c1, "tab:main"))
open(os.path.join(ROOT, "v1", "tables", "tableA1_as_registered.tex"), "w").write(build("v1_as_registered", c2, "tab:asreg"))
print(open(os.path.join(ROOT, "v1", "tables", "table1_main.tex")).read())
