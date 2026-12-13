"""v3 figures: fig1 (fpr), fig2 (fnr), figA_cost. reviewer fixes: larger offset markers, n labels in (b),
pep-other segment in (c), colour-blind-safe source palette, shared legend, jw values shown in fig2b."""
import json, os, sys, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from analyze import ROOT, GROUPS, LLMS, BASE, load, wilson
from posthoc_source import pair_class, OUT as PH
serif = [f for f in ("Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif") if any(f in x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": "serif", "font.serif": serif, "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "pdf.fonttype": 42})
FIG = os.path.join(ROOT, "v3", "paper", "figures"); os.makedirs(FIG, exist_ok=True)
SYS = ["Qwen3.5-9B", "DeepSeek-V3.2", "Claude-Opus-5.5", "GPT-5.6-Sol", "JW-0.90"]
LAB = {"Qwen3.5-9B": "Qwen3.5-9B", "DeepSeek-V3.2": "DeepSeek-V3.2", "Claude-Opus-5.5": "Claude Opus 5.5", "GPT-5.6-Sol": "GPT-5.6 Sol", "JW-0.90": "Jaro–Winkler 0.90"}
COL = {"Qwen3.5-9B": "#0072B2", "DeepSeek-V3.2": "#D55E00", "Claude-Opus-5.5": "#009E73", "GPT-5.6-Sol": "#E69F00", "JW-0.90": "#6b6a66"}
MRK = {"Qwen3.5-9B": "o", "DeepSeek-V3.2": "s", "Claude-Opus-5.5": "D", "GPT-5.6-Sol": "^", "JW-0.90": "o"}
GL = {"W_EUROPE_NA_OCEANIA": "W. Europe/N. Am./Oceania", "POST_SOVIET": "Post-Soviet", "IR_AF_PK": "Iran/Afgh./Pakistan",
      "ARAB_STATES": "Arab states", "EAST_ASIA": "East Asia", "SOUTH_SE_ASIA": "South/SE Asia", "LATIN_AMERICA": "Latin America", "SUB_SAHARAN_AFRICA": "Sub-Saharan Africa"}
prim = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "primary.tsv")), delimiter="\t"))
P = {(r["system"], r["metric"], r["group"]): r for r in prim}
S = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")}
M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(PH, "source_meta.jsonl"))}
neg = [k for k, r in S.items() if r["split"] == "main" and r["label"] == "negative" and r["group"] in GROUPS]
for k in neg: S[k]["pc"] = pair_class(M[k])
runs = {m: load(f) for m, f in {**LLMS, **BASE}.items()}
order = sorted(GROUPS, key=lambda g: np.mean([float(P[(m, "FPR", g)]["rate"]) for m in LLMS]))
def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e4e3df", lw=0.5); ax.set_axisbelow(True)
def dots(ax, val, systems, offs=0.16, rows=None):
    rows = rows or order; y0 = np.arange(len(rows))
    for i, m in enumerate(systems):
        y = y0 + (i - (len(systems) - 1) / 2) * offs; v = np.array([val(m, g) for g in rows])
        ax.hlines(y, v[:, 1] * 100, v[:, 2] * 100, color=COL[m], lw=0.9, zorder=2)
        jw = m == "JW-0.90"
        ax.scatter(v[:, 0] * 100, y, s=21, marker=MRK[m], facecolor="white" if jw else COL[m], edgecolor=COL[m] if jw else "white",
                   linewidths=0.9 if jw else 0.5, zorder=3, label=LAB[m])
    ax.set_yticks(y0); ax.set_ylim(-0.6, len(rows) - 0.4)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.2})
dots(axs[0], lambda m, g: [float(P[(m, "FPR", g)][c]) for c in ("rate", "rate_lo", "rate_hi")], SYS)
axs[0].set_yticklabels([f"{GL[g]} ({sum(S[k]['group']==g for k in neg)})" for g in order])
axs[0].set_title("(a) All negatives (pre-specified)", loc="left", fontsize=7.5)
DROP = {"PEP-PEP", "PKPROS-PKPROS"}
def rest(m, g):
    ks = [k for k in neg if S[k]["group"] == g and S[k]["pc"] not in DROP]
    e = sum(runs[m][k]["match"] == "yes" for k in ks); lo, hi = wilson(e, len(ks)); return [e / len(ks), lo, hi]
dots(axs[1], rest, SYS)
axs[1].set_yticklabels([f"({sum(1 for k in neg if S[k]['group'] == g and S[k]['pc'] not in DROP)})" for g in order], fontsize=6.5)
axs[1].set_title("(b) Post-hoc: excl. PEP–PEP and PK-list", loc="left", fontsize=7.5)
for ax in axs[:2]:
    style(ax); ax.set_xlim(0, 62); ax.set_xticks([0, 20, 40, 60]); ax.set_xlabel("False-match rate (%), 95% Wilson CI")
CATS = [("SAN", "Sanctions–sanctions", "#cfcfcf", {"SAN-SAN"}), ("PEP", "PEP–PEP", "#0072B2", {"PEP-PEP"}),
        ("PEPO", "PEP–other", "#56B4E9", {"PEP-SAN", "OTH-PEP"}), ("PK", "Within PK list", "#E69F00", {"PKPROS-PKPROS"}),
        ("OTH", "Other", "#7d7c78", None)]
named = set().union(*[c[3] for c in CATS if c[3]])
ax = axs[2]; left = np.zeros(len(order)); comp = {}
for key, lab, c, members in CATS:
    sh = np.array([np.mean([(S[k]["pc"] in members) if members else (S[k]["pc"] not in named) for k in neg if S[k]["group"] == g]) for g in order]) * 100
    comp[lab] = sh
    ax.barh(np.arange(len(order)), sh, left=left, height=0.6, color=c, edgecolor="#fcfcfb", linewidth=1.0, label=lab)
    for i, (l_, w_) in enumerate(zip(left, sh)):
        if w_ >= 10: ax.text(l_ + w_ / 2, i, f"{w_:.0f}", ha="center", va="center", fontsize=6, color="white" if c in ("#0072B2", "#7d7c78") else "#0b0b0b")
    left += sh
ax.set_yticks(np.arange(len(order))); ax.set_yticklabels([])
style(ax); ax.grid(False); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
ax.set_xlabel("Share of negatives by source (%)"); ax.set_title("(c) Post-hoc: source of negatives", loc="left", fontsize=7.5)
h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax.get_legend_handles_labels()
fig.legend(h1, l1, loc="lower left", bbox_to_anchor=(0.1, -0.12), ncol=5, frameon=False, fontsize=6.8, handletextpad=0.3, columnspacing=1.0)
fig.legend(h2, l2, loc="lower left", bbox_to_anchor=(0.1, -0.19), ncol=5, frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=0.3, columnspacing=1.0)
fig.savefig(os.path.join(FIG, "fig1_fpr.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig1_fpr.png"), dpi=200, bbox_inches="tight")
# fig 2
L4 = list(LLMS)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
pooled = np.mean([sum(int(P[(m, "FNR", g)]["k"]) for g in GROUPS) / sum(int(P[(m, "FNR", g)]["n"]) for g in GROUPS) for m in L4]) * 100
ax = axs[0]; ax.axvspan(max(0, pooled - 3), pooled + 3, color="#eeede9", zorder=0); ax.axvline(pooled, color="#a3a29c", lw=0.6, ls=(0, (2, 2)))
dots(ax, lambda m, g: [float(P[(m, "FNR", g)][c]) for c in ("rate", "rate_lo", "rate_hi")], L4, offs=0.19)
ax.set_yticklabels([f"{GL[g]} ({P[(L4[0], 'FNR', g)]['n']})" for g in order]); style(ax)
ax.set_xlim(-0.15, 9); ax.set_xlabel("Missed-match rate (%), 95% Wilson CI"); ax.set_title("(a) By recorded-country group", loc="left", fontsize=7.5)
ax.text(pooled + 3.1, -0.45, "visual guide: ±3 pp\nof pooled LLM rate", fontsize=6, color="#52514e", va="bottom", ha="left")
sc = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "script.tsv")), delimiter="\t")); SC = {(r["system"], r["script"]): r for r in sc}
scripts = ["Latin-Latin", "Cyrillic-Latin", "Arabic-Latin", "CJK-Latin"]
ax = axs[1]; y0 = np.arange(len(scripts))[::-1]
for i, m in enumerate(L4):
    y = y0 + (i - 1.5) * 0.19; v = []
    for s in scripts:
        if s == "Latin-Latin":
            r = SC[(m, "Cyrillic-Latin")]; k = round(float(r["ref_fnr"]) * int(r["ref_n"])); n = int(r["ref_n"]); lo, hi = wilson(k, n); v.append([k / n, lo, hi])
        else: r = SC[(m, s)]; v.append([float(r["fnr"]), float(r["lo"]), float(r["hi"])])
    v = np.array(v); ax.hlines(y, v[:, 1] * 100, v[:, 2] * 100, color=COL[m], lw=0.9)
    ax.scatter(v[:, 0] * 100, y, s=21, marker=MRK[m], facecolor=COL[m], edgecolor="white", linewidths=0.5, zorder=3)
jw = {s: (float(SC[("JW-0.90", "Cyrillic-Latin")]["ref_fnr"]) if s == "Latin-Latin" else float(SC[("JW-0.90", s)]["fnr"])) * 100 for s in scripts}
for yy, s in zip(y0, scripts): ax.text(6.05, yy, f"JW {jw[s]:.1f}", fontsize=6, color=COL["JW-0.90"], va="center", ha="left")
nref = SC[(L4[0], "Cyrillic-Latin")]["ref_n"]
ax.set_yticks(y0); ax.set_yticklabels([f"{s.replace('-', '–')} ({nref if s=='Latin-Latin' else SC[(L4[0], s)]['n']})" for s in scripts])
style(ax); ax.set_xlim(-0.1, 6); ax.set_xlabel("Missed-match rate (%), 95% Wilson CI"); ax.set_title("(b) By caption-script pair", loc="left", fontsize=7.5)
fig.savefig(os.path.join(FIG, "fig2_fnr.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig2_fnr.png"), dpi=200, bbox_inches="tight")
# appendix cost figure
ec = list(csv.DictReader(open(os.path.join(ROOT, "results", "v3_posthoc", "expected_cost.tsv")), delimiter="\t"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"wspace": 0.3})
Rs = [10, 100, 1000, 10000, 100000]
for m in SYS:
    E = {(r["group"], int(r["cost_ratio"])): float(r["cost_per_1000"]) for r in ec if r["system"] == m and r["prevalence"] == "0.001"}
    kw = dict(color=COL[m], marker=MRK[m], ms=4, lw=1.0, label=LAB[m], mfc="white" if m == "JW-0.90" else COL[m])
    axs[0].plot(Rs, [E[("ALL", R)] for R in Rs], **kw)
    axs[1].plot(Rs, [E[("SUB_SAHARAN_AFRICA", R)] / E[("LATIN_AMERICA", R)] for R in Rs], **kw)
for ax, t, yl in ((axs[0], "(a) All groups", "Expected cost per 1,000 pairs\n(units of one false alert)"), (axs[1], "(b) Sub-Saharan / Latin America", "Ratio of expected costs")):
    ax.set_xscale("log"); ax.set_yscale("log" if ax is axs[0] else "linear"); style(ax); ax.spines["left"].set_visible(True); ax.grid(axis="y", color="#e4e3df", lw=0.5)
    ax.set_xlabel("Cost ratio $c_{FN}/c_{FP}$ (prevalence 1 in 1,000)"); ax.set_ylabel(yl); ax.set_title(t, loc="left", fontsize=7.5)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False, fontsize=6.8)
fig.savefig(os.path.join(FIG, "figA_cost.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "figA_cost.png"), dpi=200, bbox_inches="tight")
print("ok", serif, round(pooled, 2), {k: [round(x, 1) for x in v] for k, v in comp.items()}, [GL[g] for g in order])
