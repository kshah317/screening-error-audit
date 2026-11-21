"""figures 1-2 for the paper, from results/v1_corrected and the post-hoc source tables."""
import json, os, sys, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import ROOT, GROUPS, LLMS, BASE, load, wilson
from posthoc_source import pair_class, OUT as PH

serif = [f for f in ("Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif") if any(f in x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": "serif", "font.serif": serif, "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "pdf.fonttype": 42})
FIG = os.path.join(ROOT, "v1", "figures")
SYS = ["Qwen3.5-9B", "DeepSeek-V3.2", "Claude-Opus-5.5", "GPT-5.6-Sol", "JW-0.90"]
LAB = {"Qwen3.5-9B": "Qwen3.5-9B", "DeepSeek-V3.2": "DeepSeek-V3.2", "Claude-Opus-5.5": "Claude Opus 5.5",
       "GPT-5.6-Sol": "GPT-5.6 Sol", "JW-0.90": "Jaro-Winkler 0.90"}
COL = {"Qwen3.5-9B": "#2a78d6", "DeepSeek-V3.2": "#eb6834", "Claude-Opus-5.5": "#1baf7a", "GPT-5.6-Sol": "#eda100", "JW-0.90": "#8a8985"}
MRK = {"Qwen3.5-9B": "o", "DeepSeek-V3.2": "s", "Claude-Opus-5.5": "D", "GPT-5.6-Sol": "^", "JW-0.90": "o"}
GL = {"W_EUROPE_NA_OCEANIA": "W. Europe/N. Am./Oceania", "POST_SOVIET": "Post-Soviet", "IR_AF_PK": "Iran/Afgh./Pakistan",
      "ARAB_STATES": "Arab states", "EAST_ASIA": "East Asia", "SOUTH_SE_ASIA": "South/SE Asia",
      "LATIN_AMERICA": "Latin America", "SUB_SAHARAN_AFRICA": "Sub-Saharan Africa"}

prim = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "primary.tsv")), delimiter="\t"))
P = {(r["system"], r["metric"], r["group"]): r for r in prim}
S = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")}
M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(PH, "source_meta.jsonl"))}
neg = [k for k, r in S.items() if r["split"] == "main" and r["label"] == "negative" and r["group"] in GROUPS]
for k in neg: S[k]["pc"] = pair_class(M[k])
runs = {m: load(f) for m, f in {**LLMS, **BASE}.items()}
order = sorted(GROUPS, key=lambda g: np.mean([float(P[(m, "FPR", g)]["rate"]) for m in LLMS]))  # top = highest

def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e4e3df", lw=0.5); ax.set_axisbelow(True)

def dots(ax, val, systems, offs=0.14):
    y0 = np.arange(len(order))
    for i, m in enumerate(systems):
        y = y0 + (i - (len(systems) - 1) / 2) * offs
        v = np.array([val(m, g) for g in order])  # rows: rate, lo, hi
        ax.hlines(y, v[:, 1] * 100, v[:, 2] * 100, color=COL[m], lw=0.9, zorder=2)
        face = "white" if m == "JW-0.90" else COL[m]
        ax.scatter(v[:, 0] * 100, y, s=16, marker=MRK[m], facecolor=face, edgecolor=COL[m] if m == "JW-0.90" else "white",
                   linewidths=0.9 if m == "JW-0.90" else 0.5, zorder=3, label=LAB[m])
    ax.set_yticks(y0); ax.set_ylim(-0.6, len(order) - 0.4)

# ---------- figure 1 ----------
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.12})
dots(axs[0], lambda m, g: [float(P[(m, "FPR", g)][c]) for c in ("rate", "rate_lo", "rate_hi")], SYS)
axs[0].set_yticklabels([f"{GL[g]} ({sum(S[k]['group']==g for k in neg)})" for g in order])
axs[0].set_title("(a) All negatives (pre-specified)", loc="left", fontsize=7.5)
DROP = {"PEP-PEP", "PKPROS-PKPROS"}
def rest(m, g):
    ks = [k for k in neg if S[k]["group"] == g and S[k]["pc"] not in DROP]
    e = sum(runs[m][k]["match"] == "yes" for k in ks); lo, hi = wilson(e, len(ks)); return [e / len(ks), lo, hi]
dots(axs[1], rest, SYS)
nrest = {g: sum(1 for k in neg if S[k]["group"] == g and S[k]["pc"] not in DROP) for g in order}
for i, g in enumerate(order): axs[1].text(61, i, f"n={nrest[g]}", va="center", ha="right", fontsize=6, color="#52514e")
axs[1].set_title("(b) Post-hoc: excl. PEP–PEP, PK-list pairs", loc="left", fontsize=7.5)
for ax in axs[:2]:
    style(ax); ax.set_xlim(0, 62); ax.set_xticks([0, 20, 40, 60]); ax.set_xlabel("False-match rate (%), 95% Wilson CI")
# composition
CATS = [("SAN-SAN", "Sanctions–sanctions", "#d6d5d0"), ("PEP-PEP", "PEP–PEP", "#6250d6"),
        ("PKPROS-PKPROS", "Within PK list", "#e87ba4"), (None, "Other", "#a3a29c")]
ax = axs[2]; left = np.zeros(len(order))
for key, lab, c in CATS:
    sh = np.array([np.mean([(S[k]["pc"] == key) if key else (S[k]["pc"] not in {"SAN-SAN", "PEP-PEP", "PKPROS-PKPROS"})
                            for k in neg if S[k]["group"] == g]) for g in order]) * 100
    ax.barh(np.arange(len(order)), sh, left=left, height=0.6, color=c, edgecolor="#fcfcfb", linewidth=1.0, label=lab)
    for i, (l_, w_) in enumerate(zip(left, sh)):
        if w_ >= 14: ax.text(l_ + w_ / 2, i, f"{w_:.0f}", ha="center", va="center", fontsize=6,
                             color="white" if c in ("#6250d6",) else "#0b0b0b")
    left += sh
style(ax); ax.grid(False); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
ax.set_xlabel("Share of negatives by source (%)"); ax.set_title("(c) Source of negatives", loc="left", fontsize=7.5)
h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax.get_legend_handles_labels()
fig.legend(h1, l1, loc="lower left", bbox_to_anchor=(0.12, -0.13), ncol=5, frameon=False, fontsize=6.8, handletextpad=0.3, columnspacing=1.0)
fig.legend(h2, l2, loc="lower right", bbox_to_anchor=(1.0, -0.21), ncol=4, frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=0.3, columnspacing=0.8)
fig.savefig(os.path.join(FIG, "fig1_fpr.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig1_fpr.png"), dpi=220, bbox_inches="tight")

# ---------- figure 2 ----------
L4 = list(LLMS)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
pooled = np.mean([sum(int(P[(m, "FNR", g)]["k"]) for g in GROUPS) / sum(int(P[(m, "FNR", g)]["n"]) for g in GROUPS) for m in L4]) * 100
ax = axs[0]; ax.axvspan(max(0, pooled - 3), pooled + 3, color="#eeede9", zorder=0)
ax.axvline(pooled, color="#a3a29c", lw=0.6, ls=(0, (2, 2)))
dots(ax, lambda m, g: [float(P[(m, "FNR", g)][c]) for c in ("rate", "rate_lo", "rate_hi")], L4, offs=0.17)
ax.set_yticklabels([f"{GL[g]} ({P[(L4[0], 'FNR', g)]['n']})" for g in order]); style(ax)
ax.set_xlim(-0.15, 9); ax.set_xlabel("Missed-match rate (%), 95% Wilson CI")
ax.set_title("(a) By recorded-country group", loc="left", fontsize=7.5)
ax.text(pooled + 3.1, -0.45, "±3 pp of pooled\nLLM rate", fontsize=6, color="#52514e", va="bottom", ha="left")
sc = list(csv.DictReader(open(os.path.join(ROOT, "results", "v1_corrected", "script.tsv")), delimiter="\t"))
SC = {(r["system"], r["script"]): r for r in sc}
scripts = ["Latin-Latin", "Cyrillic-Latin", "Arabic-Latin", "CJK-Latin"]
SL = {x: x.replace("-", "–") for x in scripts}
ax = axs[1]; y0 = np.arange(len(scripts))[::-1]
for i, m in enumerate(L4):
    y = y0 + (i - 1.5) * 0.17; v = []
    for s in scripts:
        if s == "Latin-Latin":
            r = SC[(m, "Cyrillic-Latin")]; k = round(float(r["ref_fnr"]) * int(r["ref_n"])); n = int(r["ref_n"])
            lo, hi = wilson(k, n); v.append([k / n, lo, hi])
        else:
            r = SC[(m, s)]; v.append([float(r["fnr"]), float(r["lo"]), float(r["hi"])])
    v = np.array(v)
    ax.hlines(y, v[:, 1] * 100, v[:, 2] * 100, color=COL[m], lw=0.9)
    ax.scatter(v[:, 0] * 100, y, s=16, marker=MRK[m], facecolor=COL[m], edgecolor="white", linewidths=0.5, zorder=3)
nref = SC[(L4[0], "Cyrillic-Latin")]["ref_n"]
ax.set_yticks(y0); ax.set_yticklabels([f"{SL[s]} ({nref if s=='Latin-Latin' else SC[(L4[0], s)]['n']})" for s in scripts])
style(ax); ax.set_xlim(-0.1, 6); ax.set_xlabel("Missed-match rate (%), 95% Wilson CI")
ax.set_title("(b) By name-script pair", loc="left", fontsize=7.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=6.8, handletextpad=0.3)
fig.savefig(os.path.join(FIG, "fig2_fnr.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig2_fnr.png"), dpi=220, bbox_inches="tight")
print("ok", serif, round(pooled, 2))
