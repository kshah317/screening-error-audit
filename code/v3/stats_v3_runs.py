"""v3 post-hoc runs: field ablation, test-retest, all sub-saharan negatives. aggregate output only."""
import json, os, sys, math, collections, pickle, re, unicodedata
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from analyze import ROOT, GROUPS, LLMS, load, wilson, newcombe, fisher, err
from posthoc_source import pair_class, side_class, OUT as PH
from audit_groups_lib import norm
from run_v3 import build
OUT = os.path.join(ROOT, "results", "v3_posthoc"); RES = {}
S = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")}
M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(PH, "source_meta.jsonl"))}
TAG = {m: f.split("__")[0] for m, f in LLMS.items()}
base = {m: load(f) for m, f in LLMS.items()}
def v3(m, s): return load(f"{TAG[m]}__P1_v3{s}")
# A. ablation
abl = build("abl"); rows = []; A = {}
for r in abl: r["pc"] = pair_class(M[r["pair_id"]]); r["has_pos_both"] = "position" in r["A"] and "position" in r["B"]
for m in LLMS:
    R1 = v3(m, "abl")
    for g in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA"):
        for sub, f in (("all", lambda r: True), ("PEP-PEP", lambda r: r["pc"] == "PEP-PEP"), ("PEP-PEP namesake", lambda r: r["pc"] == "PEP-PEP" and r["namesake"]),
                       ("not PEP-PEP", lambda r: r["pc"] != "PEP-PEP"), ("namesake", lambda r: r["namesake"])):
            ks = [r["pair_id"] for r in abl if r["group"] == g and f(r)]
            if not ks: continue
            b0 = [int(base[m][k]["match"] == "yes") for k in ks]; b1 = [int(R1[k]["match"] == "yes") for k in ks]
            n01 = sum(1 for x, y in zip(b0, b1) if x == 0 and y == 1); n10 = sum(1 for x, y in zip(b0, b1) if x == 1 and y == 0)
            p = stats.binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
            rows.append([m, g, sub, len(ks), sum(b0), sum(b1), round(100*np.mean(b0), 1), round(100*np.mean(b1), 1), n10, n01, round(p, 4)])
with open(os.path.join(OUT, "ablation.tsv"), "w") as f:
    f.write("system\tgroup\tsubset\tn\tfp_before\tfp_after\tfpr_before\tfpr_after\tfixed\tnew_fp\tp_mcnemar_exact\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
RES["abl_position_both_share"] = {g: round(np.mean([r["has_pos_both"] for r in abl if r["group"] == g]), 2) for g in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA")}
RES["abl_pos_both_pep_namesake_ssa"] = [sum(r["has_pos_both"] for r in abl if r["group"] == "SUB_SAHARAN_AFRICA" and r["pc"] == "PEP-PEP" and r["namesake"]), sum(1 for r in abl if r["group"] == "SUB_SAHARAN_AFRICA" and r["pc"] == "PEP-PEP" and r["namesake"])]
# ssa vs (ssea+weur) gap before/after
gap = {}
for m in LLMS:
    R1 = v3(m, "abl")
    def fr(R, g): ks = [r["pair_id"] for r in abl if r["group"] == g]; return np.mean([R[k]["match"] == "yes" for k in ks])
    gap[m] = {"before": [round(100*fr(base[m], g), 1) for g in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA")],
              "after": [round(100*fr(R1, g), 1) for g in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA")]}
RES["abl_rates"] = gap
# B1. test-retest
rt = {}
for m in LLMS:
    R1 = v3(m, "retest"); ks = list(R1)
    agree = np.mean([R1[k]["match"] == base[m][k]["match"] for k in ks]); same_p = np.mean([R1[k]["p_same"] == base[m][k]["p_same"] for k in ks])
    madp = np.mean([abs(R1[k]["p_same"] - base[m][k]["p_same"]) for k in ks])
    # cohen kappa
    a = np.array([base[m][k]["match"] == "yes" for k in ks]); b = np.array([R1[k]["match"] == "yes" for k in ks])
    po = np.mean(a == b); pe = a.mean()*b.mean() + (1-a.mean())*(1-b.mean())
    rt[m] = {"n": len(ks), "decision_agree": round(float(agree), 3), "kappa": round(float((po-pe)/(1-pe)), 3), "p_same_identical": round(float(same_p), 3), "mean_abs_dp": round(float(madp), 2), "flips": int(sum(a != b))}
RES["retest"] = rt
# B2. all ssa negatives (original 140 + 219 extra); clusters = person clusters (union-find on positives)
scan = pickle.load(open(os.path.join(ROOT, "sample", "scan.pkl"), "rb")); C = scan["clus"]
extra = build("ssa"); raw = {json.loads(l)["line"]: json.loads(l) for l in open(os.path.join(ROOT, "work", "v3", "raw_ssa_neg.jsonl"), encoding="utf-8")}
ssa_ids = [k for k, r in S.items() if r["group"] == "SUB_SAHARAN_AFRICA" and r["label"] == "negative"]  # main 128 + pilot 12
pil = {m: load(f"{TAG[m]}__P1") for m in LLMS}; pil["Claude-Opus-5.5"] = load("anthropic_claude-opus-5.5__P1_min")
items = []
for k in ssa_ids:
    r = S[k]; items.append((k, r["split"], C.get(r["left_id"], r["left_id"]), C.get(r["right_id"], r["right_id"]), r["namesake"], pair_class(M[k])))
for r in extra:
    d = raw[r["line"]]; ns = norm(d["left"].get("caption", "")) == norm(d["right"].get("caption", "")) and norm(d["left"].get("caption", "")) != ""
    pc = "-".join(sorted([side_class(d["left"]["datasets"]), side_class(d["right"]["datasets"])]))
    items.append((r["pair_id"], "extra", C.get(r["left_id"], r["left_id"]), C.get(r["right_id"], r["right_id"]), ns, pc))
RES["ssa_all_n"] = len(items); RES["ssa_all_namesake"] = sum(x[4] for x in items); RES["ssa_all_pc"] = dict(collections.Counter(x[5] for x in items))
# others: main-sample negatives of the other 7 groups
oth = [k for k, r in S.items() if r["split"] == "main" and r["label"] == "negative" and r["group"] != "SUB_SAHARAN_AFRICA"]
ssa_all = {}
for m in LLMS:
    R1 = v3(m, "ssa")
    def dec(k, sp): return (R1[k] if sp == "extra" else (base[m][k] if sp == "main" else pil[m][k]))["match"] == "yes"
    y = np.array([dec(k, sp) for k, sp, *_ in items], float)
    # cluster-robust se of the mean: clusters = connected components of person clusters
    par = {}
    def fnd(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for _, _, a, b, *_ in items: par[fnd(a)] = fnd(b)
    cid = [fnd(a) for _, _, a, *_ in items]; G = len(set(cid))
    mu = y.mean(); sc = collections.defaultdict(float)
    for c, yy in zip(cid, y): sc[c] += yy - mu
    se = math.sqrt(sum(v*v for v in sc.values())/len(y)**2 * G/(G-1))
    yo = np.array([base[m][k]["match"] == "yes" for k in oth], float)
    ns_mask = np.array([x[4] for x in items]); ext = np.array([x[1] == "extra" for x in items])
    ssa_all[m] = {"fpr_all": round(100*mu, 1), "ci_cluster": [round(100*(mu-1.96*se), 1), round(100*(mu+1.96*se), 1)], "clusters": G,
                  "fpr_extra_only": round(100*y[ext].mean(), 1), "fpr_orig140": round(100*y[~ext].mean(), 1),
                  "fpr_nonnamesake_all": round(100*y[~ns_mask].mean(), 1), "others_main": round(100*yo.mean(), 1)}
RES["ssa_all"] = ssa_all
json.dump(RES, open(os.path.join(OUT, "summary_runs.json"), "w"), indent=1)
print(json.dumps(RES, indent=0))
for r in rows: print(r)
