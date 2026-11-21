"""post-hoc: mh contrast stratified by source class x namesake; sparsity of pep-pep negatives."""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import ROOT, GROUPS, LLMS, BASE, load, wilson
from posthoc_source import pair_class, OUT, w
S = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")}
M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(OUT, "source_meta.jsonl"))}
neg = [k for k, r in S.items() if r["split"] == "main" and r["label"] == "negative" and r["group"] in GROUPS]
for k in neg: S[k]["pc"] = pair_class(M[k])
systems = {**LLMS, **BASE}; runs = {m: load(f) for m, f in systems.items()}
fp = lambda m, k: int(runs[m][k]["match"] == "yes")
def mh(g, m, key):
    st = {}
    for k in neg: st.setdefault(key(S[k]), []).append(k)
    tabs = []
    for ks in st.values():
        a = [fp(m, k) for k in ks if S[k]["group"] == g]; b = [fp(m, k) for k in ks if S[k]["group"] != g]
        if a and b: tabs.append(np.array([[sum(a), len(a)-sum(a)], [sum(b), len(b)-sum(b)]], float))
    num = sum(t[0,0]*t[1,1]/t.sum() for t in tabs); den = sum(t[0,1]*t[1,0]/t.sum() for t in tabs)
    A = sum(t[0,0] for t in tabs); E = sum(t[0].sum()*t[:,0].sum()/t.sum() for t in tabs)
    V = sum(t[0].sum()*t[1].sum()*t[:,0].sum()*t[:,1].sum()/(t.sum()**2*(t.sum()-1)) for t in tabs if t.sum() > 1)
    # robins-breslow-greenland var of log or_mh
    R = [t[0,0]*t[1,1]/t.sum() for t in tabs]; Sx = [t[0,1]*t[1,0]/t.sum() for t in tabs]
    P = [(t[0,0]+t[1,1])/t.sum() for t in tabs]; Q = [(t[0,1]+t[1,0])/t.sum() for t in tabs]
    sR, sS = sum(R), sum(Sx)
    var = (sum(p*r for p, r in zip(P, R))/(2*sR**2) + sum(p*s+q*r for p, q, r, s in zip(P, Q, R, Sx))/(2*sR*sS)
           + sum(q*s for q, s in zip(Q, Sx))/(2*sS**2)) if sR > 0 and sS > 0 else float("nan")
    orr = num/den if den else float("inf"); se = np.sqrt(var)
    return len(tabs), orr, np.exp(np.log(orr)-1.96*se), np.exp(np.log(orr)+1.96*se), stats.chi2.sf((A-E)**2/V, 1)
rows = []
for g in ["SUB_SAHARAN_AFRICA", "IR_AF_PK", "SOUTH_SE_ASIA"]:
    for m in systems:
        for lab, key in [("namesake", lambda r: r["namesake"]), ("source", lambda r: r["pc"]),
                         ("source_x_namesake", lambda r: (r["pc"], r["namesake"])),
                         ("source_x_namesake_x_dob", lambda r: (r["pc"], r["namesake"], r["both_dob"]))]:
            n, o, lo, hi, p = mh(g, m, key)
            rows.append([g, m, lab, n, round(o, 2), round(lo, 2), round(hi, 2), f"{p:.1e}"])
w(OUT, "t7_mh_strata.tsv", ["group", "system", "strata_by", "n_strata", "or_mh", "lo95", "hi95", "p_cmh"], rows)
# sparsity + non-namesake fpr within pep-pep, by group
rows = []
for g in GROUPS:
    ks = [k for k in neg if S[k]["group"] == g and S[k]["pc"] == "PEP-PEP"]
    if not ks: continue
    nn = [k for k in ks if not S[k]["namesake"]]
    rows.append([g, len(ks), sum(S[k]["namesake"] for k in ks), sum(S[k]["both_dob"] for k in ks), len(nn)] +
                [f"{sum(fp(m,k) for k in nn)}/{len(nn)}" for m in systems])
w(OUT, "t8_pep_pep_detail.tsv", ["group", "n", "namesake", "both_dob", "n_nonnamesake"] + [f"fp_nonns_{m}" for m in systems], rows)
