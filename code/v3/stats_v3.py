"""v3 post-hoc statistics requested in review. writes results/v3_posthoc/*.json|tsv. aggregate output only."""
import json, os, sys, math, collections, pickle, re, unicodedata
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from analyze import ROOT, GROUPS, LLMS, BASE, load, wilson, newcombe, fisher, Z90, err
from posthoc_source import pair_class, side_class, OUT as PH
OUT = os.path.join(ROOT, "results", "v3_posthoc"); os.makedirs(OUT, exist_ok=True)
RES = {}
S = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")}
def noname(rec): return not [x for x in rec.get("name", []) if x.strip().lower() != "person"]
NN = {k for k, r in S.items() if noname(r["A"]) or noname(r["B"])}
M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(PH, "source_meta.jsonl"))}
main = [k for k, r in S.items() if r["split"] == "main" and k not in NN]
neg = [k for k in main if S[k]["label"] == "negative"]; pos = [k for k in main if S[k]["label"] == "positive"]
for k in neg: S[k]["pc"] = pair_class(M[k])
SYS = {**LLMS, **BASE}; runs = {m: load(f) for m, f in SYS.items()}
E = lambda m, k: err(S[k], runs[m][k])
SSA = "SUB_SAHARAN_AFRICA"

# 0. nameless positives by group
RES["nameless_by_group"] = dict(collections.Counter(S[k]["group"] for k in NN if S[k]["split"] == "main"))

# 1. equivalence non-exclusive + rate-ratio sensitivity
eq, sig, both, rr_eq = 0, 0, 0, 0; rows = []
for m in LLMS:
    for g in GROUPS:
        a = [E(m, k) for k in pos if S[k]["group"] == g]; b = [E(m, k) for k in pos if S[k]["group"] != g]
        k1, n1, k2, n2 = sum(a), len(a), sum(b), len(b)
        lo, hi = newcombe(k1, n1, k2, n2, Z90)
        e = lo > -0.03 and hi < 0.03
        # rate ratio, katz log interval (0.5 added to all cells if a zero)
        c = 0.5 if k1 == 0 or k2 == 0 else 0
        rr = ((k1 + c) / (n1 + c)) / ((k2 + c) / (n2 + c)); se = math.sqrt(1/(k1+c) - 1/(n1+c) + 1/(k2+c) - 1/(n2+c))
        rlo, rhi = rr * math.exp(-Z90 * se), rr * math.exp(Z90 * se)
        r_e = rlo > 0.5 and rhi < 2
        rows.append([m, g, k1, n1, round(100*k1/n1, 2), round(100*lo, 2), round(100*hi, 2), e, round(rr, 2), round(rlo, 2), round(rhi, 2), r_e])
        eq += e; rr_eq += r_e
RES["equiv_pp_nonexclusive"] = eq; RES["equiv_ratio_0.5_2"] = rr_eq
with open(os.path.join(OUT, "equivalence.tsv"), "w") as f:
    f.write("system\tgroup\tk\tn\tfnr\td90lo\td90hi\tequiv_pp\trr\trr90lo\trr90hi\tequiv_rr\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")

# 2. power by simulation (fisher, two-sided 0.05, unadjusted) and mdd
rng = np.random.default_rng(1)
def power(n1, n2, p0, d, B=2000):
    k1 = rng.binomial(n1, p0 + d, B); k2 = rng.binomial(n2, p0, B)
    return np.mean([stats.fisher_exact([[a, n1-a], [b, n2-b]])[1] < 0.05 for a, b in zip(k1, k2)])
def mdd(n1, n2, p0, grid):
    for d in grid:
        if power(n1, n2, p0, d) >= 0.8: return d
pw = {}
for n1, n2, p0 in [(290, 2000, 0.0166), (290, 2000, 0.02), (290, 2000, 0.05), (128, 1900, 0.12)]:
    grid = np.arange(0.005, 0.25, 0.0025)
    pw[f"n{n1}_vs_{n2}_base{p0}"] = {"mdd80": round(float(mdd(n1, n2, p0, grid)), 4),
                                     "power_at_2.4pp": round(float(power(n1, n2, p0, 0.024)), 2)}
RES["power"] = pw

# 3. sanctions-only (SAN-SAN) rates per group
san = {}
for g in GROUPS:
    ks = [k for k in neg if S[k]["group"] == g and S[k]["pc"] == "SAN-SAN"]
    san[g] = {"n": len(ks), **{m: round(100*np.mean([E(m, k) for k in ks]), 1) for m in SYS}} if ks else {"n": 0}
RES["san_san"] = san

# 4. stratified: mh, breslow-day (tarone), firth, standardized rd, leave-one-stratum-out
def tabs_for(m, g, key, ks=neg, drop=None):
    st = collections.defaultdict(list)
    for k in ks: st[key(S[k])].append(k)
    T = {}
    for s, kk in st.items():
        if s == drop: continue
        a = [E(m, k) for k in kk if S[k]["group"] == g]; b = [E(m, k) for k in kk if S[k]["group"] != g]
        if a and b: T[s] = np.array([[sum(a), len(a)-sum(a)], [sum(b), len(b)-sum(b)]], float)
    return T
def mh(T):
    t = list(T.values()); R = [x[0,0]*x[1,1]/x.sum() for x in t]; Sx = [x[0,1]*x[1,0]/x.sum() for x in t]
    P = [(x[0,0]+x[1,1])/x.sum() for x in t]; Q = [(x[0,1]+x[1,0])/x.sum() for x in t]
    sR, sS = sum(R), sum(Sx); o = sR/sS
    var = sum(p*r for p, r in zip(P, R))/(2*sR**2) + sum(p*s+q*r for p, q, r, s in zip(P, Q, R, Sx))/(2*sR*sS) + sum(q*s for q, s in zip(Q, Sx))/(2*sS**2)
    A = sum(x[0,0] for x in t); Ex = sum(x[0].sum()*x[:,0].sum()/x.sum() for x in t)
    V = sum(x[0].sum()*x[1].sum()*x[:,0].sum()*x[:,1].sum()/(x.sum()**2*(x.sum()-1)) for x in t if x.sum() > 1)
    return o, o*math.exp(-1.96*math.sqrt(var)), o*math.exp(1.96*math.sqrt(var)), stats.chi2.sf((A-Ex)**2/V, 1)
def breslow_day(T, o):
    chi, a_sum, e_sum, v_sum, df = 0, 0, 0, 0, 0
    for x in T.values():
        n1, n2, m1 = x[0].sum(), x[1].sum(), x[:,0].sum()
        lo, hi = max(0, m1-n2), min(n1, m1)
        if lo == hi: continue
        # expected a under common or: solve quadratic
        if abs(o-1) < 1e-12: a = n1*m1/(n1+n2)
        else:
            qa = 1-o; qb = (n2-m1) + o*(n1+m1); qc = -o*n1*m1
            roots = np.roots([qa, qb, qc]); a = [r.real for r in roots if lo-1e-9 <= r.real <= hi+1e-9][0]
        b, c, d = n1-a, m1-a, n2-m1+a
        v = 1/(1/a + 1/b + 1/c + 1/d)
        chi += (x[0,0]-a)**2/v; a_sum += x[0,0]; e_sum += a; v_sum += v; df += 1
    chi -= (a_sum-e_sum)**2/v_sum  # tarone
    return chi, df-1, stats.chi2.sf(chi, df-1)
def firth(X, y, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1/(1+np.exp(-np.clip(X@b, -30, 30))); W = mu*(1-mu)
        I = X.T@(X*W[:, None]); Ii = np.linalg.inv(I)
        h = np.einsum("ij,jk,ik->i", X*np.sqrt(W)[:, None], Ii, X*np.sqrt(W)[:, None])
        step = Ii@(X.T@(y - mu + h*(0.5 - mu))); b += step
        if np.max(np.abs(step)) < 1e-9: break
    mu = 1/(1+np.exp(-np.clip(X@b, -30, 30))); Ii = np.linalg.inv(X.T@(X*(mu*(1-mu))[:, None]))
    return b, np.sqrt(np.diag(Ii))
KEY_SN = lambda r: (r["pc"], r["namesake"])
strat = []
for m in SYS:
    T = tabs_for(m, SSA, KEY_SN); o, lo, hi, p = mh(T)
    bd = breslow_day(T, o)
    n_ssa_strata = sum(1 for x in T.values() if x[0].sum() > 0)
    # standardized rd (ssa case mix), bootstrap ci
    def srd(ks_):
        st = collections.defaultdict(lambda: [[], []])
        for k in ks_: st[KEY_SN(S[k])][0 if S[k]["group"] == SSA else 1].append(E(m, k))
        num = den = 0
        for a, b in st.values():
            if a and b: num += len(a)*(np.mean(a)-np.mean(b)); den += len(a)
        return num/den
    rd = srd(neg); bs = []
    rg = np.random.default_rng(7); byg = collections.defaultdict(list)
    for k in neg: byg[(S[k]["group"] == SSA, KEY_SN(S[k]))].append(k)
    for _ in range(1000):
        ks_ = [kk for v in byg.values() for kk in rg.choice(v, len(v))]
        bs.append(srd(ks_))
    # firth: ssa indicator + stratum dummies (same reference as mh: all other groups)
    strata = sorted({KEY_SN(S[k]) for k in neg}, key=str)
    X = np.array([[1, S[k]["group"] == SSA] + [KEY_SN(S[k]) == s for s in strata[1:]] for k in neg], float)
    y = np.array([E(m, k) for k in neg], float)
    b, se = firth(X, y)
    # firth main-effects spec: ssa + source class + namesake + both_dob + xscript (ref all other groups)
    cls = sorted({S[k]["pc"] for k in neg})
    X2 = np.array([[1, S[k]["group"] == SSA, S[k]["namesake"], S[k]["both_dob"], S[k]["script"] != "Latin-Latin"] + [S[k]["pc"] == c for c in cls if c != "PEP-PEP"] for k in neg], float)
    b2, se2 = firth(X2, y)
    # original post-hoc spec with group dummies, w.eur reference, firth instead of ml
    gl = [g for g in GROUPS if g != "W_EUROPE_NA_OCEANIA"]
    X3 = np.array([[1, S[k]["namesake"], S[k]["both_dob"], S[k]["script"] != "Latin-Latin"] + [S[k]["group"] == g for g in gl] + [S[k]["pc"] == c for c in cls if c != "PEP-PEP"] for k in neg], float)
    keep = X3.std(0) > 0; keep[0] = True
    b3, se3 = firth(X3[:, keep], y); j = 4 + gl.index(SSA); j = int(np.sum(keep[:j]))
    # leave one stratum out (mh)
    loso = []
    for s in T:
        if T[s][0].sum() == 0: continue
        o2, l2, h2, p2 = mh(tabs_for(m, SSA, KEY_SN, drop=s)); loso.append((str(s), round(o2, 2), round(p2, 4)))
    strat.append({"system": m, "mh": [round(o, 2), round(lo, 2), round(hi, 2), float(f"{p:.2g}")], "strata_with_ssa": n_ssa_strata,
                  "breslow_day": [round(bd[0], 2), bd[1], round(bd[2], 3)],
                  "std_rd_pp": [round(100*rd, 1), round(100*np.percentile(bs, 2.5), 1), round(100*np.percentile(bs, 97.5), 1)],
                  "firth_strata": [round(math.exp(b[1]), 2), round(math.exp(b[1]-1.96*se[1]), 2), round(math.exp(b[1]+1.96*se[1]), 2), float(f"{2*stats.norm.sf(abs(b[1]/se[1])):.2g}")],
                  "firth_main_effects_allothers": [round(math.exp(b2[1]), 2), round(math.exp(b2[1]-1.96*se2[1]), 2), round(math.exp(b2[1]+1.96*se2[1]), 2)],
                  "firth_groupdummies_weur_ref": [round(math.exp(b3[j]), 2), round(math.exp(b3[j]-1.96*se3[j]), 2), round(math.exp(b3[j]+1.96*se3[j]), 2)],
                  "loso_range": [min(x[1] for x in loso), max(x[1] for x in loso)], "loso_max_p": max(x[2] for x in loso), "loso": loso})
RES["ssa_stratified"] = strat

# 5. crude ssa contrast with cluster-robust se (clusters = source-dataset combination), logistic
def dskey(k): return "|".join(sorted(["+".join(sorted(M[k]["left"]["datasets"])), "+".join(sorted(M[k]["right"]["datasets"]))]))
cl = [dskey(k) for k in neg]; ucl = {c: i for i, c in enumerate(sorted(set(cl)))}; ci = np.array([ucl[c] for c in cl])
cr = []
for m in SYS:
    X = np.array([[1, S[k]["group"] == SSA] for k in neg], float); y = np.array([E(m, k) for k in neg], float)
    b = np.zeros(2)
    for _ in range(50):
        mu = 1/(1+np.exp(-X@b)); W = mu*(1-mu); b += np.linalg.solve(X.T@(X*W[:, None]), X.T@(y-mu))
    mu = 1/(1+np.exp(-X@b)); Bi = np.linalg.inv(X.T@(X*(mu*(1-mu))[:, None]))
    sc = np.zeros((len(ucl), 2)); np.add.at(sc, ci, X*(y-mu)[:, None])
    G = len(ucl); V = Bi@(sc.T@sc)@Bi*G/(G-1); se_cr = math.sqrt(V[1, 1]); se_m = math.sqrt(Bi[1, 1])
    cr.append({"system": m, "or": round(math.exp(b[1]), 2), "se_model": round(se_m, 3), "se_cluster": round(se_cr, 3), "p_cluster": float(f"{2*stats.norm.sf(abs(b[1]/se_cr)):.2g}"), "clusters": G})
RES["ssa_crude_cluster_robust"] = cr

# 6. calibration-in-the-large + murphy decomposition per group (llms)
cal = []
for m in LLMS:
    for g in GROUPS + ["ALL"]:
        ks = [k for k in main if g == "ALL" or S[k]["group"] == g]
        p = np.array([runs[m][k]["p_same"]/100 for k in ks]); yy = np.array([S[k]["label"] == "positive" for k in ks], float)
        bins = np.minimum((p*10).astype(int), 9); ybar = yy.mean(); rel = res_ = 0
        for bb in range(10):
            s = bins == bb
            if s.any(): rel += s.mean()*(p[s].mean()-yy[s].mean())**2; res_ += s.mean()*(yy[s].mean()-ybar)**2
        cal.append([m, g, len(ks), round(p.mean(), 3), round(ybar, 3), round(p.mean()-ybar, 3), round(rel, 4), round(res_, 4), round(ybar*(1-ybar), 4), round(np.mean((p-yy)**2), 4)])
with open(os.path.join(OUT, "calibration_murphy.tsv"), "w") as f:
    f.write("system\tgroup\tn\tmean_p\tobs\tcitl\treliability\tresolution\tuncertainty\tbrier\n")
    for r in cal: f.write("\t".join(map(str, r)) + "\n")
# also negatives only: mean p_same on negatives by group
RES["citl_ssa"] = {r[0]: r[5] for r in cal if r[1] == SSA}

# 7. cross-script: shared-script route in shown fields, and llm misses where none
def scr(s):
    c = collections.Counter()
    for ch in s:
        if ch.isalpha():
            n = unicodedata.name(ch, "")
            c["Latin" if n.startswith("LATIN") else "Cyrillic" if n.startswith("CYRILLIC") else "Arabic" if n.startswith("ARABIC") else "CJK" if n.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")) else "Other"] += 1
    return c.most_common(1)[0][0] if c else None
def forms(rec): return {scr(x) for x in rec.get("name", []) + rec.get("alias", [])} - {None}
xs = {}
for sc_ in ["Cyrillic-Latin", "Arabic-Latin", "CJK-Latin"]:
    ks = [k for k, r in S.items() if r["split"] in ("main", "script") and r["label"] == "positive" and r["script"] == sc_ and k not in NN]
    sh = [k for k in ks if forms(S[k]["A"]) & forms(S[k]["B"])]; no = [k for k in ks if k not in sh]
    lat = [k for k in ks if "Latin" in forms(S[k]["A"]) and "Latin" in forms(S[k]["B"])]
    xs[sc_] = {"n": len(ks), "shared_any_script": len(sh), "latin_both": len(lat), "no_shared": len(no),
               "miss_no_shared": {m: sum(E(m, k) for k in no) for m in SYS}}
RES["cross_script"] = xs
RES["other_script_main_pos"] = dict(collections.Counter(S[k]["script"] for k in pos if S[k]["script"] not in ("Latin-Latin", "Cyrillic-Latin", "Arabic-Latin", "CJK-Latin")))
ll = [k for k in pos if S[k]["script"] == "Latin-Latin"]
RES["jw_fnr_latin_latin"] = [sum(E("JW-0.90", k) for k in ll), len(ll)]; RES["jw_fnr_all"] = [sum(E("JW-0.90", k) for k in pos), len(pos)]

# 8. claude reasoning tokens (main, valid)
R = runs["Claude-Opus-5.5"]; rt = [((R[k].get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for k in main]
RES["claude_reasoning_tokens"] = {"mean": round(float(np.mean(rt)), 2), "share_gt0": round(float(np.mean(np.array(rt) > 0)), 3), "max": int(max(rt))}

# 9. expected cost per 1,000 candidate pairs, units of c_fp, by model x group, prevalence 1e-3
ec = []
for m in SYS:
    for g in GROUPS + ["ALL"]:
        kn = [k for k in neg if g == "ALL" or S[k]["group"] == g]; kp = [k for k in pos if g == "ALL" or S[k]["group"] == g]
        fpr = np.mean([E(m, k) for k in kn]); fnr = np.mean([E(m, k) for k in kp])
        for R_ in (10, 100, 1000, 10000, 100000):
            for pi in (1e-3, 1e-4):
                ec.append([m, g, R_, pi, round(1000*((1-pi)*fpr + R_*pi*fnr), 3), round(fpr, 4), round(fnr, 4)])
with open(os.path.join(OUT, "expected_cost.tsv"), "w") as f:
    f.write("system\tgroup\tcost_ratio\tprevalence\tcost_per_1000\tfpr\tfnr\n")
    for r in ec: f.write("\t".join(map(str, r)) + "\n")

json.dump(RES, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in RES.items() if k != "ssa_stratified"}, indent=0, default=str)[:6000])
for s in strat: print({k: v for k, v in s.items() if k != "loso"})
