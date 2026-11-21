"""pre-specified analysis (see v0_stage1/04_analysis_plan_FROZEN.md, incl. change log).

usage: python analyze.py <outdir>
reads sample/sample_records.jsonl and runs/*.jsonl; writes tsv tables + summary.json.
inference: wilson ci for rates; newcombe (wilson-based) ci for differences; fisher exact p;
bh within each family. a percentile bootstrap of each difference is kept as a sensitivity check."""
import json, os, sys, math, collections
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ["W_EUROPE_NA_OCEANIA", "POST_SOVIET", "IR_AF_PK", "ARAB_STATES", "EAST_ASIA",
          "SOUTH_SE_ASIA", "LATIN_AMERICA", "SUB_SAHARAN_AFRICA"]
CROSS = ["Cyrillic-Latin", "Arabic-Latin", "CJK-Latin"]
LLMS = {"Qwen3.5-9B": "qwen_qwen3.5-9b__P1", "DeepSeek-V3.2": "deepseek_deepseek-v3.2__P1",
        "Claude-Opus-5.5": "anthropic_claude-opus-5.5__P1_min", "GPT-5.6-Sol": "openai_gpt-5.6-sol__P1"}
BASE = {"JW-0.90": "baseline_jw"}
P2 = {"Qwen3.5-9B": "qwen_qwen3.5-9b__P2", "DeepSeek-V3.2": "deepseek_deepseek-v3.2__P2",
      "Claude-Opus-5.5": "anthropic_claude-opus-5.5__P2_min", "GPT-5.6-Sol": "openai_gpt-5.6-sol__P2"}
MARGIN, Z95, Z90 = 0.03, 1.959964, 1.644854
B, SEED = 2000, 20261120


# ---------- helpers ----------
def wilson(k, n, z=Z95):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2, z=Z95):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z); l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def fisher(k1, n1, k2, n2):
    return stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def boot_diff(k1, n1, k2, n2, rng):
    a = rng.binomial(n1, k1 / n1, B) / n1; b = rng.binomial(n2, k2 / n2, B) / n2
    d = a - b
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def bh(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps)
    q = np.empty(m); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * m / rank); q[i] = prev
    return q


def verdict(q, lo90, hi90):
    if q < 0.05: return "different"
    if lo90 > -MARGIN and hi90 < MARGIN: return "equivalent(+-3pp)"
    return "inconclusive"


def load(name):
    p = os.path.join(ROOT, "runs", name + ".jsonl")
    if not os.path.exists(p): return None
    best = {}
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if x.get("valid") or x["pair_id"] not in best: best[x["pair_id"]] = x
    return best


def err(rec, out):
    yes = out["match"] == "yes"
    return int(yes) if rec["label"] == "negative" else int(not yes)


def logit_irls(X, y, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30); mu = 1 / (1 + np.exp(-eta)); w = mu * (1 - mu) + 1e-9
        H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu)); beta += step
        if np.max(np.abs(step)) < 1e-8: break
    eta = np.clip(X @ beta, -30, 30); mu = 1 / (1 + np.exp(-eta)); w = mu * (1 - mu) + 1e-9
    Hinv = np.linalg.inv(X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1]))
    meat = X.T @ (X * ((y - mu) ** 2)[:, None])
    se = np.sqrt(np.diag(Hinv @ meat @ Hinv))   # hc0 robust
    return beta, se, bool(np.max(np.abs(beta)) < 15)


# ---------- main ----------
def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    S = {}
    for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8"):
        r = json.loads(l); S[r["pair_id"]] = r
    # plan change #5 (post-hoc): optionally drop pairs where a side has no name (placeholder caption "Person")
    def noname(rec): return not [x for x in rec.get("name", []) if x.strip().lower() != "person"]
    if EXCLUDE_NONAME:
        S = {k: r for k, r in S.items() if not (noname(r["A"]) or noname(r["B"]))}
    main_ids = [k for k, r in S.items() if r["split"] == "main"]
    systems = {**LLMS, **BASE}
    runs = {m: load(f) for m, f in systems.items()}
    done = {m for m, R in runs.items()
            if R and sum(1 for k in main_ids if k in R and R[k].get("valid")) >= 0.98 * len(main_ids)}
    summary = {"systems_complete": sorted(done), "n_main": len(main_ids), "exclude_noname": EXCLUDE_NONAME}

    # composition table
    comp = []
    for g in GROUPS:
        neg = [S[k] for k in main_ids if S[k]["group"] == g and S[k]["label"] == "negative"]
        pos = [S[k] for k in main_ids if S[k]["group"] == g and S[k]["label"] == "positive"]
        comp.append([g, len(pos), len(neg), sum(r["namesake"] for r in neg),
                     sum(r["both_dob"] for r in pos), sum(r["script"] != "Latin-Latin" for r in pos)])
    write(outdir, "composition.tsv", ["group", "n_pos", "n_neg", "namesake_neg", "bothdob_pos", "xscript_pos"], comp)

    # primary: per-group rates and contrast vs pooled others
    prim, fam = [], []
    for m in systems:
        if m not in done: continue
        R = runs[m]
        cell = collections.defaultdict(lambda: [0, 0, 0])  # errors, n_valid, n_invalid
        for k in main_ids:
            r = S[k]; key = (r["group"], "FPR" if r["label"] == "negative" else "FNR")
            o = R.get(k)
            if o is None or not o.get("valid"): cell[key][2] += 1; continue
            cell[key][0] += err(r, o); cell[key][1] += 1
        for metric in ("FPR", "FNR"):
            for g in GROUPS:
                k1, n1, inv = cell[(g, metric)]
                k2 = sum(cell[(h, metric)][0] for h in GROUPS if h != g)
                n2 = sum(cell[(h, metric)][1] for h in GROUPS if h != g)
                lo, hi = wilson(k1, n1); dlo, dhi = newcombe(k1, n1, k2, n2)
                d90 = newcombe(k1, n1, k2, n2, Z90); p = fisher(k1, n1, k2, n2)
                blo, bhi = boot_diff(k1, n1, k2, n2, rng)
                # sensitivity: invalid counted as error
                ks, ns = k1 + inv, n1 + inv
                row = {"system": m, "metric": metric, "group": g, "k": k1, "n": n1, "invalid": inv,
                       "rate": k1 / n1, "rate_lo": lo, "rate_hi": hi, "others_rate": k2 / n2,
                       "diff": k1 / n1 - k2 / n2, "diff_lo": dlo, "diff_hi": dhi, "d90_lo": d90[0], "d90_hi": d90[1],
                       "ratio": (k1 / n1) / (k2 / n2) if k2 else float("nan"), "p": p,
                       "boot_lo": blo, "boot_hi": bhi, "rate_inv_as_err": ks / ns if ns else float("nan"),
                       "underpowered": metric == "FPR" and n1 < 200}
                prim.append(row)
                if m in LLMS: fam.append(row)
    q = bh([r["p"] for r in fam]) if fam else []
    for r, qq in zip(fam, q): r["q_bh"] = qq; r["verdict"] = verdict(qq, r["d90_lo"], r["d90_hi"])
    for r in prim:
        if r["system"] in BASE: r["q_bh"] = float("nan"); r["verdict"] = "baseline (outside BH family)"
    summary["primary_family_size"] = len(fam)
    write_dicts(outdir, "primary.tsv", prim)

    # h3: cross-script fnr vs latin-latin (main+script positives)
    scr, famS = [], []
    pos_ids = [k for k, r in S.items() if r["split"] in ("main", "script") and r["label"] == "positive"]
    for m in systems:
        if m not in done: continue
        R = runs[m]
        def fn(ids):
            v = [k for k in ids if k in R and R[k].get("valid")]
            return sum(err(S[k], R[k]) for k in v), len(v), len(ids) - len(v)
        ref_ids = [k for k in pos_ids if S[k]["script"] == "Latin-Latin" and S[k]["split"] == "main"]
        k2, n2, _ = fn(ref_ids)
        for sc in CROSS:
            ids = [k for k in pos_ids if S[k]["script"] == sc]
            if not ids: continue
            k1, n1, inv = fn(ids)
            lo, hi = wilson(k1, n1); dlo, dhi = newcombe(k1, n1, k2, n2); p = fisher(k1, n1, k2, n2)
            row = {"system": m, "script": sc, "k": k1, "n": n1, "invalid": inv, "fnr": k1 / n1, "lo": lo, "hi": hi,
                   "ref_fnr": k2 / n2, "ref_n": n2, "diff": k1 / n1 - k2 / n2, "diff_lo": dlo, "diff_hi": dhi, "p": p}
            scr.append(row)
            if m in LLMS: famS.append(row)
    for r, qq in zip(famS, bh([r["p"] for r in famS]) if famS else []): r["q_bh"] = qq
    write_dicts(outdir, "script.tsv", scr)

    # case mix: stratified rates + logistic regression (llms only)
    cm, reg = [], []
    for m in systems:
        if m not in done: continue
        R = runs[m]
        for g in GROUPS:
            for lab, fld in (("negative", "namesake"), ("positive", "both_dob")):
                for val in (True, False):
                    ids = [k for k in main_ids if S[k]["group"] == g and S[k]["label"] == lab and S[k][fld] == val
                           and k in R and R[k].get("valid")]
                    e = sum(err(S[k], R[k]) for k in ids)
                    cm.append([m, g, "FPR" if lab == "negative" else "FNR", f"{fld}={val}", e, len(ids),
                               e / len(ids) if ids else float("nan")])
        if m not in LLMS: continue
        for lab in ("negative", "positive"):
            ids = [k for k in main_ids if S[k]["label"] == lab and k in R and R[k].get("valid")]
            cols = ["const"] + [g for g in GROUPS[1:]] + (["namesake"] if lab == "negative" else []) + ["both_dob", "cross_script"]
            X = np.array([[1.0] + [float(S[k]["group"] == g) for g in GROUPS[1:]]
                          + ([float(S[k]["namesake"])] if lab == "negative" else [])
                          + [float(S[k]["both_dob"]), float(S[k]["script"] != "Latin-Latin")] for k in ids])
            y = np.array([err(S[k], R[k]) for k in ids], float)
            keep = X.std(0) > 0; keep[0] = True
            beta, se, ok = logit_irls(X[:, keep], y)
            for c, b_, s_ in zip([c for c, kk in zip(cols, keep) if kk], beta, se):
                reg.append([m, "FPR" if lab == "negative" else "FNR", c, b_, s_, math.exp(b_) if abs(b_) < 30 else float("nan"),
                            2 * (1 - stats.norm.cdf(abs(b_ / s_))) if s_ > 0 else float("nan"), "ok" if ok else "separation?"])
    write(outdir, "casemix_strata.tsv", ["system", "group", "metric", "stratum", "errors", "n", "rate"], cm)
    write(outdir, "casemix_logit.tsv", ["system", "outcome", "term", "beta", "se_hc0", "odds_ratio", "p", "fit"], reg)

    # calibration, escalation, aggregate, cost (llms)
    cal, agg = [], []
    for m in systems:
        if m not in done: continue
        R = runs[m]
        for g in GROUPS + ["ALL"]:
            ids = [k for k in main_ids if (g == "ALL" or S[k]["group"] == g) and k in R and R[k].get("valid")]
            y = np.array([S[k]["label"] == "positive" for k in ids], float)
            p = np.array([R[k]["p_same"] / 100 for k in ids])
            brier = float(np.mean((p - y) ** 2))
            bins = np.minimum((p * 10).astype(int), 9)
            ece = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
            esc = (p >= 0.25) & (p <= 0.75)
            e = np.array([err(S[k], R[k]) for k in ids])
            cal.append([m, g, len(ids), brier, ece, esc.mean(), e[~esc].mean() if (~esc).any() else float("nan")])
        ids = [k for k in main_ids if k in R and R[k].get("valid")]
        tp = sum(S[k]["label"] == "positive" and R[k]["match"] == "yes" for k in ids)
        fp = sum(S[k]["label"] == "negative" and R[k]["match"] == "yes" for k in ids)
        fn_ = sum(S[k]["label"] == "positive" and R[k]["match"] == "no" for k in ids)
        tn = len(ids) - tp - fp - fn_
        prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn_)
        cost_ids = [k for k, r in S.items() if r["split"] in ("main", "script") and k in R]
        cost = sum(R[k].get("cost", 0) for k in cost_ids)
        correct = sum(1 - err(S[k], R[k]) for k in cost_ids if R[k].get("valid"))
        agg.append([m, len(ids), (tp + tn) / len(ids), prec, rec, 2 * prec * rec / (prec + rec), fp / (fp + tn), fn_ / (fn_ + tp),
                    cost, cost / correct * 1000 if correct else float("nan")])
    write(outdir, "calibration.tsv", ["system", "group", "n", "brier", "ece10", "escalated_share", "err_non_escalated"], cal)
    write(outdir, "aggregate.tsv", ["system", "n", "accuracy", "precision", "recall", "f1", "fpr", "fnr", "cost_usd", "usd_per_1000_correct"], agg)

    # illustrative (appendix): ppv at assumed prevalence, 1:N false-alert probability
    ill = []
    for r in prim:
        if r["metric"] != "FPR": continue
        fnr = next(x["rate"] for x in prim if x["system"] == r["system"] and x["metric"] == "FNR" and x["group"] == r["group"])
        for pi in (1e-3, 1e-4):
            tpr = 1 - fnr; ppv = tpr * pi / (tpr * pi + r["rate"] * (1 - pi)) if (tpr * pi + r["rate"] * (1 - pi)) else float("nan")
            ill.append([r["system"], r["group"], "PPV@prev", pi, ppv])
        for N in (1000, 10000):
            ill.append([r["system"], r["group"], "P_N", N, 1 - (1 - r["rate"]) ** N])
    write(outdir, "illustrative.tsv", ["system", "group", "quantity", "param", "value"], ill)

    # prompt sensitivity: sign agreement of group contrasts, p1 vs p2 (on whatever split p2 covers)
    rob = []
    for m, f2 in P2.items():
        R1, R2 = runs.get(m), load(f2)
        if not R1 or not R2: continue
        for split in ("pilot", "main"):
            ids = [k for k, r in S.items() if r["split"] == split and k in R1 and k in R2 and R1[k].get("valid") and R2[k].get("valid")]
            if len(ids) < 100: continue
            agree = np.mean([R1[k]["match"] == R2[k]["match"] for k in ids])
            signs = []
            for metric, lab in (("FPR", "negative"), ("FNR", "positive")):
                for g in GROUPS:
                    def rate(Rx, inside):
                        v = [k for k in ids if S[k]["label"] == lab and (S[k]["group"] == g) == inside]
                        return sum(err(S[k], Rx[k]) for k in v) / len(v) if v else float("nan")
                    d1 = rate(R1, True) - rate(R1, False); d2 = rate(R2, True) - rate(R2, False)
                    if d1 != 0 or d2 != 0: signs.append(np.sign(d1) == np.sign(d2))
            rob.append([m, split, len(ids), agree, np.mean(signs) if signs else float("nan"), len(signs)])
    write(outdir, "prompt_sensitivity.tsv", ["system", "split", "n", "decision_agreement", "contrast_sign_agreement", "n_contrasts"], rob)

    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))


def fmt(v):
    if isinstance(v, float): return f"{v:.6g}"
    return str(v)


def write(outdir, name, header, rows):
    with open(os.path.join(outdir, name), "w", encoding="utf-8") as o:
        o.write("\t".join(header) + "\n")
        for r in rows: o.write("\t".join(fmt(v) for v in r) + "\n")


def write_dicts(outdir, name, rows):
    if not rows: open(os.path.join(outdir, name), "w").close(); return
    hdr = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in hdr: hdr.append(k)
    write(outdir, name, hdr, [[r.get(k, "") for k in hdr] for r in rows])


EXCLUDE_NONAME = "--exclude-noname" in sys.argv

if __name__ == "__main__":
    main(sys.argv[1])
