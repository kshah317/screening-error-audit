"""post-hoc (not in the frozen plan): where do false matches come from, by source list?
uses the 'datasets' field of each side from the raw pairs file (results/v1_posthoc_source/source_meta.jsonl).
main-sample negatives only (fpr). change #5 removes positives only, so negatives are unchanged."""
import json, os, sys, collections
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import ROOT, GROUPS, LLMS, BASE, load, wilson, newcombe, fisher, logit_irls

OUT = os.path.join(ROOT, "results", "v1_posthoc_source")
PEP = {"wikidata", "ann_pep_positions", "everypolitician", "us_cia_world_leaders", "ng_chipper_peps",
       "cn_peoples_congress_wikipedia", "ch_parlament", "ve_asamblea_nacional", "in_sansad",
       "de_abgeordnetenwatch", "us_plural_legislators", "br_pep", "us_plum_book", "hk_legco", "sg_gov_dir",
       "cu_inventario_legislatura", "ge_declarations", "ann_graph_topics", "md_rise_profiles"}
SAN_KEYS = ("sanction", "ofac", "trade_csl", "eu_fsf", "gels_avoir", "freez", "travel_bans", "hmt", "fcdo",
            "sema", "jp_mof", "nsdc", "un_sc", "sfms", "za_fic", "nctc", "tr_fcib", "terror", "ar_repet",
            "id_dttot", "th_designated", "il_wmd", "klepto", "magnitsky", "afmrk", "kg_fiu", "iq_aml",
            "in_mha_banned", "bg_omnio", "ee_international", "lt_fiu", "lv_fiu")

def side_class(dsets):
    d = set(dsets)
    if "pk_proscribed_persons" in d: return "PKPROS"
    if any(k in x for x in d for k in SAN_KEYS): return "SAN"
    if d and d <= PEP | {x for x in d if x.startswith("wd_")}: return "PEP"
    if d & PEP: return "PEP"
    return "OTH"

def pair_class(m):
    return "-".join(sorted([side_class(m["left"]["datasets"]), side_class(m["right"]["datasets"])]))

def main():
    S = {}
    for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8"):
        r = json.loads(l); S[r["pair_id"]] = r
    M = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(OUT, "source_meta.jsonl"))}
    neg = [k for k, r in S.items() if r["split"] == "main" and r["label"] == "negative" and r["group"] in GROUPS]
    for k in neg: S[k]["pc"] = pair_class(M[k])
    systems = {**LLMS, **BASE}
    runs = {m: load(f) for m, f in systems.items()}
    def fp(m, k): return int(runs[m][k]["match"] == "yes")
    classes = sorted({S[k]["pc"] for k in neg}, key=lambda c: -sum(S[k]["pc"] == c for k in neg))

    # t1: composition of negatives by source class, per group
    rows = []
    for g in GROUPS:
        ks = [k for k in neg if S[k]["group"] == g]
        rows.append([g, len(ks)] + [sum(S[k]["pc"] == c for k in ks) for c in classes])
    w(OUT, "t1_composition.tsv", ["group", "n_neg"] + classes, rows)

    # t2: fpr per group x source class x system (+ namesake count)
    rows = []
    for g in GROUPS:
        for c in classes:
            ks = [k for k in neg if S[k]["group"] == g and S[k]["pc"] == c]
            if not ks: continue
            rows.append([g, c, len(ks), sum(S[k]["namesake"] for k in ks)] +
                        [round(100 * sum(fp(m, k) for k in ks) / len(ks), 1) for m in systems])
    w(OUT, "t2_fpr_by_group_source.tsv", ["group", "source_class", "n", "namesake"] + list(systems), rows)

    # t3: each focal group vs pooled others, stratified by source class (mantel-haenszel or + cmh test),
    # plus crude and leave-one-class-out fpr
    rows = []
    for g in ["SUB_SAHARAN_AFRICA", "IR_AF_PK", "SOUTH_SE_ASIA"]:
        for m in systems:
            tabs = []
            for c in classes:
                a = [fp(m, k) for k in neg if S[k]["pc"] == c and S[k]["group"] == g]
                b = [fp(m, k) for k in neg if S[k]["pc"] == c and S[k]["group"] != g]
                if a and b: tabs.append(np.array([[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]]))
            num = sum(t[0, 0] * t[1, 1] / t.sum() for t in tabs); den = sum(t[0, 1] * t[1, 0] / t.sum() for t in tabs)
            or_mh = num / den if den else float("inf")
            # cmh chi-square (no continuity correction)
            A = sum(t[0, 0] for t in tabs)
            E = sum(t[0].sum() * t[:, 0].sum() / t.sum() for t in tabs)
            V = sum(t[0].sum() * t[1].sum() * t[:, 0].sum() * t[:, 1].sum() / (t.sum() ** 2 * (t.sum() - 1)) for t in tabs if t.sum() > 1)
            p = stats.chi2.sf((A - E) ** 2 / V, 1) if V > 0 else float("nan")
            ka = [k for k in neg if S[k]["group"] == g]; kb = [k for k in neg if S[k]["group"] != g]
            rows.append([g, m, len(tabs), round(100 * np.mean([fp(m, k) for k in ka]), 1),
                         round(100 * np.mean([fp(m, k) for k in kb]), 1), round(or_mh, 2), f"{p:.2e}"])
    w(OUT, "t3_mh_vs_others_by_source.tsv", ["group", "system", "strata", "fpr_group", "fpr_others", "or_mh", "p_cmh"], rows)

    # t4: post-hoc logit = pre-specified covariates + source-class dummies
    rows = []
    gref, cref = "W_EUROPE_NA_OCEANIA", "PEP-PEP"
    gl = [g for g in GROUPS if g != gref]; cl = [c for c in classes if c != cref]
    for m in systems:
        X, y = [], []
        for k in neg:
            r = S[k]
            X.append([1, r["namesake"], r["both_dob"], r["script"] != "Latin-Latin"] +
                     [r["group"] == g for g in gl] + [r["pc"] == c for c in cl]); y.append(fp(m, k))
        X = np.array(X, float); y = np.array(y, float)
        keep = X.std(0) > 0; keep[0] = True
        names = np.array(["const", "namesake", "both_dob", "xscript"] + gl + cl)[keep]
        beta, se, ok = logit_irls(X[:, keep], y)
        for n_, b_, s_ in zip(names, beta, se):
            if n_ in ("SUB_SAHARAN_AFRICA", "IR_AF_PK", "SOUTH_SE_ASIA", "namesake", "both_dob") or n_ in cl:
                rows.append([m, n_, round(float(np.exp(b_)), 2), round(float(np.exp(b_ - 1.96 * s_)), 2),
                             round(float(np.exp(b_ + 1.96 * s_)), 2), f"{2 * stats.norm.sf(abs(b_ / s_)):.2e}", ok])
    w(OUT, "t4_logit_with_source.tsv", ["system", "term", "or", "lo95", "hi95", "p", "fit_ok"], rows)

    # t5: ir_af_pk split by pk list vs rest; and ir_af_pk without pk-pk vs other groups
    rows = []
    for m in systems:
        a = [fp(m, k) for k in neg if S[k]["group"] == "IR_AF_PK" and S[k]["pc"] == "PKPROS-PKPROS"]
        b = [fp(m, k) for k in neg if S[k]["group"] == "IR_AF_PK" and S[k]["pc"] != "PKPROS-PKPROS"]
        o = [fp(m, k) for k in neg if S[k]["group"] != "IR_AF_PK"]
        lo, hi = newcombe(sum(b), len(b), sum(o), len(o)); d = np.mean(b) - np.mean(o)
        rows.append([m, len(a), round(100 * np.mean(a), 1), len(b), round(100 * np.mean(b), 1),
                     round(100 * np.mean(o), 1), round(100 * d, 1), round(100 * lo, 1), round(100 * hi, 1),
                     f"{fisher(sum(b), len(b), sum(o), len(o)):.2e}"])
    w(OUT, "t5_irafpk_pklist.tsv", ["system", "n_pkpk", "fpr_pkpk", "n_rest", "fpr_rest", "fpr_othergroups",
                                   "diff_rest_vs_others_pp", "lo95", "hi95", "p_fisher"], rows)

    # t6: ssa without each source class (leave-one-class-out) vs others without that class
    rows = []
    for m in systems:
        for c in classes:
            a = [fp(m, k) for k in neg if S[k]["group"] == "SUB_SAHARAN_AFRICA" and S[k]["pc"] != c]
            o = [fp(m, k) for k in neg if S[k]["group"] != "SUB_SAHARAN_AFRICA" and S[k]["pc"] != c]
            if len(a) == 128: continue
            lo, hi = newcombe(sum(a), len(a), sum(o), len(o)); d = np.mean(a) - np.mean(o)
            rows.append([m, c, len(a), round(100 * np.mean(a), 1), round(100 * np.mean(o), 1),
                         round(100 * d, 1), round(100 * lo, 1), round(100 * hi, 1)])
    w(OUT, "t6_ssa_leave_one_source_out.tsv", ["system", "dropped_class", "n_ssa", "fpr_ssa", "fpr_others", "diff_pp", "lo95", "hi95"], rows)

def w(out, name, hdr, rows):
    with open(os.path.join(out, name), "w", encoding="utf-8") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows: f.write("\t".join(str(x) for x in r) + "\n")

if __name__ == "__main__":
    main()
