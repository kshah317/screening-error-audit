"""derived from the pre-specified escalation analysis (plan §6 secondary 4): share of each error type
that falls inside the 25-75 p_same band. corrected sample (nameless pairs excluded, change 5)."""
import json, os, sys
sys.argv = [sys.argv[0], "--exclude-noname"]
import analyze as A
S = {}
for l in open(os.path.join(A.ROOT, "sample", "sample_records.jsonl"), encoding="utf-8"):
    r = json.loads(l); S[r["pair_id"]] = r
noname = lambda rec: not [x for x in rec.get("name", []) if x.strip().lower() != "person"]
S = {k: r for k, r in S.items() if r["split"] == "main" and not (noname(r["A"]) or noname(r["B"]))}
rows = [["system", "scope", "n_pairs", "escalated", "fp", "fp_in_band", "fn", "fn_in_band"]]
for m, f in A.LLMS.items():
    R = A.load(f)
    for scope in ["ALL", "SUB_SAHARAN_AFRICA"]:
        ids = [k for k in S if (scope == "ALL" or S[k]["group"] == scope) and k in R and R[k].get("valid")]
        band = lambda k: 25 <= R[k]["p_same"] <= 75
        fp = [k for k in ids if S[k]["label"] == "negative" and R[k]["match"] == "yes"]
        fn = [k for k in ids if S[k]["label"] == "positive" and R[k]["match"] == "no"]
        rows.append([m, scope, len(ids), sum(map(band, ids)), len(fp), sum(map(band, fp)), len(fn), sum(map(band, fn))])
out = os.path.join(A.ROOT, "results", "v1_corrected", "escalation_capture.tsv")
open(out, "w").write("\n".join("\t".join(map(str, r)) for r in rows) + "\n")
print(open(out).read())
