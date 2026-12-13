"""v3 (post-hoc): stream the pairs file once and keep (1) full raw records for every sampled pair,
(2) every sub-saharan person-person negative, (3) counts of pairs excluded by the all-codes-in-one-group rule.
prints aggregate counts only."""
import gzip, json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from audit_groups_lib import pair_group, codes, CODE2G
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "work", "v3"); os.makedirs(OUT, exist_ok=True)
sel = json.load(open(os.path.join(ROOT, "sample", "selected.json")))
lines = {s["line"] for s in sel}
touch = collections.defaultdict(collections.Counter)
with gzip.open(os.path.join(ROOT, "data", "pairs-20251209.json.gz"), "rt", encoding="utf-8") as f, \
     open(os.path.join(OUT, "raw_sample.jsonl"), "w", encoding="utf-8") as o1, \
     open(os.path.join(OUT, "raw_ssa_neg.jsonl"), "w", encoding="utf-8") as o2:
    for i, line in enumerate(f):
        if not line.strip(): continue
        d = json.loads(line)
        l, r, j = d["left"], d["right"], d.get("judgement")
        if l.get("schema") != "Person" or r.get("schema") != "Person" or j not in ("positive", "negative"): continue
        g = pair_group(l, r)
        if i in lines: o1.write(json.dumps({"line": i, **d}, ensure_ascii=False) + "\n")
        if g == "SUB_SAHARAN_AFRICA" and j == "negative": o2.write(json.dumps({"line": i, **d}, ensure_ascii=False) + "\n")
        if g in ("MIXED",):
            for gg in {CODE2G.get(c, "OTHER") for c in codes(l) | codes(r)}: touch[gg][j] += 1
        touch["_" + g][j] += 1
json.dump({k: dict(v) for k, v in touch.items()}, open(os.path.join(OUT, "exclusion_touch.json"), "w"), indent=1)
print("done")
