"""Stratified, entity-disjoint sampler for OpenSanctions Pairs (Person-Person).

step 1 (scan):    python sample_pairs.py scan  <pairs.json.gz> <workdir>
step 2 (select):  python sample_pairs.py select <workdir>
step 3 (extract): python sample_pairs.py extract <pairs.json.gz> <workdir>

prints aggregate counts only; never prints names or record details."""
import gzip, json, sys, os, random, pickle, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_groups_lib import pair_group, pair_script, norm

SEED = 20261120
PRIMARY = ["POST_SOVIET", "W_EUROPE_NA_OCEANIA", "IR_AF_PK", "ARAB_STATES",
           "EAST_ASIA", "SOUTH_SE_ASIA", "LATIN_AMERICA", "SUB_SAHARAN_AFRICA"]
CROSS = ["Cyrillic-Latin", "Arabic-Latin", "CJK-Latin"]
N_MAIN, N_PILOT_PER_GROUP, N_SCRIPT = 300, 25, 200
PERSON_CAP = 1  # max sampled pairs per corpus person cluster (plan change #1)


class UF:
    def __init__(self): self.p = {}
    def find(self, x):
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[a] = b


def scan(src, wd):
    rows, uf = [], UF()
    with gzip.open(src, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip(): continue
            d = json.loads(line)
            l, r, j = d["left"], d["right"], d.get("judgement")
            if l.get("schema") != "Person" or r.get("schema") != "Person": continue
            if j not in ("positive", "negative"): continue
            lp, rp = l.get("properties", {}), r.get("properties", {})
            if j == "positive": uf.union(l["id"], r["id"])
            nl, nr = norm(l.get("caption", "")), norm(r.get("caption", ""))
            same_cap = nl == nr and nl != ""
            shared_id = bool(set(lp.get("idNumber", [])) & set(rp.get("idNumber", []))
                             or set(lp.get("passportNumber", [])) & set(rp.get("passportNumber", [])))
            both_dob = bool(lp.get("birthDate")) and bool(rp.get("birthDate"))
            rows.append((i, l["id"], r["id"], j, pair_group(l, r), pair_script(l, r),
                         same_cap, shared_id, both_dob))
    clus = {e: uf.find(e) for e in uf.p}
    os.makedirs(wd, exist_ok=True)
    with open(os.path.join(wd, "scan.pkl"), "wb") as o:
        pickle.dump({"rows": rows, "clus": clus}, o)
    print("scanned person pairs", len(rows), "entities in positive clusters", len(clus))


def select(wd):
    S = pickle.load(open(os.path.join(wd, "scan.pkl"), "rb"))
    rows = S["rows"]
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    used = collections.Counter()  # pairs per person cluster in the sample
    C = S["clus"]
    picked = []   # (row_index, split, stratum)
    taken = set()  # row indices already picked (a row enters at most one split)

    def eligible(r):
        _, li, ri, j, g, s, same_cap, shared_id, _ = r
        if j == "positive" and (same_cap or shared_id): return False
        return used[C.get(li, li)] < PERSON_CAP and used[C.get(ri, ri)] < PERSON_CAP

    def take(split, want, pred):
        cnt = collections.Counter()
        for k in order:
            r = rows[k]
            key = pred(r)
            if k in taken or key is None or cnt[key] >= want.get(key, 0) or not eligible(r): continue
            taken.add(k)
            used[C.get(r[1], r[1])] += 1; used[C.get(r[2], r[2])] += 1
            cnt[key] += 1
            picked.append((k, split, key))
        return cnt

    # pilot first: 25 per group, split ~13 pos / 12 neg
    pw = {}
    for g in PRIMARY:
        pw[(g, "positive")] = 13; pw[(g, "negative")] = 12
    cp = take("pilot", pw, lambda r: (r[4], r[3]) if r[4] in PRIMARY else None)
    mw = {(g, j): N_MAIN for g in PRIMARY for j in ("positive", "negative")}
    cm = take("main", mw, lambda r: (r[4], r[3]) if r[4] in PRIMARY else None)
    sw = {s: N_SCRIPT for s in CROSS}
    cs = take("script", sw, lambda r: r[5] if (r[3] == "positive" and r[5] in CROSS) else None)

    rows_rng = random.Random(SEED + 1)
    out = []
    for k, split, key in picked:
        i, li, ri, j, g, s, same_cap, shared_id, both_dob = rows[k]
        out.append({"line": i, "left_id": li, "right_id": ri, "label": j, "group": g,
                    "script": s, "namesake": bool(j == "negative" and same_cap),
                    "both_dob": both_dob, "split": split,
                    "swap": rows_rng.random() < 0.5,
                    "clus_l": S["clus"].get(li, li), "clus_r": S["clus"].get(ri, ri)})
    with open(os.path.join(wd, "selected.json"), "w") as o:
        json.dump(out, o)
    man = {"seed": SEED, "pilot": {f"{a}|{b}": v for (a, b), v in sorted(cp.items())},
           "main": {f"{a}|{b}": v for (a, b), v in sorted(cm.items())},
           "script": dict(cs), "total": len(out)}
    with open(os.path.join(wd, "manifest.json"), "w") as o:
        json.dump(man, o, indent=1)
    print(json.dumps(man, indent=1))


KEEP = [("name", 3), ("alias", 5), ("birthDate", 3), ("nationality", 3), ("country", 3),
        ("birthPlace", 3), ("gender", 3)]


def trim(e):
    p = e.get("properties", {})
    out = {}
    for k, cap in KEEP:
        v = [x for x in p.get(k, []) if isinstance(x, str) and x.strip()]
        # dedupe, keep order
        seen, vv = set(), []
        for x in v:
            if x not in seen: seen.add(x); vv.append(x)
        if vv: out[k] = vv[:cap]
    if "name" not in out and e.get("caption"): out["name"] = [e["caption"]]
    return out


def extract(src, wd):
    sel = json.load(open(os.path.join(wd, "selected.json")))
    by_line = {s["line"]: s for s in sel}
    n = 0
    with gzip.open(src, "rt", encoding="utf-8") as f, \
         open(os.path.join(wd, "sample_records.jsonl"), "w", encoding="utf-8") as o:
        for i, line in enumerate(f):
            s = by_line.get(i)
            if s is None: continue
            d = json.loads(line)
            assert d["left"]["id"] == s["left_id"] and d["right"]["id"] == s["right_id"]
            a, b = trim(d["left"]), trim(d["right"])
            if s["swap"]: a, b = b, a
            rec = dict(s); rec["pair_id"] = f'{s["left_id"]}__{s["right_id"]}'
            rec["A"], rec["B"] = a, b
            o.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    print("extracted", n, "of", len(sel))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "scan": scan(sys.argv[2], sys.argv[3])
    elif step == "select": select(sys.argv[2])
    elif step == "extract": extract(sys.argv[2], sys.argv[3])
