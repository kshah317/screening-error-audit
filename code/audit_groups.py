"""Group-size audit for OpenSanctions Pairs (snapshot 2025-12-09).
Streams the gz file once and writes summary tables. Prints only aggregate counts,
no names or personal details."""
import gzip, json, sys, unicodedata, re, collections, os

SRC = sys.argv[1]
OUT = sys.argv[2]

# country groupings, defined from recorded ISO-2 codes only (never from names)
GROUPS = {
    "IR_AF_PK": "ir af pk",
    "ARAB_STATES": "dz bh km dj eg iq jo kw lb ly mr ma om ps qa sa so sd sy tn ae ye",
    "POST_SOVIET": "ru by ua kz kg tj tm uz az am ge md",
    "EAST_ASIA": "cn kp kr jp tw hk mo mn",
    "SOUTH_SE_ASIA": "in bd lk np bt mv mm th vn id my ph kh la sg tl bn",
    "SUB_SAHARAN_AFRICA": "ao bj bw bf bi cm cv cf td cg cd ci gq er sz et ga gm gh gn gw ke ls lr mg mw ml mu mz na ne ng rw st sn sc sl ss tz tg ug zm zw za",
    "LATIN_AMERICA": "ar bo br cl co cr cu do ec sv gt ht hn mx ni pa py pe uy ve bz gy sr jm tt bs bb",
    "W_EUROPE_NA_OCEANIA": "us ca gb ie fr de it es pt nl be lu at ch li dk se no fi is au nz mt mc sm ad",
    "C_E_EUROPE_BALKANS": "pl cz sk hu ro bg rs hr si ba me mk al xk ee lv lt gr cy",
    "TURKEY_ISRAEL": "tr il",
}
CODE2G = {c: g for g, cs in GROUPS.items() for c in cs.split()}

def script_of(s):
    counts = collections.Counter()
    for ch in s:
        if not ch.isalpha():
            continue
        try:
            n = unicodedata.name(ch)
        except ValueError:
            continue
        if n.startswith("LATIN"): counts["Latin"] += 1
        elif n.startswith("CYRILLIC"): counts["Cyrillic"] += 1
        elif n.startswith("ARABIC"): counts["Arabic"] += 1
        elif n.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")): counts["CJK"] += 1
        else: counts["Other"] += 1
    return counts.most_common(1)[0][0] if counts else "None"

def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", s).strip()

def codes(e):
    p = e.get("properties", {})
    return {c.lower() for k in ("nationality", "country", "citizenship") for c in p.get(k, []) if isinstance(c, str)}

def pair_group(l, r):
    cs = codes(l) | codes(r)
    if not cs: return "UNKNOWN"
    gs = {CODE2G.get(c, "OTHER") for c in cs}
    return gs.pop() if len(gs) == 1 else "MIXED"

def pair_script(l, r):
    a, b = sorted([script_of(l.get("caption", "")), script_of(r.get("caption", ""))])
    return f"{a}-{b}"

T = collections.Counter()
by = collections.defaultdict(collections.Counter)
n = 0
with gzip.open(SRC, "rt", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        d = json.loads(line); n += 1
        l, r, j = d["left"], d["right"], d.get("judgement")
        T[("schema", f'{l.get("schema")}|{r.get("schema")}')] += 1
        T[("judgement", j)] += 1
        if not (l.get("schema") == "Person" and r.get("schema") == "Person"): continue
        if j not in ("positive", "negative"): continue
        g, s = pair_group(l, r), pair_script(l, r)
        same_caption = norm(l.get("caption", "")) == norm(r.get("caption", "")) and norm(l.get("caption", "")) != ""
        lp, rp = l.get("properties", {}), r.get("properties", {})
        shared_id = bool(set(lp.get("idNumber", [])) & set(rp.get("idNumber", [])) or set(lp.get("passportNumber", [])) & set(rp.get("passportNumber", [])))
        both_dob = bool(lp.get("birthDate")) and bool(rp.get("birthDate"))
        name_inf = (not same_caption) and (not shared_id)
        for key in (("group", g), ("script", s), ("group_x_script", f"{g}|{s}")):
            by[key][j] += 1
            if name_inf: by[key][j + "_nameinf"] += 1
            if same_caption: by[key][j + "_samecap"] += 1
            if both_dob: by[key][j + "_bothdob"] += 1
        T[("person_total", j)] += 1
        if name_inf: T[("person_nameinf", j)] += 1
        if same_caption: T[("person_samecap", j)] += 1
        if shared_id: T[("person_sharedid", j)] += 1

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "totals.tsv"), "w") as o:
    o.write(f"rows\t{n}\n")
    for (a, b), v in sorted(T.items(), key=lambda x: (x[0][0], -x[1])):
        o.write(f"{a}\t{b}\t{v}\n")
cols = ["positive", "negative", "positive_nameinf", "negative_nameinf", "positive_samecap", "negative_samecap", "positive_bothdob", "negative_bothdob"]
for kind in ("group", "script", "group_x_script"):
    rows = [(k[1], c) for k, c in by.items() if k[0] == kind]
    rows.sort(key=lambda x: -(x[1]["positive"] + x[1]["negative"]))
    with open(os.path.join(OUT, f"by_{kind}.tsv"), "w") as o:
        o.write("level\t" + "\t".join(cols) + "\n")
        for lvl, c in rows:
            o.write(lvl + "\t" + "\t".join(str(c[x]) for x in cols) + "\n")
print("done", n)
