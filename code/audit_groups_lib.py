"""Group-size audit for OpenSanctions Pairs (snapshot 2025-12-09).
Streams the gz file once and writes summary tables. Prints only aggregate counts,
no names or personal details."""
import gzip, json, sys, unicodedata, re, collections, os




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

