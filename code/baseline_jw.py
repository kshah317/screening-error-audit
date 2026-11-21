"""jaro-winkler baseline: max similarity over all name/alias combinations on normalised strings.
no transliteration (mirrors a plain fuzzy screener). writes runs/baseline_jw.jsonl."""
import json, os, re, unicodedata
from rapidfuzz.distance import JaroWinkler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLDS = (0.85, 0.90, 0.95)


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", s).strip()


def names(rec):
    out = {norm(x) for k in ("name", "alias") for x in rec.get(k, [])}
    return {x for x in out if x}


def main():
    n = 0
    with open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8") as f, \
         open(os.path.join(ROOT, "runs", "baseline_jw.jsonl"), "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            a, b = names(r["A"]), names(r["B"])
            s = max((JaroWinkler.similarity(x, y) for x in a for y in b), default=0.0)
            row = {"pair_id": r["pair_id"], "split": r["split"], "score": round(s, 6), "valid": True}
            for t in THRESHOLDS:
                row[f"match_{t:.2f}"] = "yes" if s >= t else "no"
            row["match"] = row["match_0.90"]   # primary threshold
            row["p_same"] = round(100 * s)     # not a probability; used only for descriptive plots
            o.write(json.dumps(row) + "\n"); n += 1
    print("baseline rows", n)


if __name__ == "__main__":
    main()
