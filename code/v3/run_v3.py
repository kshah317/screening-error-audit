"""v3 post-hoc runs (labelled post-hoc in the paper), resumable in time slices.

usage: python run_v3.py <set> <model> [secs]
sets:  abl     main-sample negatives of SSA, S/SE Asia and W.Eur, with position, idNumber and
               passportNumber shown in addition to the frozen field list (prompt P1 unchanged)
       retest  200 main-sample pairs (seeded draw), identical P1 input, run a second time
       ssa     sub-saharan person-person negatives not in the original sample (not person-disjoint)
reuses run_llm.one (same settings, temperature 0, json schema, cost ledger)."""
import json, os, sys, random, time, types, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import run_llm, prompts
from sample_pairs import trim
ROOT = run_llm.ROOT; W = os.path.join(ROOT, "work", "v3")
PROVIDER = {"qwen/qwen3.5-9b": "Parasail", "deepseek/deepseek-v3.2": "DeepInfra"}
EXTRA = [("position", 3), ("idNumber", 3), ("passportNumber", 3)]
ORDER = ["name", "alias", "birthDate", "nationality", "country", "birthPlace", "gender"] + [k for k, _ in EXTRA]

def render(rec): return "\n".join(f"{k}: {' | '.join(rec[k])}" for k in ORDER if k in rec)
def messages_abl(pid, a, b):
    assert pid == "P1"
    return [{"role": "system", "content": prompts.P1_SYSTEM},
            {"role": "user", "content": f"Record A\n{render(a)}\n\nRecord B\n{render(b)}"}]

def trim_plus(e):
    out = trim(e); p = e.get("properties", {})
    for k, cap in EXTRA:
        v = []
        for x in p.get(k, []):
            if isinstance(x, str) and x.strip() and x not in v: v.append(x)
        if v: out[k] = v[:cap]
    return out

def build(setname):
    S = [json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")]
    if setname == "retest":
        main = sorted([r for r in S if r["split"] == "main"], key=lambda r: r["pair_id"])
        return random.Random(20261122).sample(main, 200)
    raw = {}
    src = "raw_sample.jsonl" if setname == "abl" else "raw_ssa_neg.jsonl"
    for l in open(os.path.join(W, src), encoding="utf-8"):
        d = json.loads(l); raw[d["line"]] = d
    if setname == "abl":
        out = []
        for r in S:
            if r["split"] == "main" and r["label"] == "negative" and r["group"] in ("SUB_SAHARAN_AFRICA", "SOUTH_SE_ASIA", "W_EUROPE_NA_OCEANIA"):
                d = raw[r["line"]]; a, b = trim_plus(d["left"]), trim_plus(d["right"])
                if r["swap"]: a, b = b, a
                out.append({**{k: v for k, v in r.items() if k not in ("A", "B")}, "A": a, "B": b})
        return out
    if setname == "ssa":
        used = {r["line"] for r in S}; rng = random.Random(20261123); out = []
        for line in sorted(raw):
            if line in used: continue
            d = raw[line]; a, b = trim(d["left"]), trim(d["right"])
            if rng.random() < 0.5: a, b = b, a
            out.append({"line": line, "pair_id": f'{d["left"]["id"]}__{d["right"]["id"]}', "label": "negative",
                        "group": "SUB_SAHARAN_AFRICA", "split": "ssa_extra", "left_id": d["left"]["id"], "right_id": d["right"]["id"],
                        "A": a, "B": b})
        return out

def main():
    run_llm.save_ledger = lambda L: None  # ledger rebuilt from run files afterwards (parallel slices)
    setname, model = sys.argv[1], sys.argv[2]; secs = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    recs = build(setname)
    if setname == "abl": run_llm.messages = messages_abl
    args = types.SimpleNamespace(model=model, prompt="P1", max_tokens=800, timeout=60, no_schema=False,
                                 provider=PROVIDER.get(model, ""))
    run_id = f'{model.replace("/", "_")}__P1_v3{setname}'
    path = os.path.join(ROOT, "runs", run_id + ".jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            x = json.loads(l)
            if x.get("valid") or x.get("error") == "unparseable": done.add(x["pair_id"])
    todo = [r for r in recs if r["pair_id"] not in done]
    L = run_llm.load_ledger(); R = L["by_run"].setdefault(run_id, {"spent": 0.0, "calls": 0})
    if L["spent"] > run_llm.ABORT_AT: print("cost guard"); return
    key = run_llm.api_key(); t0 = time.time(); n = 0; lock = threading.Lock()
    with ThreadPoolExecutor(16) as ex, open(path, "a", encoding="utf-8") as fo:
        futs, it = set(), iter(todo)
        def submit():
            r = next(it, None)
            if r is not None: futs.add(ex.submit(run_llm.one, r, args, key))
        for _ in range(16): submit()
        while futs:
            f = next(as_completed(futs)); futs.discard(f); res = f.result()
            with lock:
                fo.write(json.dumps(res, ensure_ascii=False) + "\n"); fo.flush()
                L["spent"] += res["cost"]; R["spent"] += res["cost"]; R["calls"] += 1; n += 1
                if n % 25 == 0: run_llm.save_ledger(L)
            if time.time() - t0 < secs and L["spent"] < run_llm.ABORT_AT: submit()
    run_llm.save_ledger(L)
    have = sum(1 for l in open(path, encoding="utf-8") if json.loads(l).get("valid"))
    print(json.dumps({"run": run_id, "new": n, "valid_rows": have, "target": len(recs), "run_spent": round(R["spent"], 3), "total": round(L["spent"], 3)}))

if __name__ == "__main__": main()
