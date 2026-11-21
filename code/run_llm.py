"""resumable openrouter runner with a hard cost guard.

usage: python run_llm.py --model qwen/qwen3.5-9b --prompt P1 --split pilot [--limit N] [--secs 160]
appends one json line per pair to runs/<model>__<prompt>.jsonl; pairs already present are skipped.
the api key is read from ../.env and never printed or logged."""
import argparse, json, os, re, sys, time, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import messages, SCHEMA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
LEDGER = os.path.join(RUNS, "ledger.json")
HARD_CAP, ABORT_AT = 50.0, 45.0
URL = "https://openrouter.ai/api/v1/chat/completions"

# per-model request settings (reasoning off / minimal)
SETTINGS = {
    "qwen/qwen3.5-9b": {"reasoning": {"enabled": False}},
    "deepseek/deepseek-v3.2": {"reasoning": {"enabled": False}},
    "anthropic/claude-opus-5.5": {"reasoning": {"effort": "minimal"}},  # reasoning cannot be disabled on this endpoint; default truncated 9% of pilot outputs at 60 tokens
    "anthropic/claude-opus-5.5:batch": {"reasoning": {"effort": "minimal"}},
    "openai/gpt-5.6-sol": {"reasoning": {"effort": "none"}},
    "openai/gpt-5.6-sol:batch": {"reasoning": {"effort": "none"}},
    "google/gemini-3.1-pro-preview": {"reasoning": {"effort": "low"}},
}


def api_key():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            if v: return v
    raise SystemExit("no key found in .env")


lock = threading.Lock()


def load_ledger():
    if os.path.exists(LEDGER): return json.load(open(LEDGER))
    return {"spent": 0.0, "by_run": {}}


def save_ledger(L):
    tmp = LEDGER + ".tmp"
    json.dump(L, open(tmp, "w"), indent=1); os.replace(tmp, LEDGER)


def parse(text):
    if not text: return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    match = str(d.get("match", "")).strip().lower()
    try:
        p = int(round(float(d.get("p_same"))))
    except Exception:
        p = None
    if match not in ("yes", "no") or p is None or not 0 <= p <= 100: return None
    return {"match": match, "p_same": p}


def call(key, body, extra_args):
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=extra_args.timeout) as r:
        return json.loads(r.read().decode())


def one(rec, args, key):
    body = {"model": args.model, "messages": messages(args.prompt, rec["A"], rec["B"]),
            "temperature": 0, "max_tokens": args.max_tokens, "usage": {"include": True}}
    if not args.no_schema: body["response_format"] = SCHEMA
    body.update(SETTINGS.get(args.model, {}))
    if args.provider:
        body["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    out = {"pair_id": rec["pair_id"], "model": args.model, "prompt": args.prompt,
           "split": rec["split"], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    cost, attempts, err = 0.0, 0, None
    for attempts in range(1, 4):
        try:
            resp = call(key, body, args)
            u = resp.get("usage", {}) or {}
            cost += float(u.get("cost", 0) or 0)
            ch = (resp.get("choices") or [{}])[0]
            text = (ch.get("message") or {}).get("content")
            dec = parse(text)
            out.update({"provider": resp.get("provider"), "model_returned": resp.get("model"),
                        "finish": ch.get("finish_reason"), "usage": u, "raw": (text or "")[:300]})
            if dec:
                out.update(dec); err = None; break
            err = "unparseable"
        except urllib.error.HTTPError as e:
            err = f"http {e.code}: {e.read().decode(errors='replace')[:200]}"
            if e.code in (400, 401, 402, 403): break
            time.sleep(2 * attempts)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"; time.sleep(2 * attempts)
    out.update({"cost": cost, "attempts": attempts, "error": err, "valid": err is None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--prompt", default="P1")
    ap.add_argument("--split", required=True, help="pilot|main|script|main+script")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--secs", type=int, default=160)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--max_tokens", type=int, default=800)
    ap.add_argument("--timeout", type=int, default=60); ap.add_argument("--provider", default="")
    ap.add_argument("--no_schema", action="store_true"); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(RUNS, exist_ok=True)
    splits = set(args.split.split("+"))
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "sample", "sample_records.jsonl"), encoding="utf-8")]
    recs = [r for r in recs if r["split"] in splits]
    if args.limit: recs = recs[:args.limit]
    run_id = f'{args.model.replace("/", "_").replace(":", "-")}__{args.prompt}{args.tag}'
    path = os.path.join(RUNS, run_id + ".jsonl")
    # a pair is done if it has a valid row, or failed for a model-side reason (unparseable after retries).
    # transport/account errors (http 4xx/5xx, timeouts) are retried on the next run; analysis keeps the
    # last valid row per pair.
    done = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try: x = json.loads(l)
            except Exception: continue
            if x.get("valid") or x.get("error") == "unparseable": done.add(x["pair_id"])
    todo = [r for r in recs if r["pair_id"] not in done]
    L = load_ledger()
    R = L["by_run"].setdefault(run_id, {"spent": 0.0, "calls": 0})
    if R["calls"] and L["spent"] + R["spent"] / R["calls"] * len(todo) > ABORT_AT:
        print(f"ABORT before start: projected {L['spent'] + R['spent']/R['calls']*len(todo):.2f} > {ABORT_AT}"); return
    key = api_key()
    n_new, stopped = 0, ""
    with ThreadPoolExecutor(args.workers) as ex, open(path, "a", encoding="utf-8") as fo:
        futs, it = set(), iter(todo)
        def submit():
            r = next(it, None)
            if r is not None: futs.add(ex.submit(one, r, args, key))
        for _ in range(args.workers): submit()
        while futs:
            f = next(as_completed(futs)); futs.discard(f)
            res = f.result()
            with lock:
                fo.write(json.dumps(res, ensure_ascii=False) + "\n"); fo.flush()
                L["spent"] += res["cost"]; R["spent"] += res["cost"]; R["calls"] += 1; n_new += 1
                if n_new % 25 == 0: save_ledger(L)
                remaining = len(todo) - n_new
                proj = L["spent"] + R["spent"] / R["calls"] * remaining
            if (res.get("error") or "").startswith(("http 402", "http 403")):
                stopped = "account/key limit: " + res["error"][:80]
            elif L["spent"] > ABORT_AT or proj > ABORT_AT:
                stopped = f"cost guard (spent {L['spent']:.2f}, projected {proj:.2f})"
            elif time.time() - t0 > args.secs:
                stopped = "time slice"
            if not stopped: submit()
    save_ledger(L)
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [x for x in rows if x["split"] in splits]
    print(json.dumps({"run": run_id, "new": n_new, "have": len(rows), "target": len(recs),
                      "invalid": sum(not x["valid"] for x in rows), "run_spent": round(R["spent"], 4),
                      "total_spent": round(L["spent"], 4), "stopped": stopped or "complete"}))


if __name__ == "__main__":
    main()
