"""Refined two-stage quantitative error taxonomy for memory-QA failures.

Stage 1 (deterministic): reconstruct the exact retrieved context for each failed QA
and check ALL vs ANY gold evidence turn coverage + fact citation + deterministic
false abstention / category-5 abstention failure:
  - cat == 5 (unanswerable)                             -> abstention_failure
  - 0 gold turns in ctx & 0 cited by facts              -> extraction_miss
  - 0 gold turns in ctx & >=1 cited                     -> total_retrieval_miss
  - >=1 gold turn in ctx, <all gold turns in ctx        -> partial_hop_miss
  - all gold turns in ctx & pred is "Not mentioned..."  -> false_abstention
  - all gold turns in ctx & non-abstention prediction   -> Stage 2 (LLM-assisted)
Stage 2 (LLM-assisted, mutually exclusive):
  - temporal_error, incomplete_aggregation, reasoning_error, judge_strict_or_noise
"""
import asyncio, json, os, pickle, random, re, sys
from collections import Counter
from data import load_convs
from methods import METHODS
import methods as methods_mod
import llm
from llm import chat_text

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _norm(s):
    return " ".join(str(s).lower().split())


def _is_abstain(pred):
    p = str(pred).strip().lower()
    return ("not mentioned" in p) or ("cannot be determined" in p) or ("do not have that information" in p)


async def run_taxonomy(tag="testfull", mname="teamem", retriever="bm25", n=150):
    methods_mod.RETRIEVER = retriever
    convs = load_convs()
    raw_path = os.path.join(ROOT, "results", "raw", tag, f"{mname}.json")
    recs = json.load(open(raw_path))["records"]
    fails = [r for r in recs if not r["judge"]]
    if len(fails) > n:
        rng = random.Random(3)
        bycat = {}
        for r in fails:
            bycat.setdefault(r["category"], []).append(r)
        sample = []
        per = max(1, n // len(bycat))
        for c, pool in sorted(bycat.items()):
            rng.shuffle(pool)
            sample.extend(pool[:per])
    else:
        sample = list(fails)

    method = METHODS[mname]()
    mem_name = getattr(method, "mem_alias", None) or method.name
    mems = {}
    for r in sample:
        cid = r["conv_id"]
        if cid not in mems:
            mp = os.path.join(ROOT, "results", "memory", mem_name, f"{cid}.pkl")
            if os.path.exists(mp):
                mems[cid] = pickle.load(open(mp, "rb"))["mem"]
            else:
                mems[cid] = await method.build(convs[cid])

    async def stage1(r):
        if r["category"] == 5:
            return {**r, "tax": "abstention_failure", "ev_hit": "0/0"}
        cid = r["conv_id"]
        conv = convs[cid]
        mem = mems[cid]
        ctx = await method.context(conv, r["question"], mem=mem)
        ctx_n = _norm(ctx)
        ev_ids = [e for e in r.get("evidence", []) if e in conv.turn_by_id]
        ev_texts = [conv.turn_by_id[e]["text"] for e in ev_ids]
        hits = [(_norm(t)[:48] in ctx_n) for t in ev_texts if t]
        n_hit = sum(hits)
        n_tot = len(hits)
        cited = sum(1 for e in ev_ids if any(e in f.get("src", []) for f in mem.get("facts", [])))
        if n_tot > 0 and n_hit == 0:
            label = "total_retrieval_miss" if cited > 0 else "extraction_miss"
            return {**r, "tax": label, "ev_hit": f"0/{n_tot}"}
        if n_tot > 0 and n_hit < n_tot:
            return {**r, "tax": "partial_hop_miss", "ev_hit": f"{n_hit}/{n_tot}"}
        if _is_abstain(r["prediction"]):
            return {**r, "tax": "false_abstention", "ev_hit": f"{n_hit}/{n_tot}"}
        return {**r, "tax": None, "ev_hit": f"{n_hit}/{n_tot}", "ctx": ctx}

    res = await asyncio.gather(*[stage1(r) for r in sample])

    async def stage2(r):
        p = ("A memory-augmented QA system answered wrongly even though ALL gold evidence turns "
             "reached its context. Classify the failure into EXACTLY ONE category:\n"
             "- temporal_error: wrong/unanchored relative date (e.g., 'Last Friday' instead of calendar date), wrong year/month, or duration miscalculation\n"
             "- incomplete_aggregation: list/count answer misses some items or miscounts across mentions\n"
             "- judge_strict_or_noise: prediction is semantically equivalent or gold label has speaker-swap/annotation ambiguity\n"
             "- reasoning_error: misread evidence, speaker confusion, wrong causal/commonsense inference\n\n"
             f"Category: {r['category']} | Question: {r['question']}\n"
             f"Gold: {r['gold']}\nSystem answer: {r['prediction']}\n"
             f"Context excerpt: {r['ctx'][:1800]}\n"
             "Reply with ONLY the single label name.")
        out = await chat_text([{"role": "user", "content": p}], who=llm.JUDGE, max_tokens=512)
        m = re.search(r"(temporal_error|incomplete_aggregation|judge_strict_or_noise|reasoning_error)", out)
        return m.group(1) if m else "reasoning_error"

    todo = [r for r in res if r["tax"] is None]
    labs = await asyncio.gather(*[stage2(r) for r in todo])
    for r, l in zip(todo, labs):
        r["tax"] = l

    counts = Counter(r["tax"] for r in res)
    total = len(res)
    out = {"tag": tag, "method": mname, "retriever": retriever, "n": total, "total_failures": len(fails),
           "counts": dict(counts),
           "share": {k: round(v / total * 100, 1) for k, v in counts.items()},
           "records": [{k: r[k] for k in ("conv_id", "question", "category", "gold", "prediction", "tax", "ev_hit")}
                       for r in res]}
    out_file = f"taxonomy_{tag}_{mname}_{retriever}.json"
    with open(os.path.join(ROOT, "results", out_file), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[{tag}/{mname}/{retriever}] sampled={total}/{len(fails)}")
    for k, v in counts.most_common():
        print(f"  {k:24s} {v:3d}  {v/total*100:5.1f}%")
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "testfull"
    mname = sys.argv[2] if len(sys.argv) > 2 else "teamem"
    ret = sys.argv[3] if len(sys.argv) > 3 else "bm25"
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 150
    asyncio.run(run_taxonomy(tag, mname, ret, n))
