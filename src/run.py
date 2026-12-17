"""Experiment orchestrator: build memories, answer QAs, judge, save raw results."""
import argparse, asyncio, json, os, pickle, sys, time
from data import load_convs, build_split, CAT_NAMES, gold_answer
from methods import METHODS
import methods as methods_mod
from judge import judge_one, f1_score
from llm import chat, stats
import llm

ROOT = os.path.join(os.path.dirname(__file__), "..")
MEM_DIR = os.path.join(ROOT, "results", "memory")
RAW_DIR = os.path.join(ROOT, "results", "raw")

SYS = ("You are a long-term memory assistant for the conversation between {a} and {b}. "
       "Answer the question using ONLY the provided memory context. Be concise: a short phrase "
       "or one sentence. If the context does not contain the information needed to answer, "
       "reply exactly: 'Not mentioned in the conversation.' Do not guess or use outside knowledge "
       "about the speakers.")


async def get_mem(method, conv, rebuild=False):
    mem_name = getattr(method, "mem_alias", None) or method.name
    sub = llm.BACKBONE if llm.BACKBONE != "qwen" else ""
    d = os.path.join(MEM_DIR, sub, mem_name) if sub else os.path.join(MEM_DIR, mem_name)
    os.makedirs(d, exist_ok=True)
    cf = os.path.join(d, conv.sample_id + ".pkl")
    if not hasattr(method, "_cached_build_tokens"):
        method._cached_build_tokens = 0
    if os.path.exists(cf) and not rebuild:
        with open(cf, "rb") as f:
            saved = pickle.load(f)
        method._cached_build_tokens += saved.get("conv_build_tokens", saved["build_tokens"])
        method.build_sec = saved.get("build_sec", 0.0)
        return saved["mem"]
    t0 = time.time()
    mem = await method.build(conv)
    method.build_sec = time.time() - t0
    with open(cf, "wb") as f:
        pickle.dump({"mem": mem, "build_tokens": method.build_tokens, "build_sec": method.build_sec}, f)
    print(f"  built {mem_name}/{conv.sample_id} in {method.build_sec:.1f}s "
          f"(cum={method.build_tokens} tokens)", flush=True)
    return mem


async def run_method(mname, split_items, convs, tag, rebuild=False, judge_fn=None, sys_prompt=None):
    method = METHODS[mname]()
    out_path = os.path.join(RAW_DIR, tag, mname + ".json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ckpt_path = out_path + ".ckpt"
    records = []
    if os.path.exists(ckpt_path):
        records = json.load(open(ckpt_path))
    done = {(r["conv_id"], r["question"], r["gold"]) for r in records}
    by_conv = {}
    for it in split_items:
        by_conv.setdefault(it["conv_id"], []).append(it["qa"])
    conv_sem = asyncio.Semaphore(3)
    build_secs = {}

    async def do_conv(cid, qas):
        async with conv_sem:
            conv = convs[cid]
            mem = await get_mem(method, conv, rebuild)
            build_secs[cid] = getattr(method, "build_sec", 0.0)
            async def one(qa):
                tq0 = time.time()
                ctx = await method.context(conv, qa["question"], mem=mem)
                ctx_ms = (time.time() - tq0) * 1000.0
                qdate = getattr(conv, "query_date", None) or conv.last_date
                qdate_str = qdate.strftime('%d %B %Y') if qdate else ""
                user = (f"Memory context:\n{ctx}\n\nCurrent date: "
                        f"{qdate_str}\nQuestion: {qa['question']}\nAnswer:")
                msgs = [{"role": "system", "content": (sys_prompt or SYS).format(a=conv.speaker_a, b=conv.speaker_b)},
                        {"role": "user", "content": user}]
                ta0 = time.time()
                out = await chat(msgs, who=llm.BACKBONE,
                                 max_tokens=256 + (2048 if llm.BACKBONE == "deepseek" else 0),
                                 thinking=False if llm.BACKBONE == "deepseek" else None)
                ans_ms = (time.time() - ta0) * 1000.0
                pred = out["content"].strip()
                ok = await (judge_fn or judge_one)(qa, pred)
                return {"conv_id": cid, "question": qa["question"], "category": qa["category"],
                        "gold": gold_answer(qa), "prediction": pred, "judge": ok,
                        "f1": f1_score(pred, gold_answer(qa)) if qa["category"] != 5 else None,
                        "ctx_words": len(ctx.split()),
                        "ctx_ms": round(ctx_ms, 1), "ans_ms": round(ans_ms, 1),
                        "answer_prompt_tokens": out["usage"].get("prompt_tokens", 0),
                        "evidence": qa.get("evidence", []),
                        "lme_type": qa.get("lme_type")}
            todo = [q for q in qas if (cid, q["question"], gold_answer(q)) not in done]
            t0 = time.time()
            recs = await asyncio.gather(*[one(q) for q in todo])
            records.extend(recs)
            with open(ckpt_path, "w") as f:
                json.dump(records, f, ensure_ascii=False)
            if recs:
                acc = sum(r["judge"] for r in recs) / len(recs)
                print(f"  {mname}/{cid}: n={len(recs)} acc={acc:.3f} ({time.time()-t0:.1f}s)", flush=True)

    await asyncio.gather(*[do_conv(cid, qas) for cid, qas in by_conv.items()])
    total_build_tok = method.build_tokens + getattr(method, "_cached_build_tokens", 0)
    result = {"method": mname, "tag": tag, "retriever": methods_mod.RETRIEVER,
              "build_tokens": total_build_tok, "build_sec": round(sum(build_secs.values()), 2),
              "query_llm_tokens": method.query_tokens, "records": records}
    with open(out_path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    n = len(records)
    print(f"[{mname}] overall judge acc = {sum(r['judge'] for r in records)/n:.4f} (n={n})", flush=True)
    return result


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--methods", default="full,rag,memorybank,memgpt,mem0,amem,teamem")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0, help="max QA per conv (pilot)")
    ap.add_argument("--convs", default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--all-qa", action="store_true", help="use ALL QAs of each conv (no sampling)")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--sens", default=None, help="e.g. cap=1500,k=10,turns=3")
    args = ap.parse_args()
    llm.set_roles(args.backbone, args.judge)
    methods_mod.RETRIEVER = args.retriever
    if args.sens:
        for kv in args.sens.split(","):
            k, v = kv.split("=")
            methods_mod.SENS[k.strip()] = int(v)
    tag = args.tag or args.split
    convs = load_convs()
    split = build_split()[args.split]
    if args.all_qa:
        ids = sorted({x["conv_id"] for x in split})
        split = [{"conv_id": cid, "qa": q} for cid in ids for q in convs[cid].qa_all]
    if args.convs:
        ids = set(args.convs.split(","))
        split = [x for x in split if x["conv_id"] in ids]
    if args.limit:
        cnt = {}
        kept = []
        for x in split:
            c = cnt.get(x["conv_id"], 0)
            if c < args.limit:
                kept.append(x); cnt[x["conv_id"]] = c + 1
        split = kept
    print(f"split={args.split} tag={tag} items={len(split)} methods={args.methods}", flush=True)
    for m in args.methods.split(","):
        await run_method(m.strip(), split, convs, tag, args.rebuild)
    print("LLM stats:", stats(), flush=True)


if __name__ == "__main__":
    asyncio.run(main())