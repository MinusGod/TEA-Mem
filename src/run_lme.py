"""LongMemEval-S experiment runner (reuses run.run_method)."""
import argparse, asyncio, json, os
import llm
import methods as methods_mod
from lme import load_lme, subset, build_convs, to_split
from run import run_method
from judge import judge_lme

LME_SYS = ("You are a helpful personal assistant with long-term memory of prior conversations "
           "with the user. The memory context below contains what you remember. Respond to the "
           "user's message naturally and helpfully, making use of remembered facts, preferences "
           "and events where relevant. If the memory context lacks information needed to answer "
           "a factual question, say that you do not have that information.")

ROOT = os.path.join(os.path.dirname(__file__), "..")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="full,rag,memorybank,memgpt,mem0,amem,teamem")
    ap.add_argument("--tag", default="lme")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    llm.set_roles(args.backbone, args.judge)
    methods_mod.RETRIEVER = args.retriever
    items = load_lme()
    ids_path = args.ids_file or os.path.join(ROOT, "data", "lme_subset_ids.json")
    if args.ids_file == "none":
        sub = subset(items, args.n)
    elif os.path.exists(ids_path):
        ids = set(json.load(open(ids_path)))
        sub = [q for q in items if q["question_id"] in ids]
    else:
        sub = subset(items, args.n)
    convs, nuniq = build_convs(sub)
    split = to_split(sub)
    print(f"LME subset={len(sub)} unique_sessions={nuniq} methods={args.methods} retriever={args.retriever}", flush=True)
    for m in args.methods.split(","):
        await run_method(m.strip(), split, convs, args.tag, rebuild=args.rebuild,
                         judge_fn=judge_lme, sys_prompt=LME_SYS)
    print("LLM stats:", llm.stats(), flush=True)


if __name__ == "__main__":
    asyncio.run(main())