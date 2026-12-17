"""Deterministic Evidence Recall@Context evaluation across methods (0 LLM calls).

Measures for every answerable question with gold evidence turn IDs:
  - turn_recall: fraction of gold evidence turns whose text appears in constructed context
  - all_ev_hit:  fraction of questions where ALL gold evidence turns appear in context
  - any_ev_hit:  fraction of questions where >=1 gold evidence turn appears in context
Also computes citation_recall (whether TEA-Mem's extracted fact index cites the evidence).
"""
import asyncio, json, os, pickle, sys
from collections import defaultdict
from data import load_convs, build_split, CAT_NAMES
from methods import METHODS
import methods as methods_mod

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _norm(s):
    return " ".join(str(s).lower().split())


def turn_in_ctx(turn_text, ctx_norm):
    t = _norm(turn_text)
    if not t:
        return False
    # Check first 48 chars (handles partial word truncation cleanly) or exact substring
    probe = t[:48] if len(t) > 48 else t
    return probe in ctx_norm


async def eval_tag(tag="testfull", methods_list=None, retriever="bm25"):
    methods_mod.RETRIEVER = retriever
    convs = load_convs()
    d = os.path.join(ROOT, "results", "raw", tag)
    if methods_list is None:
        methods_list = [f[:-5] for f in sorted(os.listdir(d)) if f.endswith(".json")]
    out = {}
    for mname in methods_list:
        raw_path = os.path.join(d, f"{mname}.json")
        if not os.path.exists(raw_path) or mname not in METHODS:
            continue
        recs = json.load(open(raw_path))["records"]
        method = METHODS[mname]()
        mem_name = getattr(method, "mem_alias", None) or method.name
        mems = {}
        for r in recs:
            cid = r["conv_id"]
            if cid not in mems:
                mp = os.path.join(ROOT, "results", "memory", mem_name, f"{cid}.pkl")
                if os.path.exists(mp):
                    mems[cid] = pickle.load(open(mp, "rb"))["mem"]
                else:
                    mems[cid] = await method.build(convs[cid])
        bycat = defaultdict(lambda: {"n": 0, "all": 0, "any": 0, "t_sum": 0.0, "cite_all": 0})
        for r in recs:
            if r["category"] == 5:
                continue
            ev_ids = [e for e in r.get("evidence", []) if e in convs[r["conv_id"]].turn_by_id]
            if not ev_ids:
                continue
            cid = r["conv_id"]
            conv = convs[cid]
            mem = mems[cid]
            ctx = await method.context(conv, r["question"], mem=mem)
            ctx_norm = _norm(ctx)
            hits = [turn_in_ctx(conv.turn_by_id[e]["text"], ctx_norm) for e in ev_ids]
            c = CAT_NAMES[r["category"]]
            for bucket in (c, "overall_1_4"):
                b = bycat[bucket]
                b["n"] += 1
                b["all"] += int(all(hits))
                b["any"] += int(any(hits))
                b["t_sum"] += sum(hits) / len(hits)
                if "facts" in mem:
                    cited = [any(e in f.get("src", []) for f in mem["facts"]) for e in ev_ids]
                    b["cite_all"] += int(all(cited))
        summary = {}
        for k, v in bycat.items():
            n = max(1, v["n"])
            summary[k] = {
                "n": v["n"],
                "all_ev_hit": round(v["all"] / n * 100, 1),
                "any_ev_hit": round(v["any"] / n * 100, 1),
                "turn_recall": round(v["t_sum"] / n * 100, 1),
                "cite_all": round(v["cite_all"] / n * 100, 1) if v["cite_all"] else None,
            }
        out[mname] = summary
        ov = summary.get("overall_1_4", {})
        mh = summary.get("multi-hop", {})
        sh = summary.get("single-hop", {})
        print(f"{mname:22s} | ov: all={ov.get('all_ev_hit')}% any={ov.get('any_ev_hit')}% rec={ov.get('turn_recall')}% | "
              f"single: all={sh.get('all_ev_hit')}% | multi: all={mh.get('all_ev_hit')}% rec={mh.get('turn_recall')}%")
    out_path = os.path.join(ROOT, "results", f"recall_{tag}_{retriever}.json")
    if os.path.exists(out_path):
        try:
            prev = json.load(open(out_path))
            prev.update(out)
            out = prev
        except Exception:
            pass
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved:", out_path)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "testfull"
    ret = sys.argv[2] if len(sys.argv) > 2 else "bm25"
    ms = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    asyncio.run(eval_tag(tag, ms, ret))
