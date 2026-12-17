"""Deep stratified evaluation: hop count, session span, latency, and per-category CIs."""
import json, os, random, sys
from collections import defaultdict
from data import load_convs, CAT_NAMES

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _boot_ci(vals, rng, B=1000):
    if not vals:
        return [0.0, 0.0]
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(means[int(0.025 * B)] * 100, 1), round(means[int(0.975 * B)] * 100, 1)]


def analyze(tag="testfull", methods_list=None):
    convs = load_convs()
    d = os.path.join(ROOT, "results", "raw", tag)
    if methods_list is None:
        methods_list = [f[:-5] for f in sorted(os.listdir(d)) if f.endswith(".json")]
    rng = random.Random(42)
    out = {}
    for m in methods_list:
        p = os.path.join(d, f"{m}.json")
        if not os.path.exists(p):
            continue
        data = json.load(open(p))
        recs = data["records"]
        by_hops = defaultdict(list)
        by_span = defaultdict(list)
        by_cat = defaultdict(list)
        ctx_ms, ans_ms = [], []
        for r in recs:
            by_cat[r["category"]].append(r["judge"])
            if "ctx_ms" in r:
                ctx_ms.append(r["ctx_ms"])
            if "ans_ms" in r:
                ans_ms.append(r["ans_ms"])
            if r["category"] == 5:
                continue
            conv = convs[r["conv_id"]]
            evs = [e for e in r.get("evidence", []) if e in conv.turn_by_id]
            nh = len(evs)
            hb = "1" if nh == 1 else ("2" if nh == 2 else ("3+" if nh >= 3 else "0"))
            by_hops[hb].append(r["judge"])
            if nh >= 1:
                sessions = [conv.turn_by_id[e]["chrono_session"] for e in evs]
                span = max(sessions) - min(sessions)
                sb = "0 (same)" if span == 0 else ("1-5" if span <= 5 else "6+")
                by_span[sb].append(r["judge"])
                # Also distance from end of conversation
                dist = len(conv.sessions) - min(sessions)
                db = "recent (<=5)" if dist <= 5 else ("mid (6-15)" if dist <= 15 else "early (>15)")
                by_span["dist_" + db].append(r["judge"])
        cat_ci = {CAT_NAMES[c]: {"acc": round(sum(v)/len(v)*100, 1), "ci95": _boot_ci(v, rng), "n": len(v)}
                  for c, v in sorted(by_cat.items())}
        hop_acc = {k: {"acc": round(sum(v)/len(v)*100, 1), "n": len(v)} for k, v in sorted(by_hops.items())}
        span_acc = {k: {"acc": round(sum(v)/len(v)*100, 1), "n": len(v)} for k, v in sorted(by_span.items())}
        out[m] = {
            "cat_ci": cat_ci,
            "by_hops": hop_acc,
            "by_span": span_acc,
            "avg_ctx_ms": round(sum(ctx_ms)/len(ctx_ms), 1) if ctx_ms else None,
            "avg_ans_ms": round(sum(ans_ms)/len(ans_ms), 1) if ans_ms else None,
            "build_sec": data.get("build_sec"),
        }
        print(f"{m:20s} | hops: 1={hop_acc.get('1',{}).get('acc')} 2={hop_acc.get('2',{}).get('acc')} 3+={hop_acc.get('3+',{}).get('acc')} | "
              f"dist: recent={span_acc.get('dist_recent (<=5)',{}).get('acc')} mid={span_acc.get('dist_mid (6-15)',{}).get('acc')} early={span_acc.get('dist_early (>15)',{}).get('acc')}")
    out_path = os.path.join(ROOT, "results", f"deep_eval_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved:", out_path)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "testfull"
    ms = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    analyze(tag, ms)
