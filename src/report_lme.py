"""LongMemEval-S tables + McNemar from raw records."""
import json, os, sys
from collections import defaultdict
from significance import main as sig_main
from report import DISPLAY

ROOT = os.path.join(os.path.dirname(__file__), "..")
TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update"]
SHORT = {"single-session-user": "SS-user", "single-session-assistant": "SS-asst",
         "single-session-preference": "SS-pref", "multi-session": "Multi-sess",
         "temporal-reasoning": "Temporal", "knowledge-update": "Know-update"}
ORDER = ["full", "rag", "sessionrag", "teamem", "teamem_v4_q_norelpack", "teamem_v4_q"]


def load(tag="lme"):
    d = os.path.join(ROOT, "results", "raw", tag)
    ids_path = os.path.join(ROOT, "data", "lme_subset_ids.json")
    ids = set(json.load(open(ids_path))) if os.path.exists(ids_path) else None
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            j = json.load(open(os.path.join(d, f)))
            recs = j["records"]
            if ids:
                recs = [r for r in recs if r["conv_id"] in ids]
            out[j["method"]] = recs
    return out


def main(tag="lme"):
    data = load(tag)
    lines = ["| Method | " + " | ".join(SHORT[t] for t in TYPES) + " | Overall |",
             "|---|" + "---|" * (len(TYPES) + 1)]
    summary = {}
    for m in ORDER:
        if m not in data:
            continue
        rs = data[m]
        acc = {}
        for t in TYPES:
            sub = [r for r in rs if r.get("lme_type") == t]
            acc[t] = sum(r["judge"] for r in sub) / len(sub) if sub else float("nan")
        ov = sum(r["judge"] for r in rs) / len(rs)
        summary[m] = {"bytype": acc, "overall": ov, "n": len(rs)}
        row = [DISPLAY[m]] + [f"{acc[t]*100:.1f}" for t in TYPES]
        ovs = f"{ov*100:.1f}"
        if m in ("teamem_v4_q", "teamem"):
            ovs = f"**{ovs}**"
        row += [ovs]
        lines.append("| " + " | ".join(row) + " |")
    md = "\n".join(lines)
    with open(os.path.join(ROOT, "results", f"table_{tag}.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(ROOT, "results", f"summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(md)
    # McNemar on all questions
    import math
    ref = "teamem_v4_q" if "teamem_v4_q" in data else "teamem"
    if ref in data:
        a = {(r["conv_id"], r["question"]): r["judge"] for r in data[ref]}
        for m in ORDER:
            if m == ref or m not in data:
                continue
            b = {(r["conv_id"], r["question"]): r["judge"] for r in data[m]}
            keys = sorted(set(a) & set(b))
            bb = sum(1 for k in keys if a[k] and not b[k])
            cc = sum(1 for k in keys if b[k] and not a[k])
            n = bb + cc
            p = min(1.0, sum(math.comb(n, i) for i in range(min(bb, cc) + 1)) / 2**n * 2) if n else 1.0
            print(f"{ref} vs {m:20s} n={len(keys)} b={bb} c={cc} p={p:.4f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lme")