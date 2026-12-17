"""Extract rich case studies: TEA-Mem beating compression baselines, Session-RAG, and Full-context."""
import json, os, sys
from data import load_convs, CAT_NAMES

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main(tag="testfull"):
    raw = {}
    for m in ["full", "rag", "sessionrag", "memorybank", "memgpt", "mem0", "amem", "teamem_v4"]:
        p = os.path.join(ROOT, "results", "raw", tag, m + ".json")
        if os.path.exists(p):
            raw[m] = {(r["conv_id"], r["question"], r.get("gold", "")): r for r in json.load(open(p))["records"]}
    target = "teamem_v4" if "teamem_v4" in raw else "teamem"
    convs = load_convs()

    def build_entry(key, r):
        cid, q, _ = key
        conv = convs[cid]
        ev_text = []
        for eid in r.get("evidence", []):
            t = conv.turn_by_id.get(eid)
            if t:
                d = t["date"].strftime("%d %B %Y") if t["date"] else ""
                ev_text.append(f"{eid} [{d}] {t['speaker']}: {t['text']}")
        return {
            "conv_id": cid, "category": r["category"], "cat_name": CAT_NAMES[r["category"]],
            "question": q, "gold": r["gold"], "teamem_pred": r["prediction"],
            "preds": {m: raw[m][key]["prediction"] for m in raw if key in raw[m]},
            "judges": {m: raw[m][key]["judge"] for m in raw if key in raw[m]},
            "evidence_turns": ev_text,
        }

    # 1. TEA-Mem beats ALL 4 compression baselines
    comp_wins = []
    # 2. TEA-Mem beats Full-context (temporal/multi-hop showcase)
    teamem_beats_full = []
    # 3. TEA-Mem beats Session-RAG (multi-hop showcase)
    teamem_beats_srag = []

    for key, r in raw[target].items():
        if not r["judge"] or r["category"] == 5:
            continue
        comps = [raw[m].get(key) for m in ["memorybank", "memgpt", "mem0", "amem"] if m in raw]
        if comps and all(o and not o["judge"] for o in comps):
            comp_wins.append(build_entry(key, r))
        if "full" in raw and key in raw["full"] and not raw["full"][key]["judge"]:
            teamem_beats_full.append(build_entry(key, r))
        if "sessionrag" in raw and key in raw["sessionrag"] and not raw["sessionrag"][key]["judge"]:
            if r["category"] == 1:
                teamem_beats_srag.append(build_entry(key, r))

    out = {
        "counts": {
            "teamem_beats_all4_compression": len(comp_wins),
            "teamem_beats_full": len(teamem_beats_full),
            "teamem_beats_sessionrag_multihop": len(teamem_beats_srag),
        },
        "comp_wins": comp_wins[:10],
        "teamem_beats_full": teamem_beats_full[:10],
        "teamem_beats_sessionrag_multihop": teamem_beats_srag[:10],
    }
    out_path = os.path.join(ROOT, "results", f"cases_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("Case counts:", out["counts"])
    for label, grp in [("TEA-Mem > Full", teamem_beats_full[:4]), ("TEA-Mem > SessionRAG (multi-hop)", teamem_beats_srag[:3])]:
        print(f"\n=== {label} ===")
        for c in grp:
            print(f"  [{c['cat_name']}] {c['conv_id']} Q={c['question']}")
            print(f"    gold={c['gold']} | teamem={c['teamem_pred']}")
            for m in ["full", "sessionrag", "mem0", "amem"]:
                if m in c["preds"]:
                    print(f"    {m:10s} ({c['judges'][m]}): {c['preds'][m][:75]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "testfull")
