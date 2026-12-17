"""Generate result tables (Markdown + LaTeX + JSON) strictly from raw records."""
import json, os, sys
from collections import defaultdict
from data import CAT_NAMES

ROOT = os.path.join(os.path.dirname(__file__), "..")
ORDER = ["full", "rag", "sessionrag", "memorybank", "memgpt", "mem0", "amem",
         "teamem", "teamem_nodecomp", "teamem_noexpand", "teamem_notemporal",
         "teamem_v4", "teamem_v4_nodecomp", "teamem_v4_norrf", "teamem_v4_norelpack",
         "teamem_v4_nodualanchor", "teamem_v4_noexpand", "teamem_v4_notemporal", "teamem_v4_nofacts",
         "teamem_v4_bridge"]
DISPLAY = {"full": "Full-context", "rag": "Naive RAG", "sessionrag": "Session-RAG",
           "memorybank": "MemoryBank", "memgpt": "MemGPT", "mem0": "Mem0", "amem": "A-MEM",
           "teamem": "Base dual-channel", "teamem_v1": "Single-channel facts",
           "teamem_nodecomp": "  w/o decomposition", "teamem_noexpand": "  w/o evidence expansion",
           "teamem_notemporal": "  w/o temporal anchoring",
           "teamem_v4": "TEA-Mem (ours)",
           "teamem_v4_nodecomp": "  w/o decomposition", "teamem_v4_norrf": "  w/o balanced norm.",
           "teamem_v4_norelpack": "  w/o relevance packing", "teamem_v4_nodualanchor": "  w/o dual anchor",
           "teamem_v4_noexpand": "  w/o evidence expansion", "teamem_v4_notemporal": "  w/o temporal anchoring",
           "teamem_v4_nofacts": "  w/o fact index", "teamem_v4_bridge": "TEA-Mem (+bridge)",
           "teamem_v4_q": "TEA-Mem (ours)", "teamem_v4_q_norelpack": "  w/o rel. packing"}


def load_tag(tag):
    d = os.path.join(ROOT, "results", "raw", tag)
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            j = json.load(open(os.path.join(d, f)))
            out[j["method"]] = j
    return out


def summarize(res):
    rs = res["records"]
    bycat = defaultdict(list)
    for r in rs:
        bycat[r["category"]].append(r)
    acc = {c: sum(x["judge"] for x in v) / len(v) for c, v in bycat.items()}
    n14 = [r for r in rs if r["category"] != 5]
    overall = sum(r["judge"] for r in n14) / len(n14)
    adv = acc.get(5, float("nan"))
    f1s = [r["f1"] for r in n14 if r["f1"] is not None]
    return {"n": len(rs), "overall_1_4": overall, "adversarial": adv,
            "bycat": {CAT_NAMES[c]: acc[c] for c in sorted(acc)},
            "f1_1_4": sum(f1s) / len(f1s) if f1s else 0,
            "avg_ctx_words": sum(r["ctx_words"] for r in rs) / len(rs),
            "avg_prompt_tokens": sum(r["answer_prompt_tokens"] for r in rs) / len(rs),
            "build_tokens": res["build_tokens"], "query_llm_tokens": res["query_llm_tokens"]}


def main(tag):
    data = load_tag(tag)
    sums = {m: summarize(r) for m, r in data.items()}
    methods = [m for m in ORDER if m in sums]
    cats = ["single-hop", "multi-hop", "temporal", "open-domain"]
    lines = [f"# Results — {tag}", "",
             "| Method | Single-hop | Multi-hop | Temporal | Open-dom. | Overall (1–4) | Adversarial | F1 (1–4) | Avg ctx tokens |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        s = sums[m]
        row = [DISPLAY[m]] + [f"{s['bycat'].get(c, 0)*100:.1f}" for c in cats]
        row += [f"**{s['overall_1_4']*100:.1f}**", f"{s['adversarial']*100:.1f}",
                f"{s['f1_1_4']*100:.1f}", f"{s['avg_prompt_tokens']:.0f}"]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Cost", "", "| Method | Build tokens (total) | Query-side LLM tokens | Avg answer prompt tokens |",
              "|---|---|---|---|"]
    for m in methods:
        s = sums[m]
        lines.append(f"| {DISPLAY[m]} | {s['build_tokens']} | {s['query_llm_tokens']} | {s['avg_prompt_tokens']:.0f} |")
    md = "\n".join(lines)
    outdir = os.path.join(ROOT, "results")
    with open(os.path.join(outdir, f"table_{tag}.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(outdir, f"summary_{tag}.json"), "w") as f:
        json.dump(sums, f, indent=1)
    # LaTeX
    tex = ["\\begin{tabular}{lcccccccc}", "\\toprule",
           "Method & Single & Multi & Temporal & Open & Overall & Adv. & F1 & Ctx tok \\\\", "\\midrule"]
    for m in methods:
        s = sums[m]
        vals = [s['bycat'].get(c, 0)*100 for c in cats] + [s['overall_1_4']*100, s['adversarial']*100, s['f1_1_4']*100]
        name = DISPLAY[m].replace(" (ours)", " \\textbf{(ours)}").replace("_", "\\_")
        tex.append(name + " & " + " & ".join(f"{v:.1f}" for v in vals) + f" & {s['avg_prompt_tokens']:.0f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(outdir, f"table_{tag}.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print(md)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")