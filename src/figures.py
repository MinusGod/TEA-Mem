"""Generate publication-grade paper figures (300 DPI PNG + vector PDF) with cohesive visual hierarchy."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from report import load_tag, summarize

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#333333",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1a1a1a",
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Harmonious publication palette: muted cool/neutral baselines, high-contrast crimson for TEA-Mem
C = {
    "full": "#495057",                 # Charcoal upper bound
    "memorybank": "#c9b393",           # Warm sand (weakest compression)
    "memgpt": "#9db8a0",               # Muted sage
    "mem0": "#d99b66",                 # Soft amber
    "rag": "#7ea1c4",                  # Soft steel blue
    "amem": "#8f7db8",                 # Muted violet (strongest compression)
    "sessionrag": "#2b8cbe",           # Crisp cerulean (lossless baseline)
    "teamem_v4": "#b3001b",            # Signature deep crimson (ours)
    "teamem_v4_q": "#b3001b",
    "teamem_v4_q_norelpack": "#e8a5ad",
    "teamem_v4_nodualanchor": "#a6c8e0",
    "teamem_v4_norrf": "#8fb7d6",
    "teamem_v4_nodecomp": "#75a3c7",
    "teamem_v4_notemporal": "#5b8db8",
    "teamem_v4_nofacts": "#e09f5a",
    "teamem_v4_noexpand": "#d97b54",
}

LABEL = {
    "full": "Full-context",
    "rag": "Naive RAG",
    "sessionrag": "Session-RAG",
    "memorybank": "MemoryBank",
    "memgpt": "MemGPT",
    "mem0": "Mem0",
    "amem": "A-MEM",
    "teamem_v4": "TEA-Mem (ours)",
    "teamem_v4_q": "TEA-Mem (ours)",
    "teamem_v4_q_norelpack": "TEA-Mem w/o rel. packing",
    "teamem_v4_nofacts": "w/o fact index",
    "teamem_v4_noexpand": "w/o expansion",
}

HALO = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86)


def _save(fig, stem):
    fig.savefig(os.path.join(FIG, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(FIG, f"{stem}.pdf"))
    plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    ax.set_xlim(0, 11.6); ax.set_ylim(0, 5.45); ax.axis("off")

    # Phase I container (Offline Build)
    ax.add_patch(FancyBboxPatch((0.12, 2.95), 11.36, 2.36, boxstyle="round,pad=0.08",
                                fc="#fdfaf4", ec="#d8ab6e", lw=1.15, ls="--", zorder=0))
    ax.text(0.28, 5.13, "Phase I: Evidence-Immutable Dual-Anchor Indexing (Offline / Per-Session Parallel Build)",
            fontsize=9.4, fontweight="bold", color="#8c4f00")

    # Phase II container (Online Query)
    ax.add_patch(FancyBboxPatch((0.12, 0.12), 11.36, 2.38, boxstyle="round,pad=0.08",
                                fc="#f4faf6", ec="#72b082", lw=1.15, ls="--", zorder=0))
    ax.text(0.28, 2.32, "Phase II: Query-Balanced Dual-Channel Retrieval & Relevance Budget Packing (Online)",
            fontsize=9.4, fontweight="bold", color="#1a5e2d")

    def box(x, y, w, h, title, body="", fc="#ffffff", ec="#333333", lw=1.1, title_c="#111111", title_fs=8.5, body_fs=7.5):
        # Soft drop shadow
        ax.add_patch(FancyBboxPatch((x + 0.03, y - 0.03), w, h, boxstyle="round,pad=0.06",
                                    fc="#00000010", ec="none", zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        if body:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_c, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=body_fs, color="#2e2e2e", linespacing=1.28, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_c, zorder=3)

    def arr(x1, y1, x2, y2, lbl="", lx=0, ly=0, color="#333333", ls="-", rad=0.0, lw=1.25):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, lw=lw, color=color, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}", zorder=4))
        if lbl:
            ax.text(lx, ly, lbl, fontsize=7.4, color=color, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)

    # Phase I boxes (cleanly separated so Ch.1 & Ch.2 arrows never cross any box text!)
    box(0.28, 3.45, 2.02, 1.38, "Sessions $S_1 \\ldots S_n$",
        "e.g., Fri 28 Jul 2023\nD14:3 \"Last Friday I went\nto a dance class...\"",
        fc="#f1f3f5", ec="#555555")
    box(2.72, 3.72, 2.48, 1.12, "Weekday-Grounded Extractor",
        "1 parallel LLM call / session\nResolves relative → absolute date\n(never edits or drops raw turns)",
        fc="#fdebd0", ec="#c87f24")
    box(5.65, 3.92, 2.82, 0.96, "Fact Index $I_F$ (BM25 / Hybrid)",
        "(Gina, \"went to dance class\",\nτ = 21 Jul 2023, event, src=[D14:3])",
        fc="#fdebd0", ec="#c87f24", body_fs=7.3)
    box(5.65, 3.06, 2.82, 0.64, "Immutable Evidence Store $E$ ($I_E$)",
        "Lossless raw turns + dates (never deleted)",
        fc="#dcebf7", ec="#2b6cb0", body_fs=7.1)
    box(8.88, 3.12, 2.45, 1.72, "Core Invariants",
        "• Extraction is a traceable index,\n  never a substitute for evidence\n• Append-only state updates\n  (no destructive overwrites)\n• Validated src ⊆ ids(E) pointers",
        fc="#ffffff", ec="#adb5bd", lw=0.95, body_fs=7.2)

    arr(2.30, 4.28, 2.72, 4.28)
    arr(2.30, 3.62, 5.65, 3.36, "lossless raw turns", 3.92, 3.33, "#2b6cb0")
    arr(5.20, 4.38, 5.65, 4.38)
    arr(7.06, 3.92, 7.06, 3.70, "src", 7.42, 3.81, "#8c5600", "--")

    # Phase II boxes with numbered step badges
    box(0.28, 0.62, 1.72, 1.32, "Query $q$",
        "\"When did Gina go\nto dance class?\"\n+ time_focus",
        fc="#f1f3f5", ec="#555555")
    box(2.36, 0.62, 2.34, 1.32, "① Query Decomposition",
        "1 lightweight call → ≤3 subqueries\nPer-subquery max-norm\n+ top-1 hop guarantee",
        fc="#e2f0d9", ec="#2d7a3a", body_fs=7.1)
    box(5.08, 1.24, 2.90, 0.88, "② Dual-Channel Retrieval",
        "Ch.1: Top-k facts → src(f)\nCh.2: Guarded raw turns (s̃ ≥ 0.28)\nCross-channel consensus boost",
        fc="#e2f0d9", ec="#2d7a3a", body_fs=7.3)
    box(5.08, 0.26, 2.90, 0.78, "③ Relevance Budget Packing",
        "Greedy pack Tier 1 → Tier 2 (±1)\nin budget B → sort chronologically",
        fc="#d4edda", ec="#1e6b34", body_fs=7.3)
    box(8.42, 0.56, 2.90, 1.44, "④ Context $C(q,M)$ → LLM",
        "Dual-anchor (d_i; event: τ) timeline\n+ chronological raw excerpts\n→ Concise Answer / Abstention",
        fc="#fbe9eb", ec="#b3001b", lw=1.45, title_c="#800012", body_fs=7.4)

    arr(2.00, 1.28, 2.36, 1.28)
    arr(4.70, 1.46, 5.08, 1.66)
    # Route Ch.1 cleanly LEFT of Store E (zero overlap with Store E box!)
    arr(5.65, 4.18, 5.42, 2.12, "Ch.1 facts", 4.92, 2.72, "#c87f24", rad=0.26)
    # Route Ch.2 straight down from Store E bottom
    arr(7.08, 3.06, 6.88, 2.12, "Ch.2 raw turns", 7.52, 2.72, "#2b6cb0")
    arr(6.53, 1.24, 6.53, 1.04)
    arr(7.98, 0.66, 8.42, 1.08)
    arr(7.98, 1.68, 8.42, 1.48)

    _save(fig, "fig_arch")


def fig_categories(test, sig):
    cats = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial", "overall_1_4"]
    cat_labels = ["Single-hop\n(n=727)", "Multi-hop\n(n=239)", "Temporal\n(n=258)",
                  "Open-domain\n(n=83)", "Adversarial\n(n=375)", "Overall 1–4\n(n=1,307)"]
    ms = ["full", "memorybank", "memgpt", "mem0", "rag", "amem", "sessionrag", "teamem_v4"]
    ms = [m for m in ms if m in test]

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    n_m = len(ms)
    w = 0.098
    xs = np.arange(len(cats))
    for i, m in enumerate(ms):
        vals = []
        for c in cats:
            if c == "overall_1_4":
                vals.append(test[m]["overall_1_4"] * 100)
            elif c == "adversarial":
                vals.append(test[m]["adversarial"] * 100)
            else:
                vals.append(test[m]["bycat"].get(c, 0) * 100)
        offset = (i - (n_m - 1) / 2) * w
        is_ours = (m == "teamem_v4")
        bars = ax.bar(xs + offset, vals, w, label=LABEL[m], color=C[m],
                      edgecolor="#1a1a1a" if is_ours else "white",
                      linewidth=0.95 if is_ours else 0.35, zorder=3)
        if m in sig and "ci95" in sig[m]:
            lo, hi = sig[m]["ci95"]
            ov = vals[-1]
            ax.errorbar(xs[-1] + offset, ov, yerr=[[ov - lo * 100], [hi * 100 - ov]],
                        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=1.8, zorder=4)
        if m in ("full", "amem", "sessionrag", "teamem_v4"):
            for bi, b in enumerate(bars):
                if bi in (1, 2, 5) or is_ours:
                    extra_y = 3.0 if (bi == 5 and m in sig and "ci95" in sig[m]) else 1.0
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + extra_y,
                            f"{vals[bi]:.1f}", ha="center", va="bottom",
                            fontsize=6.8, fontweight="bold" if is_ours else "normal",
                            color="#800012" if is_ours else "#333333", rotation=90)

    # Subtle callout highlighting Temporal breakthrough (+18.6pp over Full)
    ax.annotate("+18.6pp vs. Full", xy=(2 + 3.5 * w, 78.0), xytext=(2.05, 92.5),
                ha="center", fontsize=7.8, fontweight="bold", color="#800012",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fbe9eb", ec="#b3001b", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#b3001b", lw=1.0))
    # Subtle callout on Overall parity at 1/9.1 tokens
    ax.annotate("Parity w/ Full (p=0.903)\nat 1/9.1 tokens", xy=(5 + 3.5 * w, 83.2), xytext=(5.12, 97.5),
                ha="center", fontsize=7.4, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.22", fc="#f8f9fa", ec="#6c757d", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))

    ax.set_xticks(xs)
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("LLM-Judge Accuracy (%)")
    ax.grid(axis="y", alpha=0.25, ls="--", zorder=1)
    ax.legend(fontsize=8.2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=True, facecolor="white", edgecolor="#dddddd")
    fig.suptitle("Per-Category & Overall Accuracy on Full LoCoMo Test Set (1,682 QAs, BM25)",
                 y=1.09, fontsize=11, fontweight="bold")
    _save(fig, "fig_categories")


def fig_tradeoff(test, sig):
    rec_path = os.path.join(RES, "recall_testfull_bm25.json")
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.35))

    # Panel (a): Pareto Accuracy-Cost
    plot_ms = ["mem0", "rag", "amem", "memgpt", "memorybank", "teamem_v4", "sessionrag", "full"]
    offsets = {
        "mem0": (7, -3), "rag": (7, 4), "amem": (7, 3), "memgpt": (7, -9),
        "memorybank": (7, -3), "teamem_v4": (9, 6),
        "sessionrag": (8, -6), "full": (-66, -15),
    }
    pareto = [m for m in ["mem0", "amem", "teamem_v4", "full"] if m in test]
    px = [test[m]["avg_prompt_tokens"] for m in pareto]
    py = [test[m]["overall_1_4"] * 100 for m in pareto]
    ax1.fill_between(px, 46, py, color="#f1f3f5", alpha=0.55, zorder=1)
    ax1.plot(px, py, "--", color="#6c757d", lw=1.1, alpha=0.85, zorder=2, label="Pareto frontier")

    for m in plot_ms:
        if m not in test:
            continue
        x = test[m]["avg_prompt_tokens"]
        y = test[m]["overall_1_4"] * 100
        is_ours = (m == "teamem_v4")
        ax1.scatter(x, y, s=155 if is_ours else 68,
                    color=C[m], marker="*" if is_ours else ("D" if m == "full" else "o"),
                    edgecolors="#1a1a1a" if is_ours else "white", linewidths=0.85, zorder=4)
        if m in sig and "ci95" in sig[m]:
            lo, hi = sig[m]["ci95"]
            ax1.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="none",
                         ecolor=C[m], alpha=0.65, elinewidth=1.05, capsize=2.5, zorder=3)
        dx, dy = offsets.get(m, (6, 4))
        ax1.annotate(f"{LABEL[m]} ({y:.1f}%)", (x, y), textcoords="offset points",
                     xytext=(dx, dy), fontsize=7.8,
                     fontweight="bold" if is_ours else "normal",
                     color="#800012" if is_ours else "#222222", bbox=HALO)

    if "teamem_v4_noexpand" in test and "teamem_v4" in test:
        nx = test["teamem_v4_noexpand"]["avg_prompt_tokens"]
        ny = test["teamem_v4_noexpand"]["overall_1_4"] * 100
        tx = test["teamem_v4"]["avg_prompt_tokens"]
        ty = test["teamem_v4"]["overall_1_4"] * 100
        ax1.scatter(nx, ny, s=58, color=C["teamem_v4_noexpand"], marker="s", edgecolors="#222222", linewidths=0.5, zorder=4)
        ax1.annotate(f"w/o expansion ({ny:.1f}%)", (nx, ny), textcoords="offset points",
                     xytext=(-48, -16), fontsize=7.4, color="#555555", bbox=HALO)
        ax1.annotate("", xy=(tx * 0.94, ty - 0.3), xytext=(nx * 1.05, ny + 0.3),
                     arrowprops=dict(arrowstyle="->", color="#b3001b", lw=1.2, ls=":", alpha=0.8))

    ax1.set_xscale("log")
    ax1.set_xlim(240, 34000)
    ax1.set_ylim(46, 76)
    ax1.set_xlabel("Avg Answer Prompt Tokens (log scale)")
    ax1.set_ylabel("Overall Accuracy, Cat 1–4 (%)")
    ax1.set_title("(a) Accuracy–Cost Pareto Frontier (1,682 QAs)")
    ax1.grid(alpha=0.25, ls="--")

    # Panel (b): Intermediate Evidence Recall vs QA Accuracy
    rec_ms = [m for m in ["teamem_v4_noexpand", "memgpt", "rag", "teamem_v4_nofacts",
                          "sessionrag", "teamem_v4", "full"] if m in rec and m in test]
    xs_r = [rec[m]["overall_1_4"]["all_ev_hit"] for m in rec_ms]
    ys_r = [test[m]["overall_1_4"] * 100 for m in rec_ms]
    r_offs = {
        "teamem_v4_noexpand": (7, -3), "memgpt": (7, -9), "rag": (7, 4),
        "teamem_v4_nofacts": (7, -5), "sessionrag": (8, -8),
        "teamem_v4": (-44, 10), "full": (-38, 10),
    }
    lbl_map = {
        "teamem_v4_noexpand": "w/o evidence expansion",
        "memgpt": "MemGPT",
        "rag": "Naive RAG",
        "teamem_v4_nofacts": "w/o fact index",
        "sessionrag": "Session-RAG",
        "teamem_v4": "TEA-Mem (ours)",
        "full": "Full-context",
    }
    if len(xs_r) >= 3:
        coef = np.polyfit(xs_r, ys_r, 1)
        xline = np.linspace(0, 100, 50)
        ax2.plot(xline, np.polyval(coef, xline), "--", color="#6c757d", lw=1.1, alpha=0.75, zorder=2)
        corr = np.corrcoef(xs_r, ys_r)[0, 1]
        ax2.text(4, 72.5, f"Pearson $r = {corr:.2f}$ ($R^2 = {corr**2:.2f}$)",
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#adb5bd"))
    for m, xr, yr in zip(rec_ms, xs_r, ys_r):
        is_ours = (m == "teamem_v4")
        ax2.scatter(xr, yr, s=155 if is_ours else 64,
                    color=C.get(m, "#555555"),
                    marker="*" if is_ours else ("D" if m == "full" else ("s" if "no" in m else "o")),
                    edgecolors="#1a1a1a" if is_ours else "white", linewidths=0.85, zorder=4)
        dx, dy = r_offs.get(m, (5, 4))
        ax2.annotate(lbl_map.get(m, m), (xr, yr), textcoords="offset points", xytext=(dx, dy),
                     fontsize=7.6, fontweight="bold" if is_ours else "normal",
                     color="#800012" if is_ours else "#222222", bbox=HALO)

    ax2.set_xlim(-5, 108)
    ax2.set_ylim(46, 76)
    ax2.set_xlabel("All-Evidence Hit@Context (%)")
    ax2.set_ylabel("Overall Accuracy, Cat 1–4 (%)")
    ax2.set_title("(b) Evidence Recall Drives End-to-End Accuracy")
    ax2.grid(alpha=0.25, ls="--")

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_tradeoff")


def fig_ablation_hops():
    deep_path = os.path.join(RES, "deep_eval_testfull.json")
    deep = json.load(open(deep_path)) if os.path.exists(deep_path) else {}
    t622 = json.load(open(os.path.join(RES, "summary_test.json")))
    sig622 = json.load(open(os.path.join(RES, "significance_test_teamem_v4.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35))

    # Panel (a): Full unified component ablations (622 QAs) with exact rounded deltas
    abl_ms = ["teamem_v4", "teamem_v4_nodualanchor", "teamem_v4_norrf",
              "teamem_v4_nodecomp", "teamem_v4_notemporal",
              "teamem_v4_nofacts", "teamem_v4_noexpand", "rag"]
    abl_lbls = ["TEA-Mem (ours)", "w/o dual anchor", "w/o balanced norm.",
                "w/o decomposition", "w/o temporal anchoring",
                "w/o fact index", "w/o evidence expansion", "Naive RAG (turns)"]
    abl_ms = [m for m in abl_ms if m in t622]
    ys = np.arange(len(abl_ms))[::-1]
    vals = [round(t622[m]["overall_1_4"] * 100, 1) for m in abl_ms]
    cols = [C.get(m, "#777777") for m in abl_ms]
    ax1.barh(ys, vals, height=0.62, color=cols, edgecolor="#222222", linewidth=0.55, zorder=3)
    ax1.axvline(vals[0], color="#b3001b", ls=":", lw=0.95, alpha=0.55, zorder=2)
    for y, m, v in zip(ys, abl_ms, vals):
        txt_x = v + 0.8
        if m in sig622 and "ci95" in sig622[m]:
            lo, hi = sig622[m]["ci95"]
            ax1.errorbar(v, y, xerr=[[v - lo * 100], [hi * 100 - v]], fmt="none",
                         ecolor="#1a1a1a", elinewidth=0.95, capsize=2.2, zorder=4)
            txt_x = hi * 100 + 0.8
        delta = round(v - vals[0], 1)
        dstr = "" if m == "teamem_v4" else f" ({delta:+.1f}pp)"
        ax1.text(txt_x, y, f"{v:.1f}%{dstr}", va="center", fontsize=7.6,
                 fontweight="bold" if m == "teamem_v4" else "normal",
                 color="#800012" if m == "teamem_v4" else "#222222")
    ax1.set_yticks(ys)
    ax1.set_yticklabels(abl_lbls[:len(abl_ms)], fontsize=8.4)
    ax1.set_xlim(38, 86)
    ax1.set_xlabel("Overall Accuracy, Cat 1–4 (%)")
    ax1.set_title("(a) Component Ablations on Test Subset (622 QAs)")
    ax1.grid(axis="x", alpha=0.25, ls="--", zorder=1)

    # Panel (b): Accuracy by Evidence Hop Count (testfull, 1,682 QAs)
    if deep:
        hops = ["1", "2", "3+"]
        hop_lbls = ["1-hop\n(n=945)", "2-hop\n(n=188)", "3+ hops\n(n=168)"]
        line_ms = ["full", "teamem_v4", "sessionrag", "amem",
                   "teamem_v4_nofacts", "teamem_v4_noexpand", "mem0", "rag"]
        for m in line_ms:
            if m not in deep:
                continue
            yv = [deep[m]["by_hops"].get(h, {}).get("acc", 0) for h in hops]
            is_ours = (m == "teamem_v4")
            ax2.plot(range(len(hops)), yv,
                     marker="*" if is_ours else ("D" if m == "full" else ("s" if "no" in m else "o")),
                     markersize=9.0 if is_ours else 5.2,
                     lw=2.4 if is_ours else 1.45,
                     ls="--" if m == "full" else (":" if "no" in m else "-"),
                     color=C[m], label=LABEL[m], zorder=4 if is_ours else 3)
        ax2.set_xticks(range(len(hops)))
        ax2.set_xticklabels(hop_lbls, fontsize=8.8)
        ax2.set_ylim(28, 84)
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("(b) Accuracy Scaling by Evidence Hop Count (1,682 QAs)")
        ax2.legend(fontsize=7.3, ncol=2, loc="lower left", frameon=True, facecolor="white", edgecolor="#dddddd")
        ax2.grid(alpha=0.25, ls="--")

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_ablation_hops")


def fig_retriever():
    bm_path = os.path.join(RES, "summary_test.json")
    hy_path = os.path.join(RES, "summary_test_hybrid.json")
    if not (os.path.exists(bm_path) and os.path.exists(hy_path)):
        return
    bm = json.load(open(bm_path))
    hy = json.load(open(hy_path))
    ms = ["rag", "sessionrag", "mem0", "amem", "teamem_v4"]
    ms = [m for m in ms if m in bm and m in hy]
    xs = np.arange(len(ms))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    b_vals = [bm[m]["overall_1_4"] * 100 for m in ms]
    h_vals = [hy[m]["overall_1_4"] * 100 for m in ms]
    b1 = ax.bar(xs - w / 2, b_vals, w, label="BM25 (Lexical)", color="#5b8db8", edgecolor="white", zorder=3)
    b2 = ax.bar(xs + w / 2, h_vals, w, label="Hybrid (BM25 + all-MiniLM-L6-v2)", color="#b3001b", edgecolor="white", zorder=3)
    if "full" in bm:
        fc = bm["full"]["overall_1_4"] * 100
        ax.axhline(fc, color="#495057", ls="--", lw=1.25, zorder=2, label=f"Full-context upper bound ({fc:.1f}%)")
    for bar, v in list(zip(b1, b_vals)) + list(zip(b2, h_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold" if v > 65 else "normal",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=5)

    # Callout on Session-RAG truncation collapse
    ax.annotate("−13.8pp\n(256-tok trunc.)", xy=(1 + w / 2, 50.8), xytext=(1 + w / 2 + 0.15, 57.5),
                ha="center", fontsize=7.4, fontweight="bold", color="#800012",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fbe9eb", ec="#b3001b", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#b3001b", lw=1.0), zorder=6)
    ax.annotate("+6.0pp vs. Full", xy=(4 + w / 2, 71.2), xytext=(3.88, 75.2),
                ha="center", fontsize=7.6, fontweight="bold", color="#800012",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fbe9eb", ec="#b3001b", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#b3001b", lw=0.95), zorder=6)

    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[m] for m in ms], fontsize=9)
    ax.set_ylim(38, 78)
    ax.set_ylabel("Overall Accuracy, Cat 1–4 (%)")
    ax.grid(axis="y", alpha=0.25, ls="--", zorder=1)
    ax.legend(fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=True, facecolor="white", edgecolor="#dddddd")
    fig.suptitle("Cross-Retriever Generalization on LoCoMo Test Subset (622 QAs)",
                 y=1.08, fontsize=10.8, fontweight="bold")
    _save(fig, "fig_retriever")


def fig_lme():
    p_bm = os.path.join(RES, "summary_lme_v4.json")
    p_hy = os.path.join(RES, "summary_lme_v4_hybrid.json")
    if not os.path.exists(p_bm):
        return
    bm = json.load(open(p_bm))
    hy = json.load(open(p_hy)) if os.path.exists(p_hy) else {}
    types = ["single-session-user", "single-session-assistant", "single-session-preference",
             "multi-session", "temporal-reasoning", "knowledge-update", "overall"]
    tlbls = ["SS-User", "SS-Asst", "SS-Pref", "Multi-Sess", "Temporal", "Know-Upd", "Overall"]
    series = [
        ("Full-context (109k tok)", C["full"], [bm["full"]["bytype"].get(t, bm["full"]["overall"]) * 100 for t in types]),
        ("Naive RAG (BM25)", C["rag"], [bm["rag"]["bytype"].get(t, bm["rag"]["overall"]) * 100 for t in types]),
        ("Session-RAG (BM25)", C["sessionrag"], [bm["sessionrag"]["bytype"].get(t, bm["sessionrag"]["overall"]) * 100 for t in types]),
        ("TEA-Mem w/o rel. packing", C["teamem_v4_q_norelpack"], [bm["teamem_v4_q_norelpack"]["bytype"].get(t, bm["teamem_v4_q_norelpack"]["overall"]) * 100 for t in types]),
        ("TEA-Mem (BM25)", "#b3001b", [bm["teamem_v4_q"]["bytype"].get(t, bm["teamem_v4_q"]["overall"]) * 100 for t in types]),
    ]
    if "teamem_v4_q" in hy:
        series.append(("TEA-Mem (Hybrid)", "#67000d",
                       [hy["teamem_v4_q"]["bytype"].get(t, hy["teamem_v4_q"]["overall"]) * 100 for t in types]))
    fig, ax = plt.subplots(figsize=(11.4, 4.2))
    xs = np.arange(len(types))
    w = 0.128
    n_s = len(series)
    for i, (lbl, col, vals) in enumerate(series):
        off = (i - (n_s - 1) / 2) * w
        is_ours = lbl in ("TEA-Mem (BM25)", "TEA-Mem (Hybrid)")
        bars = ax.bar(xs + off, vals, w, label=lbl, color=col,
                      edgecolor="#1a1a1a" if is_ours else "white",
                      linewidth=0.8 if is_ours else 0.35, zorder=3)
        if is_ours or "Full-context" in lbl:
            for bi, b in enumerate(bars):
                if bi == 6:
                    ax.text(b.get_x() + b.get_width() / 2, vals[bi] + 1.5, f"{vals[bi]:.1f}",
                            ha="center", va="bottom", fontsize=6.9, rotation=90,
                            fontweight="bold" if is_ours else "normal",
                            color="#67000d" if "Hybrid" in lbl else ("#800012" if is_ours else "#333333"))
                elif (bi in (1, 4, 5) and "Hybrid" not in lbl) or (bi == 3 and "Hybrid" in lbl):
                    ax.text(b.get_x() + b.get_width() / 2, vals[bi] + 1.2, f"{vals[bi]:.0f}",
                            ha="center", va="bottom", fontsize=6.8,
                            fontweight="bold" if is_ours else "normal",
                            color="#67000d" if "Hybrid" in lbl else ("#800012" if is_ours else "#333333"))

    # Callout showing packing fix (+60pp on SS-Asst) and 1/33 token cost
    ax.annotate("40% → 100%\n(rel. packing, p=0.031)", xy=(1 + 1.8 * w, 105.8), xytext=(2.25, 110.5),
                ha="center", fontsize=7.4, fontweight="bold", color="#800012",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fbe9eb", ec="#b3001b", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#b3001b", lw=0.95))
    ax.annotate("1/33 tokens\nvs. Full (109k)", xy=(6 + 2.5 * w, 94.5), xytext=(5.95, 106.5),
                ha="center", fontsize=7.4, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#6c757d", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))

    ax.set_xticks(xs)
    ax.set_xticklabels(tlbls, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("LLM-Judge Accuracy (%)")
    ax.grid(axis="y", alpha=0.25, ls="--", zorder=1)
    ax.legend(fontsize=8.0, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=True, facecolor="white", edgecolor="#dddddd")
    fig.suptitle("LongMemEval-S Per-Ability & Overall Accuracy (115k-token Haystacks, n=60)",
                 y=1.09, fontsize=10.8, fontweight="bold")
    _save(fig, "fig_lme")


def fig_xback():
    p_qw = os.path.join(RES, "summary_test.json")
    p_ds = os.path.join(RES, "summary_xback.json")
    if not (os.path.exists(p_qw) and os.path.exists(p_ds)):
        return
    qw = json.load(open(p_qw))
    ds = json.load(open(p_ds))
    ms = ["rag", "memorybank", "memgpt", "mem0", "amem", "sessionrag", "teamem_v4", "full"]
    ms = [m for m in ms if m in qw and m in ds]
    xs = np.arange(len(ms))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.2, 3.95))
    q_vals = [qw[m]["overall_1_4"] * 100 for m in ms]
    d_vals = [ds[m]["overall_1_4"] * 100 for m in ms]
    b1 = ax.bar(xs - w / 2, q_vals, w, label="Qwen3.8-Flash Backbone", color="#5b8db8", edgecolor="white", zorder=3)
    b2 = ax.bar(xs + w / 2, d_vals, w, label="DeepSeek-V4.1-Flash Backbone", color="#b3001b", edgecolor="white", zorder=3)
    # Soft highlight band behind TEA-Mem (ours)
    ours_idx = ms.index("teamem_v4")
    ax.axvspan(ours_idx - 0.45, ours_idx + 0.45, color="#fbe9eb", alpha=0.65, zorder=0)
    for bar, v in list(zip(b1, q_vals)) + list(zip(b2, d_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if v >= 65.0 else "normal")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[m] for m in ms], fontsize=8.8, rotation=12, ha="right")
    ax.set_ylim(38, 75)
    ax.set_ylabel("Overall Accuracy, Cat 1–4 (%)")
    ax.grid(axis="y", alpha=0.25, ls="--", zorder=1)
    ax.legend(fontsize=8.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=True, facecolor="white", edgecolor="#dddddd")
    fig.suptitle("Cross-Backbone Robustness on LoCoMo Test Subset (622 QAs)",
                 y=1.08, fontsize=10.8, fontweight="bold")
    _save(fig, "fig_xback")


def fig_sens():
    runs = {}
    d = os.path.join(RES, "raw")
    for tag in sorted(os.listdir(d)):
        if tag.startswith("sens_"):
            p = os.path.join(d, tag, "teamem.json")
            if os.path.exists(p):
                runs[tag] = summarize(json.load(open(p)))["overall_1_4"] * 100
    base = summarize(json.load(open(os.path.join(d, "dev", "teamem.json"))))["overall_1_4"] * 100
    panels = [
        ("cap", [1000, 1500, 2200, 3000], "Context Budget B (words)", 2200),
        ("k", [6, 10, 14, 20], "Retrieved Facts k", 14),
        ("turns", [0, 3, 6, 10], "Raw-Channel Top-k Turns", 6),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35), sharey=True)
    for idx, (ax, (key, vals, label, default_v)) in enumerate(zip(axes, panels)):
        ys = []
        for v in vals:
            tag = f"sens_{key}_{v}"
            ys.append(runs.get(tag, base if v == default_v else None))
        ok = [(v, y) for v, y in zip(vals, ys) if y is not None]
        xv = [v for v, _ in ok]; yv = [y for _, y in ok]
        ax.axhspan(70.0, 72.5, color="#e8f5e9", alpha=0.75, zorder=0)
        ax.plot(xv, yv, "o-", color="#b3001b", lw=1.9, markersize=6, zorder=3)
        dy_def = dict(ok)[default_v]
        ax.scatter([default_v], [dy_def], s=115, color="#b3001b", edgecolors="#1a1a1a", zorder=4)
        ax.annotate(f"default={default_v}\n({dy_def:.1f}%)", (default_v, dy_def),
                    textcoords="offset points", xytext=(-18 if idx == 0 else -12, -25),
                    fontsize=7.6, fontweight="bold", color="#800012", bbox=HALO)
        ax.set_xlabel(label, fontsize=9)
        if idx == 0:
            ax.set_ylabel("Dev Overall Acc, Cat 1–4 (%)", fontsize=9)
            ax.text(1050, 72.8, "Stable plateau (70–72.5%)", fontsize=7.2, color="#2d7a3a", style="italic")
        ax.set_ylim(63.0, 74.8)
        ax.grid(alpha=0.25, ls="--", zorder=1)
    fig.suptitle("Hyper-Parameter Sensitivity on Dev Split (Shared Y-Axis, 144 QAs)",
                 y=1.02, fontsize=10.5, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig_sens")


def fig_scale():
    from data import DATA, load_convs
    # Exact LoCoMo conversation word lengths fallback so figure regeneration works even before downloading locomo10.json
    fallback_sizes = {
        "conv-26": 10961, "conv-30": 8502, "conv-41": 17020, "conv-42": 14113,
        "conv-43": 16642, "conv-44": 16138, "conv-47": 15782, "conv-48": 14434,
        "conv-49": 12109, "conv-50": 15585,
    }
    if os.path.exists(DATA):
        convs = load_convs()
        sizes = {cid: len(c.full_text().split()) for cid, c in convs.items()}
    else:
        sizes = fallback_sizes
    raw = load_tag("testfull")
    fig, ax = plt.subplots(figsize=(6.2, 3.85))
    for m in ["full", "sessionrag", "teamem_v4", "amem", "rag"]:
        if m not in raw:
            continue
        pts = {}
        for r in raw[m]["records"]:
            pts.setdefault(r["conv_id"], []).append(r["answer_prompt_tokens"])
        xs = sorted(pts, key=lambda c: sizes[c])
        xv = [sizes[c] / 1000.0 for c in xs]
        yv = [sum(pts[c]) / len(pts[c]) for c in xs]
        is_ours = (m == "teamem_v4")
        ax.plot(xv, yv,
                marker="*" if is_ours else "o",
                markersize=8.5 if is_ours else 5,
                lw=2.2 if is_ours else 1.4,
                label=LABEL[m], color=C[m])
    ax.annotate("O(N) growth: 16.9k → 22.7k", xy=(15.6, 21200), xytext=(13.2, 26500),
                fontsize=7.6, fontweight="bold", color="#495057", bbox=HALO)
    ax.annotate("O(1) constant ~2.3k", xy=(15.8, 2280), xytext=(13.3, 1420),
                fontsize=7.6, fontweight="bold", color="#800012", bbox=HALO,
                arrowprops=dict(arrowstyle="->", color="#b3001b", lw=0.9))
    ax.set_xlabel("Conversation History Length (k words)")
    ax.set_ylabel("Avg Answer Prompt Tokens (log)")
    ax.set_yscale("log")
    ax.set_ylim(500, 38000)
    ax.legend(fontsize=7.8, ncol=2, loc="center", bbox_to_anchor=(0.48, 0.56),
              frameon=True, facecolor="white", edgecolor="#dddddd")
    ax.grid(alpha=0.25, ls="--")
    ax.set_title("Context Cost Scaling vs. History Length (LoCoMo Test)")
    _save(fig, "fig_scale")


def fig_taxonomy():
    p4 = os.path.join(RES, "taxonomy_testfull_teamem_v4_bm25.json")
    if not os.path.exists(p4):
        return
    t4 = json.load(open(p4))
    order = ["partial_hop_miss", "total_retrieval_miss", "extraction_miss",
             "false_abstention", "abstention_failure",
             "reasoning_error", "temporal_error", "incomplete_aggregation", "judge_strict_or_noise"]
    names = {
        "partial_hop_miss": "Partial multi-hop miss (<all ev)",
        "total_retrieval_miss": "Total retrieval miss (0 ev in ctx)",
        "extraction_miss": "Extraction miss (uncited & absent)",
        "false_abstention": "False abstention (all ev in ctx)",
        "abstention_failure": "Cat-5 abstention failure",
        "reasoning_error": "Reading / inference error",
        "temporal_error": "Temporal resolution / duration error",
        "incomplete_aggregation": "Incomplete list aggregation",
        "judge_strict_or_noise": "Judge strictness / dataset noise",
    }
    st_col = {
        "partial_hop_miss": "#b3001b", "total_retrieval_miss": "#d95f02", "extraction_miss": "#999999",
        "false_abstention": "#4c78a8", "abstention_failure": "#7ea1c4",
        "reasoning_error": "#2d7a3a", "temporal_error": "#74c476",
        "incomplete_aggregation": "#a1d99b", "judge_strict_or_noise": "#8c969e",
    }
    ys = np.arange(len(order))[::-1]
    shares = [t4["share"].get(k, 0.0) for k in order]
    cnts = [t4["counts"].get(k, 0) for k in order]
    cols = [st_col[k] for k in order]
    fig, ax = plt.subplots(figsize=(9.4, 4.05))
    ax.barh(ys, shares, height=0.62, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
    for y, s, c in zip(ys, shares, cnts):
        ax.text(s + 0.45, y, f"{s:.1f}% ({c})", va="center", fontsize=8.0,
                fontweight="bold" if s >= 15 else "normal", color="#222222")
    ax.set_yticks(ys)
    ax.set_yticklabels([names[k] for k in order], fontsize=8.6)
    ax.set_xlim(0, max(shares) + 7.5)
    ax.set_xlabel("Share of Sampled Failures (%)")
    ax.grid(axis="x", alpha=0.25, ls="--", zorder=1)
    handles = [
        Patch(facecolor="#b3001b", label="Retrieval Coverage (50.0%)"),
        Patch(facecolor="#4c78a8", label="Abstention Calibration (31.8%)"),
        Patch(facecolor="#2d7a3a", label="Reasoning & Temporal (16.6%)"),
        Patch(facecolor="#8c969e", label="Extraction (0.0%) / Noise (1.4%)"),
    ]
    ax.legend(handles=handles, fontsize=8.1, loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd")
    ax.set_title(f"TEA-Mem Failure Taxonomy on Full LoCoMo Test (n={t4['n']} sampled / {t4['total_failures']} failures)")
    _save(fig, "fig_taxonomy")


if __name__ == "__main__":
    test = {m: summarize(r) for m, r in load_tag("testfull").items()}
    sig_p = os.path.join(RES, "significance_testfull_teamem_v4.json")
    sig = json.load(open(sig_p)) if os.path.exists(sig_p) else {}
    fig_arch()
    fig_categories(test, sig)
    fig_tradeoff(test, sig)
    fig_ablation_hops()
    fig_retriever()
    fig_lme()
    fig_xback()
    fig_sens()
    fig_scale()
    fig_taxonomy()
    print("figures:", sorted(os.listdir(FIG)))
