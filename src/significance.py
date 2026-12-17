"""McNemar exact tests + bootstrap CIs from raw records. Usage: python3 significance.py <tag>"""
import json, math, random, sys, os
from report import load_tag

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main(tag, ref="teamem"):
    data = load_tag(tag)
    if ref not in data:
        print(f"reference method {ref} not in {tag}")
        return

    def key_records(recs, include_cat5=False):
        out = {}
        seen = {}
        for r in recs:
            if not include_cat5 and r["category"] == 5:
                continue
            base = (r["conv_id"], r["question"], r.get("gold", ""))
            occ = seen.get(base, 0)
            seen[base] = occ + 1
            out[(base, occ)] = r["judge"]
        return out

    def pairs(m, include_cat5=False):
        a = key_records(data[ref]["records"], include_cat5=include_cat5)
        b = key_records(data[m]["records"], include_cat5=include_cat5)
        keys = sorted(set(a) & set(b))
        return [(a[k], b[k]) for k in keys]

    def mcnemar(ps):
        b = sum(1 for x, y in ps if x and not y)
        c = sum(1 for x, y in ps if y and not x)
        n = b + c
        if n == 0:
            return b, c, 1.0
        k = min(b, c)
        p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n * 2
        return b, c, min(1.0, p)

    out = {}
    for m in sorted(data):
        if m == ref:
            continue
        ps = pairs(m, include_cat5=False)
        b, c, p = mcnemar(ps)
        ps_all = pairs(m, include_cat5=True)
        ba, ca, pa = mcnemar(ps_all)
        out[m] = {"n": len(ps), "ours_only_correct": b, "other_only_correct": c, "p_two_sided": p,
                  "n_all": len(ps_all), "p_all_two_sided": pa}
        print(f"{ref} vs {m:22s} n={len(ps)} b={b} c={c} p={p:.4g} | all(n={len(ps_all)}) p={pa:.4g}")

    rng = random.Random(0)
    for m in sorted(data):
        vals = [r["judge"] for r in data[m]["records"] if r["category"] != 5]
        means = []
        for _ in range(2000):
            s = [vals[rng.randrange(len(vals))] for _ in range(len(vals))]
            means.append(sum(s) / len(s))
        means.sort()
        lo, hi = means[50], means[1949]
        out.setdefault(m, {})["ci95"] = [lo, hi]
        print(f"{m:22s} overall(1-4) CI95: [{lo*100:.1f}, {hi*100:.1f}]")
    suffix = "" if ref == "teamem" else f"_{ref}"
    with open(os.path.join(ROOT, "results", f"significance_{tag}{suffix}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "testfull"
    ref = sys.argv[2] if len(sys.argv) > 2 else "teamem"
    main(tag, ref)