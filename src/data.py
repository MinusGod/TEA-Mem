"""LoCoMo data loading, flattening, and stratified dev/test split."""
import json, os, random, re
from datetime import datetime

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "locomo10.json")

CAT_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
DEV_IDS = ["conv-26", "conv-30"]
TEST_IDS = ["conv-41", "conv-42", "conv-43", "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
# stratified per-conversation QA quotas (fixed seed)
QUOTA = {1: 15, 2: 15, 3: 8, 4: 25, 5: 15}


def parse_date(s):
    if not s:
        return None
    s = str(s)
    # e.g. "1:56 pm on 8 May, 2023" or "2023/05/20 (Sat) 09:28"
    m = re.search(r"on\s+(.+)$", s)
    ds = m.group(1) if m else s
    m2 = re.match(r"(\d{4}[/-]\d{2}[/-]\d{2})", ds.strip())
    if m2:
        ds = m2.group(1).replace("/", "-")
    for fmt in ("%d %B, %Y", "%d %B %Y", "%B %d, %Y", "%B %d %Y",
                "%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S", "%B %Y", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(ds.strip(), fmt)
        except ValueError:
            continue
    return None


class Conv:
    def __init__(self, raw):
        self.sample_id = raw["sample_id"]
        self.speaker_a = raw["conversation"]["speaker_a"]
        self.speaker_b = raw["conversation"]["speaker_b"]
        self.sessions = []   # list of {idx, chrono_idx, date, turns:[{dia_id,speaker,text}]}
        self.turns = []      # flat chronological
        self.turn_by_id = {}
        self.chrono_by_sess = {}
        c = raw["conversation"]
        i = 1
        while f"session_{i}" in c:
            date = parse_date(c.get(f"session_{i}_date_time", ""))
            turns = c[f"session_{i}"]
            sess = {"idx": i, "chrono_idx": i, "date": date,
                    "date_str": c.get(f"session_{i}_date_time", ""), "turns": turns}
            self.sessions.append(sess)
            self.chrono_by_sess[i] = i
            for t in turns:
                tt = dict(t)
                tt["session"] = i
                tt["chrono_session"] = i
                tt["date"] = date
                self.turns.append(tt)
                self.turn_by_id[t["dia_id"]] = tt
            i += 1
        self.last_date = self.sessions[-1]["date"]
        self.query_date = self.last_date
        self.qa_all = raw["qa"]
        self.gi_by_id = {t["dia_id"]: i for i, t in enumerate(self.turns)}

    def session_text(self, sess, with_ids=False, with_weekday=False):
        fmt = "%A, %d %B %Y" if with_weekday else "%d %B %Y"
        d = sess["date"].strftime(fmt) if sess["date"] else sess["date_str"]
        idx = sess.get("chrono_idx", sess["idx"]) if with_weekday else sess["idx"]
        lines = [f"[Session {idx} — {d}]"]
        for t in sess["turns"]:
            tag = f" ({t['dia_id']})" if with_ids else ""
            lines.append(f"{t['speaker']}{tag}: {t['text']}")
        return "\n".join(lines)

    def full_text(self, with_ids=False):
        return "\n\n".join(self.session_text(s, with_ids) for s in self.sessions)

    def days_between(self, d1, d2):
        if d1 and d2:
            return abs((d2 - d1).days)
        return 0


def load_convs():
    raw = json.load(open(DATA))
    return {c["sample_id"]: Conv(c) for c in raw}


def sample_qa(conv, seed=42):
    rng = random.Random(seed)
    out = []
    for cat, quota in QUOTA.items():
        pool = [q for q in conv.qa_all if q.get("category") == cat]
        rng.shuffle(pool)
        out.extend(pool[:quota])
    for j, q in enumerate(out):
        q = dict(q)
    return out


def gold_answer(q):
    if q["category"] == 5:
        return "NOT_MENTIONED"
    return str(q.get("answer", ""))


def build_split():
    convs = load_convs()
    split = {"dev": [], "test": []}
    for name, ids in [("dev", DEV_IDS), ("test", TEST_IDS)]:
        for cid in ids:
            for q in sample_qa(convs[cid]):
                split[name].append({"conv_id": cid, "qa": q})
    return split


if __name__ == "__main__":
    convs = load_convs()
    split = build_split()
    from collections import Counter
    for name in ("dev", "test"):
        items = split[name]
        print(name, len(items), Counter(i["qa"]["category"] for i in items))
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "..", "data", "split.json"), "w") as f:
        json.dump(split, f, ensure_ascii=False, indent=1)
    print("split saved")