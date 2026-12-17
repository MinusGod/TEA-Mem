"""LongMemEval-S adapter: build Conv objects per question with GLOBAL session ids
so that session-level extraction prompts are identical across questions and the
LLM disk cache deduplicates them."""
import hashlib, json, os, random
from data import Conv, parse_date

ROOT = os.path.join(os.path.dirname(__file__), "..")
LME = os.path.join(ROOT, "data", "longmemeval_s_cleaned.json")

TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update", "abstention"]


def load_lme():
    return json.load(open(LME))


def session_key(sess):
    return hashlib.md5(json.dumps(sess, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_convs(items):
    """items: list of raw LME questions. Returns {question_id: Conv}."""
    registry = {}
    convs = {}
    for q in items:
        raw = {"sample_id": q["question_id"], "qa": [],
               "conversation": {"speaker_a": "User", "speaker_b": "Assistant"}}
        dates = q.get("haystack_dates") or []
        for i, sess in enumerate(q["haystack_sessions"]):
            k = session_key(sess)
            if k not in registry:
                registry[k] = len(registry) + 1
            gid = registry[k]
            d = dates[i] if i < len(dates) else ""
            turns = [{"speaker": "User" if t.get("role") == "user" else "Assistant",
                      "dia_id": f"D{gid}:{j+1}", "text": t.get("content", "")}
                     for j, t in enumerate(sess)]
            raw["conversation"][f"session_{i+1}"] = turns
            raw["conversation"][f"session_{i+1}_date_time"] = d
            # global label: patch session idx after Conv construction
        c = Conv(raw)
        c.query_date = parse_date(q.get("question_date", "")) or c.last_date
        c.chrono_by_sess = {}
        # relabel sessions/turns with global ids for cross-question cache reuse,
        # while preserving chrono_idx (1..N) for true chronological ordering
        for i, sess in enumerate(q["haystack_sessions"]):
            gid = registry[session_key(sess)]
            c.sessions[i]["idx"] = gid
            c.sessions[i]["chrono_idx"] = i + 1
            c.chrono_by_sess[gid] = i + 1
            for j, t in enumerate(c.sessions[i]["turns"]):
                t["dia_id"] = f"D{gid}:{j+1}"
                t["session"] = gid
                t["chrono_session"] = i + 1
                t["date"] = c.sessions[i]["date"]
        c.turns = [t for s in c.sessions for t in s["turns"]]
        c.turn_by_id = {t["dia_id"]: t for t in c.turns}
        c.gi_by_id = {t["dia_id"]: i for i, t in enumerate(c.turns)}
        convs[q["question_id"]] = c
    return convs, len(registry)


def subset(items, n=200, seed=42):
    rng = random.Random(seed)
    by = {}
    for q in items:
        by.setdefault(q["question_type"], []).append(q)
    out = []
    per = max(1, n // len(by))
    for t in TYPES:
        pool = by.get(t, [])
        rng.shuffle(pool)
        out.extend(pool[:per])
    return out


def to_split(items):
    split = []
    for q in items:
        cat = 5 if q["question_type"] == "abstention" else 4
        split.append({"conv_id": q["question_id"],
                      "qa": {"question": q["question"], "answer": q.get("answer", ""),
                             "category": cat, "lme_type": q["question_type"],
                             "evidence": q.get("answer_session_ids", [])}})
    return split


if __name__ == "__main__":
    items = load_lme()
    from collections import Counter
    print("total:", len(items), Counter(q["question_type"] for q in items))
    sub = subset(items, 200)
    convs, nuniq = build_convs(sub)
    print("subset:", len(sub), "unique sessions:", nuniq)
    ns = [len(c.sessions) for c in convs.values()]
    nt = [len(c.turns) for c in convs.values()]
    print("sessions/q: min", min(ns), "max", max(ns), "mean", sum(ns)/len(ns))
    print("turns/q: min", min(nt), "max", max(nt), "mean", sum(nt)/len(nt))
    c = list(convs.values())[0]
    print("date sample:", c.sessions[0]["date"], c.sessions[0]["date_str"])
    json.dump([q["question_id"] for q in sub], open(os.path.join(ROOT, "data", "lme_subset_ids.json"), "w"))
    print("subset ids saved")