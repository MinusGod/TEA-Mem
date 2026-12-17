"""Memory methods: 7 comparison baselines + proposed TEA-Mem and ablations.

All methods share:
  - the same backbone LLM (default: qwen3.8-flash, configurable via `.env`)
  - the same controlled retriever (Okapi BM25 or Hybrid BM25 + all-MiniLM-L6-v2)
  - the same answer prompt template (in run.py / run_lme.py)
Differences are purely in memory organization and query-time context construction.

Baselines (controlled re-implementations of core mechanisms):
  full        Full-context upper bound (entire chronological history in prompt)
  rag         Naive RAG over date-prefixed dialogue turns (top-12)
  sessionrag  Lossless whole-session RAG within shared 2,200-word budget
  memorybank  MemoryBank (AAAI'24): session event summaries + user portrait + Ebbinghaus decay
  memgpt      MemGPT (2023): recursive rolling summary + archival turn retrieval
  mem0        Mem0 (2025): LLM fact extraction + serial ADD/UPDATE/DELETE maintenance
  amem        A-MEM (2025): agentic notes (keywords/tags/context) + dynamic 1-hop links

Proposed:
  tea_mem (canonical ID: teamem_v4) — TEA-Mem: Temporal-Evidence Anchored Memory:
    (1) weekday-grounded dual-anchor atomic fact extraction with validated source
        pointers (src); raw dialogue turns retained losslessly in immutable store E
    (2) lightweight query decomposition + per-subquery max-normalized retrieval with
        top-1 hop guarantee
    (3) dual-channel evidence expansion (fact-linked source turns + relevance-guarded
        direct raw retrieval) with two-tier relevance-prioritized budget packing
    (4) chronological re-assembly and explicit [state] temporal conflict adjudication
"""
import asyncio, json, re
from datetime import datetime
from bm25 import BM25, tok
from data import parse_date
from retriever import wrap_existing_index
from llm import chat, chat_text, extract_json
import llm

CTX_WORD_CAP = 2200  # soft cap for retrieved context (words), shared by retrieval methods
RETRIEVER = "bm25"   # "bm25", "dense", or "hybrid"
# sensitivity-analysis knobs (read by TEAMem; defaults = final method)
SENS = {"cap": CTX_WORD_CAP, "k": 14, "turns": 6, "radius": 1}


def _get_idx(mem, key="bm25"):
    obj = mem.get(key)
    if obj is None or RETRIEVER == "bm25":
        return obj
    cache = mem.setdefault("_idx_cache", {})
    return wrap_existing_index(obj, RETRIEVER, cache_dict=cache, cache_key=f"{key}:{RETRIEVER}")


def cap_words(text, cap=CTX_WORD_CAP):
    w = text.split()
    if len(w) <= cap:
        return text
    return " ".join(w[:cap]) + " …"


class Method:
    name = "base"

    def __init__(self):
        self.build_tokens = 0
        self.query_tokens = 0

    async def llm(self, messages, phase="build", max_tokens=2048):
        if llm.BACKBONE == "deepseek":
            max_tokens += 2048  # headroom; thinking disabled below for parity with qwen
        out = await chat(messages, who=llm.BACKBONE, max_tokens=max_tokens,
                         thinking=False if llm.BACKBONE == "deepseek" else None)
        used = out["usage"].get("prompt_tokens", 0) + out["usage"].get("completion_tokens", 0)
        if phase == "build":
            self.build_tokens += used
        else:
            self.query_tokens += used
        return out["content"].strip()

    async def build(self, conv):
        raise NotImplementedError

    async def context(self, conv, question, mem=None):
        raise NotImplementedError


# ---------------------------------------------------------------- full context
class FullContext(Method):
    name = "full"

    async def build(self, conv):
        return {}

    async def context(self, conv, question, mem=None):
        return conv.full_text()


# ---------------------------------------------------------------- naive RAG
class NaiveRAG(Method):
    name = "rag"

    async def build(self, conv):
        docs = []
        for t in conv.turns:
            d = t["date"].strftime("%d %B %Y") if t["date"] else ""
            docs.append(f"{t['speaker']} ({d}): {t['text']}")
        return {"docs": docs, "bm25": BM25(docs)}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        hits = _get_idx(mem, "bm25").topk(question, 12)
        idxs = sorted(i for i, _ in hits)
        lines, cur = [], None
        for i in idxs:
            t = conv.turns[i]
            if t["session"] != cur:
                d = t["date"].strftime("%d %B %Y") if t["date"] else ""
                lines.append(f"[Session {t['session']} — {d}]")
                cur = t["session"]
            lines.append(mem["docs"][i])
        return cap_words("\n".join(lines))


# ---------------------------------------------------------------- MemoryBank
class MemoryBank(Method):
    name = "memorybank"

    async def build(self, conv):
        summaries = []
        async def one(sess):
            p = (f"Summarize the following conversation session between {conv.speaker_a} and "
                 f"{conv.speaker_b} into a compact event summary (3-6 sentences). Keep key facts, "
                 f"events, dates, preferences and plans. Session date: {sess['date_str']}.\n\n"
                 + conv.session_text(sess))
            s = await self.llm([{"role": "user", "content": p}], max_tokens=512)
            return {"idx": sess["idx"], "date": sess["date"], "summary": s}
        summaries = list(await asyncio.gather(*[one(s) for s in conv.sessions]))
        allsum = "\n".join(f"[Session {s['idx']}] {s['summary']}" for s in summaries)
        portrait = await self.llm([{"role": "user", "content":
            f"From these session summaries of {conv.speaker_a} and {conv.speaker_b}, write a compact "
            f"user portrait for each speaker (personality, preferences, life facts, plans). "
            f"Max 150 words total.\n\n{allsum}"}], max_tokens=400)
        docs = [s["summary"] for s in summaries]
        return {"summaries": summaries, "portrait": portrait, "bm25": BM25(docs)}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        import math
        scores = _get_idx(mem, "bm25").scores(question)
        # Ebbinghaus-style retention: R = exp(-t/S), t = days since session, S = 30
        ranked = []
        for i, s in enumerate(mem["summaries"]):
            dt = conv.days_between(s["date"], conv.last_date)
            retention = math.exp(-dt / 30.0)
            ranked.append((i, scores[i] * (0.5 + 0.5 * retention)))
        ranked.sort(key=lambda x: -x[1])
        picked = sorted(ranked[:5], key=lambda x: x[0])
        parts = [f"User portrait:\n{mem['portrait']}", "Session event summaries:"]
        for i, sc in picked:
            if sc <= 0:
                continue
            s = mem["summaries"][i]
            d = s["date"].strftime("%d %B %Y") if s["date"] else ""
            parts.append(f"[Session {s['idx']} — {d}] {s['summary']}")
        return cap_words("\n".join(parts))


# ---------------------------------------------------------------- MemGPT-style
class MemGPT(Method):
    name = "memgpt"

    async def build(self, conv):
        summary = ""
        for sess in conv.sessions:
            p = (f"You maintain the running core-memory summary of a long conversation between "
                 f"{conv.speaker_a} and {conv.speaker_b}. Update the summary with the new session "
                 f"below. Keep it under 350 words; preserve important facts, preferences, events "
                 f"and their dates; drop small talk.\n\nCurrent summary:\n{summary or '(empty)'}\n\n"
                 f"New session ({sess['date_str']}):\n" + conv.session_text(sess))
            summary = await self.llm([{"role": "user", "content": p}], max_tokens=700)
        docs = [f"{t['speaker']}: {t['text']}" for t in conv.turns]
        return {"summary": summary, "docs": docs, "bm25": BM25(docs)}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        hits = _get_idx(mem, "bm25").topk(question, 8)
        idxs = sorted(i for i, _ in hits)
        arch = []
        cur = None
        for i in idxs:
            t = conv.turns[i]
            if t["session"] != cur:
                d = t["date"].strftime("%d %B %Y") if t["date"] else ""
                arch.append(f"[Session {t['session']} — {d}]")
                cur = t["session"]
            arch.append(mem["docs"][i])
        return cap_words(f"Core memory (running summary):\n{mem['summary']}\n\n"
                         f"Archival memory (retrieved turns):\n" + "\n".join(arch))


# ---------------------------------------------------------------- Mem0
class Mem0(Method):
    name = "mem0"

    async def build(self, conv):
        facts = []  # {id, text}
        nid = 0
        # phase 1: extraction is independent per session -> parallel
        async def extract(sess):
            p = (f"Extract the salient, durable facts about {conv.speaker_a} and {conv.speaker_b} "
                 f"from this conversation session ({sess['date_str']}). Output a JSON array of "
                 f"strings, each a self-contained fact (include speaker name; keep dates mentioned). "
                 f"Max 15 facts. Only output JSON.\n\n" + conv.session_text(sess))
            new = extract_json(await self.llm([{"role": "user", "content": p}], max_tokens=1500)) or []
            return [str(x) for x in new if str(x).strip()][:15]
        extracted = await asyncio.gather(*[extract(s) for s in conv.sessions])
        # phase 2: memory management ops are order-dependent -> sequential
        for new in extracted:
            if not new:
                continue
            if facts:
                bm = BM25([f["text"] for f in facts])
                rel = set()
                for nf in new:
                    for i, _ in bm.topk(nf, 3):
                        rel.add(i)
                rel_facts = [facts[i] for i in sorted(rel)][:20]
                p2 = ("You manage a memory store. Existing memories (with ids):\n"
                      + json.dumps(rel_facts, ensure_ascii=False)
                      + "\n\nNew candidate facts:\n" + json.dumps(new, ensure_ascii=False)
                      + "\n\nFor each candidate decide an operation: ADD (new info), UPDATE "
                        "(replace an existing memory id with merged text), DELETE (contradicts/"
                        "supersedes an existing id), or NONE (duplicate). Output JSON array of "
                        '{"action":..., "id": <existing id or null>, "text": <final text>}. Only JSON.')
                ops = extract_json(await self.llm([{"role": "user", "content": p2}], max_tokens=2000)) or []
                for op in ops:
                    if not isinstance(op, dict):
                        continue
                    act = str(op.get("action", "")).upper()
                    txt = str(op.get("text", "")).strip()
                    oid = op.get("id")
                    if act == "ADD" and txt:
                        facts.append({"id": nid, "text": txt}); nid += 1
                    elif act == "UPDATE" and txt:
                        for f in facts:
                            if f["id"] == oid:
                                f["text"] = txt; break
                        else:
                            facts.append({"id": nid, "text": txt}); nid += 1
                    elif act == "DELETE":
                        facts = [f for f in facts if f["id"] != oid]
            else:
                for nf in new:
                    facts.append({"id": nid, "text": nf}); nid += 1
        return {"facts": facts, "bm25": BM25([f["text"] for f in facts]) if facts else None}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        if not mem["facts"]:
            return "(no memories)"
        hits = _get_idx(mem, "bm25").topk(question, 10)
        return cap_words("Memories:\n" + "\n".join(f"- {mem['facts'][i]['text']}" for i, _ in hits))


# ---------------------------------------------------------------- A-MEM
class AMem(Method):
    name = "amem"

    async def build(self, conv):
        notes = []  # {id, content, keywords, tags, context, links:[ids]}
        nid = 0
        # phase 1: note generation independent per session -> parallel
        async def gen(sess):
            p = (f"Create agentic memory notes for this conversation session ({sess['date_str']}) "
                 f"between {conv.speaker_a} and {conv.speaker_b}. Output a JSON array of 3-8 notes, "
                 f'each {{"content": <detailed note, keep dates>, "keywords": [..], "tags": [..], '
                 f'"context": <one-sentence situational context>}}. Only JSON.\n\n'
                 + conv.session_text(sess))
            new = extract_json(await self.llm([{"role": "user", "content": p}], max_tokens=2500)) or []
            return [n for n in new if isinstance(n, dict) and n.get("content")][:8]
        generated = await asyncio.gather(*[gen(s) for s in conv.sessions])
        # phase 2: linking depends on existing notes -> sequential
        for new in generated:
            if not new:
                continue
            if notes:
                bm = BM25([n["content"] + " " + " ".join(n.get("keywords", [])) for n in notes])
                pairs = []
                for j, n in enumerate(new):
                    cand = bm.topk(n["content"], 3)
                    for i, sc in cand:
                        pairs.append({"new": j, "old_id": notes[i]["id"],
                                      "old_content": notes[i]["content"][:200]})
                p2 = ("Link new memory notes to related existing notes. New notes:\n"
                      + json.dumps([{"new": j, "content": n["content"][:200]} for j, n in enumerate(new)], ensure_ascii=False)
                      + "\nCandidate pairs (new index, old_id, old content):\n"
                      + json.dumps(pairs[:40], ensure_ascii=False)
                      + '\nOutput JSON array of {"new": j, "old_id": id} pairs that are genuinely '
                        "related (same topic/event/entity evolution). Only JSON.")
                links = extract_json(await self.llm([{"role": "user", "content": p2}], max_tokens=1200)) or []
                linkmap = {}
                for l in links:
                    if isinstance(l, dict) and "new" in l and "old_id" in l:
                        linkmap.setdefault(l["new"], []).append(l["old_id"])
            else:
                linkmap = {}
            for j, n in enumerate(new):
                notes.append({"id": nid, "content": str(n["content"]),
                              "keywords": [str(x) for x in n.get("keywords", [])],
                              "tags": [str(x) for x in n.get("tags", [])],
                              "context": str(n.get("context", "")),
                              "links": linkmap.get(j, [])})
                nid += 1
        docs = [n["content"] + " " + " ".join(n["keywords"]) + " " + " ".join(n["tags"]) for n in notes]
        return {"notes": notes, "bm25": BM25(docs) if docs else None,
                "by_id": {n["id"]: n for n in notes}}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        if not mem["notes"]:
            return "(no notes)"
        hits = _get_idx(mem, "bm25").topk(question, 5)
        picked = {}
        for i, sc in hits:
            n = mem["notes"][i]
            picked[n["id"]] = n
            for lid in n["links"]:
                if lid in mem["by_id"] and len(picked) < 12:
                    picked[lid] = mem["by_id"][lid]
        parts = []
        for n in picked.values():
            parts.append(f"- {n['content']} [keywords: {', '.join(n['keywords'])}; "
                         f"context: {n['context']}]")
        return cap_words("Memory notes:\n" + "\n".join(parts))


# ---------------------------------------------------------------- TEA-Mem (ours)
class TEAMem(Method):
    name = "teamem"
    # ablation switches
    use_decomp = True
    use_expand = True
    use_temporal = True
    v2 = True  # v2: dual-channel retrieval + broader extraction coverage

    async def build(self, conv):
        facts = []
        nid = 0
        valid_ids = set(conv.turn_by_id)
        cap = 24 if self.v2 else 18
        extra = (" Include also fine-grained personal details: favorite things, feelings, "
                 "objects and their personal meaning, small events." if self.v2 else "")
        async def one(sess):
            dstr = sess["date"].strftime("%d %B %Y") if sess["date"] else sess["date_str"]
            p = (f"Extract atomic memory facts from this conversation session between "
                 f"{conv.speaker_a} and {conv.speaker_b}. Session date: {dstr}. "
                 f"Each turn has an id like (D3:5). Output a JSON array of objects:\n"
                 f'{{"subject": <speaker the fact is about>, "fact": <self-contained statement, '
                 f'include the speaker name>, "time": <absolute date the event happened/happens, '
                 f'resolved against the session date; null if unknown>, "kind": <"state" (ongoing '
                 f'attribute/possession/relationship/job/residence), "event" (one-time occurrence), '
                 f'"preference", or "plan">, "src": [<turn ids supporting the fact>]}}\n'
                 f"Max {cap} facts; cover all substantive information; skip greetings/small talk."
                 + extra + " Only output JSON.\n\n" + conv.session_text(sess, with_ids=True))
            out = extract_json(await self.llm([{"role": "user", "content": p}], max_tokens=4000)) or []
            res = []
            for f in out:
                if not isinstance(f, dict) or not f.get("fact"):
                    continue
                src = [s for s in (f.get("src") or []) if s in valid_ids]
                res.append({"subject": str(f.get("subject", "")), "fact": str(f["fact"]),
                            "time": f.get("time"), "kind": str(f.get("kind", "event")),
                            "src": src, "session": sess["idx"], "sess_date": dstr})
            return res[:cap]
        batches = await asyncio.gather(*[one(s) for s in conv.sessions])
        for b in batches:
            for f in b:
                f["id"] = nid; nid += 1
                facts.append(f)
        docs = [f["subject"] + " " + f["fact"] + " " + str(f.get("time") or "") for f in facts]
        mem = {"facts": facts, "bm25": BM25(docs) if docs else None}
        if self.v2:
            tdocs = [f"{t['speaker']}: {t['text']}" for t in conv.turns]
            mem["turn_bm25"] = BM25(tdocs)
            mem["tdocs"] = tdocs
        return mem

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        if not mem["facts"]:
            return "(no memories)"
        # (1) query analysis / decomposition
        queries = [question]
        time_focus = None
        if self.use_decomp:
            p = (f"Analyze this question about the long conversation between {conv.speaker_a} and "
                 f"{conv.speaker_b}. Output JSON: "
                 f'{{"subqueries": [1-3 short retrieval queries covering ALL information needed '
                 f'(for multi-hop questions include each hop; rephrase with likely keywords)], '
                 f'"time_focus": <date/time expression the question asks about, or null>}}. '
                 f"Only JSON.\nQuestion: {question}")
            ana = extract_json(await self.llm([{"role": "user", "content": p}], phase="query",
                                              max_tokens=400)) or {}
            sq = [str(x) for x in (ana.get("subqueries") or []) if str(x).strip()][:3]
            if sq:
                queries = [question] + sq
            time_focus = ana.get("time_focus")
        # (2) multi-query union retrieval over fact channel
        f_idx = _get_idx(mem, "bm25")
        score = {}
        for q in queries:
            for i, sc in f_idx.topk(q, 8):
                score[i] = max(score.get(i, 0), sc)
        # NOTE: a multiplicative temporal-matching boost was tested in v2 and found
        # inert on dev (lexical date matching almost never fires); removed in v3.
        k_facts = SENS["k"] if self.v2 else 10
        ranked = sorted(score.items(), key=lambda x: -x[1])[:k_facts]
        picked = [mem["facts"][i] for i, _ in ranked]
        # (4) temporal conflict ordering: sort by time; present dates & state tags
        def fkey(f):
            return (f["session"], f["id"])
        picked.sort(key=fkey)
        flines = []
        for f in picked:
            if self.use_temporal:
                t = f.get("time") or f["sess_date"]
                tag = " [state]" if f["kind"] == "state" else ""
                flines.append(f"- ({t}){tag} {f['fact']}")
            else:
                flines.append(f"- {f['fact']}")
        if self.use_temporal:
            parts = ["Memory facts (anchored to dates; for [state] facts about the same subject, "
                     "the LATEST date supersedes earlier ones):"] + flines
        else:
            parts = ["Memory facts:"] + flines
        # (3) evidence expansion from immutable raw store
        if self.use_expand:
            want = set()
            for f in picked:
                for sid in f["src"]:
                    if sid not in conv.gi_by_id:
                        continue
                    gi = conv.gi_by_id[sid]
                    t = conv.turns[gi]
                    for j in (gi - 1, gi, gi + 1):
                        if 0 <= j < len(conv.turns) and conv.turns[j]["session"] == t["session"]:
                            want.add(j)
            # v2 dual-channel: direct raw-turn retrieval catches details missed by extraction
            if self.v2 and "turn_bm25" in mem and SENS["turns"] > 0:
                t_idx = _get_idx(mem, "turn_bm25")
                tscore = {}
                for q in queries:
                    for i, sc in t_idx.topk(q, SENS["turns"]):
                        tscore[i] = max(tscore.get(i, 0), sc)
                for i, _ in sorted(tscore.items(), key=lambda x: -x[1])[:8]:
                    t = conv.turns[i]
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < len(conv.turns) and conv.turns[j]["session"] == t["session"]:
                            want.add(j)
            ev, cur = [], None
            for j in sorted(want):
                t = conv.turns[j]
                if t["session"] != cur:
                    d = t["date"].strftime("%d %B %Y") if t["date"] else ""
                    ev.append(f"[Session {t['session']} — {d}]")
                    cur = t["session"]
                ev.append(f"{t['speaker']}: {t['text']}")
            if ev:
                parts.append("\nOriginal conversation excerpts (ground-truth evidence):\n"
                             + "\n".join(ev))
        return cap_words("\n".join(parts), SENS["cap"])


class TEAMemV1(TEAMem):
    name = "teamem_v1"
    v2 = False


class TEAMemNoDecomp(TEAMem):
    name = "teamem_nodecomp"
    use_decomp = False


class TEAMemNoExpand(TEAMem):
    name = "teamem_noexpand"
    use_expand = False


class TEAMemNoTemporal(TEAMem):
    name = "teamem_notemporal"
    use_temporal = False


# ---------------------------------------------------------------- Session-level RAG
class SessionRAG(Method):
    """Retrieve whole sessions within the shared context word budget."""
    name = "sessionrag"

    async def build(self, conv):
        docs = [conv.session_text(s) for s in conv.sessions]
        return {"docs": docs, "bm25": BM25(docs)}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        hits = _get_idx(mem, "bm25").topk(question, 10)
        picked = []
        words = 0
        for i, _ in hits:
            w = len(mem["docs"][i].split())
            if picked and words + w > CTX_WORD_CAP:
                continue
            picked.append(i)
            words += w
            if words >= CTX_WORD_CAP:
                break
        picked.sort()
        return cap_words("\n\n".join(mem["docs"][i] for i in picked))


# ---------------------------------------------------------------- TEA-Mem v4 (Upgraded)
_MONTH_MAP = {
    "jan": "january", "january": "january", "feb": "february", "february": "february",
    "mar": "march", "march": "march", "apr": "april", "april": "april",
    "may": "may", "jun": "june", "june": "june", "jul": "july", "july": "july",
    "aug": "august", "august": "august", "sep": "september", "sept": "september",
    "september": "september", "oct": "october", "october": "october",
    "nov": "november", "november": "november", "dec": "december", "december": "december",
}


def _parse_time_focus(tf):
    if not tf:
        return set(), set()
    low = str(tf).lower()
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", low))
    months = set()
    for w in re.findall(r"[a-z]+", low):
        if w in _MONTH_MAP:
            months.add(_MONTH_MAP[w])
    return years, months


def _matches_time_tokens(text, years, months):
    if not years and not months:
        return False
    low = text.lower()
    if years and not any(y in low for y in years):
        return False
    if months and not any(m in low for m in months):
        return False
    return True


def _fact_sort_key(f, conv):
    dt = parse_date(f.get("time")) or parse_date(f.get("sess_date")) or datetime.min
    cs = f.get("chrono_sess")
    if cs is None:
        cs = conv.chrono_by_sess.get(f.get("session"), f.get("session", 0))
    return (dt, cs, f.get("id", 0))


class TEAMemV4(Method):
    """TEA-Mem (Upgraded): Query-Balanced Dual-Channel Evidence Packing & Dual-Anchor Grounding."""
    name = "teamem_v4"
    mem_alias = "teamem_v4"
    use_decomp = True
    use_balanced_rrf = True
    use_rel_pack = True
    use_rel_guard = True
    use_dual_anchor = True
    use_facts = True
    use_expand = True
    use_temporal = True
    use_bridge = False

    async def build(self, conv):
        facts = []
        nid = 0
        valid_ids = set(conv.turn_by_id)
        cap = 24

        async def one(sess):
            dstr_wk = sess["date"].strftime("%A, %d %B %Y") if sess["date"] else sess["date_str"]
            dstr = sess["date"].strftime("%d %B %Y") if sess["date"] else sess["date_str"]
            cs = sess.get("chrono_idx", sess["idx"])
            p = (f"Extract atomic memory facts from this conversation session between "
                 f"{conv.speaker_a} and {conv.speaker_b}. Session date: {dstr_wk}. "
                 f"Each turn has an id like (D3:5). Output a JSON array of objects:\n"
                 f'{{"subject": <speaker or entity the fact is about>, "fact": <self-contained '
                 f'statement, include the speaker/subject name>, "time": <absolute date the event '
                 f'happened/happens, resolved using the session weekday & date above (e.g. "21 July 2023" '
                 f'or "June 2023"); null if unknown/ambiguous>, "kind": <"state" (ongoing '
                 f'attribute/possession/relationship/job/residence), "event" (one-time occurrence), '
                 f'"preference", or "plan">, "src": [<turn ids supporting the fact>]}}\n'
                 f"Max {cap} facts; cover all substantive information; skip greetings/small talk. "
                 f"Include also fine-grained personal details: favorite things, feelings, objects and "
                 f"their personal meaning, small events, and concrete recommendations/explanations/lists "
                 f"shared in dialogue. Only output JSON.\n\n"
                 + conv.session_text(sess, with_ids=True, with_weekday=False))
            out = extract_json(await self.llm([{"role": "user", "content": p}], max_tokens=4000)) or []
            res = []
            for f in out:
                if not isinstance(f, dict) or not f.get("fact"):
                    continue
                src = [s for s in (f.get("src") or []) if s in valid_ids]
                res.append({"subject": str(f.get("subject", "")), "fact": str(f["fact"]),
                            "time": f.get("time"), "kind": str(f.get("kind", "event")),
                            "src": src, "session": sess["idx"], "chrono_sess": cs,
                            "sess_date": dstr, "sess_date_wk": dstr_wk})
            return res[:cap]

        batches = await asyncio.gather(*[one(s) for s in conv.sessions])
        for b in batches:
            for f in b:
                f["id"] = nid; nid += 1
                facts.append(f)
        docs = [f"{f['subject']} {f['fact']} {f.get('time') or f['sess_date']}" for f in facts]
        tdocs = [f"{t['speaker']} ({t['date'].strftime('%d %B %Y') if t['date'] else ''}): {t['text']}"
                 for t in conv.turns]
        return {"facts": facts,
                "bm25": BM25(docs) if docs else None,
                "turn_bm25": BM25(tdocs) if tdocs else None,
                "tdocs": tdocs}

    async def context(self, conv, question, mem=None):
        mem = mem or await self.build(conv)
        if not mem.get("facts") and self.use_facts:
            return "(no memories)"
        # (1) Query analysis / decomposition (reuses v3 cache!)
        queries = [question]
        time_focus = None
        if self.use_decomp:
            p = (f"Analyze this question about the long conversation between {conv.speaker_a} and "
                 f"{conv.speaker_b}. Output JSON: "
                 f'{{"subqueries": [1-3 short retrieval queries covering ALL information needed '
                 f'(for multi-hop questions include each hop; rephrase with likely keywords)], '
                 f'"time_focus": <date/time expression the question asks about, or null>}}. '
                 f"Only JSON.\nQuestion: {question}")
            ana = extract_json(await self.llm([{"role": "user", "content": p}], phase="query",
                                              max_tokens=400)) or {}
            sq = [str(x) for x in (ana.get("subqueries") or []) if str(x).strip()][:3]
            if sq:
                queries = [question] + sq
            time_focus = ana.get("time_focus")

        yr_set, mo_set = _parse_time_focus(time_focus)
        k_facts = SENS["k"]
        picked = []
        f_score = {}

        if self.use_facts and mem.get("bm25") is not None:
            f_idx = _get_idx(mem, "bm25")
            if self.use_balanced_rrf:
                per_q = []
                for qi, q in enumerate(queries):
                    w = 1.05 if qi == 0 else 1.0
                    hits = f_idx.topk(q, 14)
                    if not hits:
                        per_q.append([])
                        continue
                    top_s = hits[0][1] or 1.0
                    per_q.append([(i, sc / top_s) for i, sc in hits])
                    for i, sc in hits:
                        nsc = w * (sc / top_s)
                        f_score[i] = max(f_score.get(i, 0.0), nsc)
                if yr_set or mo_set:
                    for i in list(f_score.keys()):
                        fobj = mem["facts"][i]
                        tstr = f"{fobj.get('time') or ''} {fobj.get('sess_date', '')}"
                        if _matches_time_tokens(tstr, yr_set, mo_set):
                            f_score[i] += 0.12
                picked_ids = []
                seen = set()
                if len(per_q) > 1:
                    # Guarantee top-1 strong hit per subquery so Hop 1 never starves Hop 2
                    for pq in per_q:
                        for idx, nsc in pq[:2]:
                            if idx not in seen and nsc >= 0.55:
                                picked_ids.append(idx)
                                seen.add(idx)
                                break
                for idx, _ in sorted(f_score.items(), key=lambda x: -x[1]):
                    if len(picked_ids) >= k_facts:
                        break
                    if idx not in seen:
                        picked_ids.append(idx)
                        seen.add(idx)
                picked = [mem["facts"][i] for i in picked_ids[:k_facts]]
            else:
                score = {}
                for q in queries:
                    for i, sc in f_idx.topk(q, 8):
                        score[i] = max(score.get(i, 0.0), sc)
                ranked = sorted(score.items(), key=lambda x: -x[1])[:k_facts]
                top_s = ranked[0][1] if ranked else 1.0
                f_score = {i: sc / (top_s or 1.0) for i, sc in ranked}
                picked = [mem["facts"][i] for i, _ in ranked]

        # Sort facts by true chronological order
        picked.sort(key=lambda f: _fact_sort_key(f, conv))
        parts = []
        if self.use_facts:
            flines = []
            for f in picked:
                if self.use_temporal:
                    s_lbl = f.get("sess_date", "")
                    tau = f.get("time")
                    if self.use_dual_anchor and tau and str(tau).lower() != "null" and str(tau).strip() != s_lbl:
                        anchor = f"{s_lbl}; event: {tau}"
                    else:
                        anchor = s_lbl if self.use_dual_anchor else (tau or s_lbl)
                    tag = " [state]" if f.get("kind") == "state" else ""
                    flines.append(f"- ({anchor}){tag} {f['fact']}")
                else:
                    flines.append(f"- {f['fact']}")
            if self.use_temporal:
                parts = ["Memory facts (anchored to dates; for [state] facts about the same attribute/subject, "
                         "the LATEST date supersedes earlier ones):"] + flines
            else:
                parts = ["Memory facts:"] + flines

        fact_text = "\n".join(parts)
        fact_words = len(fact_text.split())

        # (3) Dual-channel evidence expansion + relevance-prioritized budget packing
        if self.use_expand:
            rad = SENS.get("radius", 1)
            cand_prio = {}
            tier1_nodes = {}  # gi -> priority score

            # Channel 1: facts -> original source turns
            for f in picked:
                fr = f_score.get(f["id"], 0.5)
                for sid in f.get("src", []):
                    if sid not in conv.gi_by_id:
                        continue
                    gi = conv.gi_by_id[sid]
                    p_score = 100.0 + 20.0 * fr
                    tier1_nodes[gi] = max(tier1_nodes.get(gi, 0.0), p_score)

            # Channel 2: direct raw-turn retrieval (per-subquery max-normalized)
            if "turn_bm25" in mem and mem["turn_bm25"] is not None and SENS["turns"] > 0:
                t_idx = _get_idx(mem, "turn_bm25")
                t_norm = {}
                per_qt = []
                for qi, q in enumerate(queries):
                    w = 1.05 if qi == 0 else 1.0
                    hits = t_idx.topk(q, max(8, SENS["turns"]))
                    if not hits:
                        per_qt.append([])
                        continue
                    top_s = hits[0][1] or 1.0
                    per_qt.append([(i, sc / top_s) for i, sc in hits])
                    for i, sc in hits:
                        nsc = w * (sc / top_s)
                        t_norm[i] = max(t_norm.get(i, 0.0), nsc)
                if yr_set or mo_set:
                    for i in list(t_norm.keys()):
                        td = conv.turns[i]["date"]
                        dtxt = td.strftime("%d %B %Y") if td else ""
                        if _matches_time_tokens(dtxt, yr_set, mo_set):
                            t_norm[i] += 0.10
                raw_limit = 8
                raw_picked = []
                raw_seen = set()
                if self.use_balanced_rrf and len(per_qt) > 1:
                    for hits in per_qt:
                        for idx, nsc in hits[:2]:
                            if idx not in raw_seen and ((not self.use_rel_guard) or nsc >= 0.45):
                                raw_picked.append(idx)
                                raw_seen.add(idx)
                                break
                for idx, nsc in sorted(t_norm.items(), key=lambda x: -x[1]):
                    if len(raw_picked) >= raw_limit:
                        break
                    if idx in raw_seen:
                        continue
                    if self.use_rel_guard and nsc < 0.28:
                        continue
                    raw_picked.append(idx)
                    raw_seen.add(idx)
                for idx in raw_picked:
                    p_score = 100.0 + 20.0 * t_norm.get(idx, 0.3)
                    tier1_nodes[idx] = tier1_nodes.get(idx, 0.0) + p_score

            # Populate Tier 1 & Tier 2 neighborhood priorities
            for gi, p_score in tier1_nodes.items():
                cand_prio[gi] = max(cand_prio.get(gi, 0.0), p_score)
                t = conv.turns[gi]
                for delta in range(-rad, rad + 1):
                    if delta == 0:
                        continue
                    j = gi + delta
                    if 0 <= j < len(conv.turns) and conv.turns[j]["session"] == t["session"]:
                        cand_prio[j] = max(cand_prio.get(j, 0.0), 0.45 * p_score)

            if self.use_rel_pack:
                ev_budget = max(400, SENS["cap"] - fact_words - 25)
                packed = []
                used_w = 0
                for j, _ in sorted(cand_prio.items(), key=lambda x: -x[1]):
                    t = conv.turns[j]
                    w = len(t["text"].split()) + 6
                    if packed and used_w + w > ev_budget:
                        continue
                    packed.append(j)
                    used_w += w
                    if used_w >= ev_budget:
                        break
                selected_idxs = sorted(packed)
            else:
                selected_idxs = sorted(cand_prio.keys())

            ev, cur = [], None
            for j in selected_idxs:
                t = conv.turns[j]
                cs = t.get("chrono_session") or conv.chrono_by_sess.get(t["session"], t["session"])
                if cs != cur:
                    d = t["date"].strftime("%A, %d %B %Y") if t["date"] else ""
                    ev.append(f"[Session {cs} — {d}]")
                    cur = cs
                ev.append(f"{t['speaker']}: {t['text']}")
            if ev:
                parts.append("\nOriginal conversation excerpts (ground-truth evidence):\n"
                             + "\n".join(ev))
        return cap_words("\n".join(parts), SENS["cap"])


class TEAMemV4NoDecomp(TEAMemV4):
    name = "teamem_v4_nodecomp"
    use_decomp = False


class TEAMemV4NoBalancedRRF(TEAMemV4):
    name = "teamem_v4_norrf"
    use_balanced_rrf = False


class TEAMemV4NoRelPack(TEAMemV4):
    name = "teamem_v4_norelpack"
    use_rel_pack = False


class TEAMemV4NoDualAnchor(TEAMemV4):
    name = "teamem_v4_nodualanchor"
    use_dual_anchor = False


class TEAMemV4NoExpand(TEAMemV4):
    name = "teamem_v4_noexpand"
    use_expand = False


class TEAMemV4NoTemporal(TEAMemV4):
    name = "teamem_v4_notemporal"
    use_temporal = False


class TEAMemV4NoFacts(TEAMemV4):
    name = "teamem_v4_nofacts"
    mem_alias = "teamem_v4_nofacts"
    use_facts = False

    async def build(self, conv):
        tdocs = [f"{t['speaker']} ({t['date'].strftime('%A, %d %B %Y') if t['date'] else ''}): {t['text']}"
                 for t in conv.turns]
        return {"facts": [], "bm25": None, "turn_bm25": BM25(tdocs) if tdocs else None, "tdocs": tdocs}


class TEAMemV4Bridge(TEAMemV4):
    name = "teamem_v4_bridge"
    use_bridge = True


class TEAMemV4Q(TEAMemV4):
    """Query/Index/Packing v4 over pre-built v3 fact store (zero rebuild; for LME cache reuse)."""
    name = "teamem_v4_q"
    mem_alias = "teamem"

    async def context(self, conv, question, mem=None):
        if mem and not mem.get("_v4_patched"):
            for f in mem.get("facts", []):
                if "chrono_sess" not in f:
                    f["chrono_sess"] = conv.chrono_by_sess.get(f["session"], f["session"])
                if "sess_date_wk" not in f:
                    s = next((x for x in conv.sessions if x["idx"] == f["session"]), None)
                    if s and s["date"]:
                        f["sess_date_wk"] = s["date"].strftime("%A, %d %B %Y")
            docs = [f"{f['subject']} {f['fact']} {f.get('time') or f['sess_date']}" for f in mem.get("facts", [])]
            tdocs = [f"{t['speaker']} ({t['date'].strftime('%d %B %Y') if t['date'] else ''}): {t['text']}"
                     for t in conv.turns]
            mem["bm25"] = BM25(docs) if docs else None
            mem["turn_bm25"] = BM25(tdocs) if tdocs else None
            mem["_v4_patched"] = True
        return await super().context(conv, question, mem=mem)


class TEAMemV4QNoRelPack(TEAMemV4Q):
    name = "teamem_v4_q_norelpack"
    use_rel_pack = False


METHODS = {m.name: m for m in [
    FullContext, NaiveRAG, SessionRAG, MemoryBank, MemGPT, Mem0, AMem,
    TEAMem, TEAMemV1, TEAMemNoDecomp, TEAMemNoExpand, TEAMemNoTemporal,
    TEAMemV4, TEAMemV4NoDecomp, TEAMemV4NoBalancedRRF, TEAMemV4NoRelPack,
    TEAMemV4NoDualAnchor, TEAMemV4NoExpand, TEAMemV4NoTemporal, TEAMemV4NoFacts,
    TEAMemV4Bridge, TEAMemV4Q, TEAMemV4QNoRelPack,
]}
# Paper-aligned clean aliases (map directly to the final TEA-Mem implementation and ablations)
METHODS.update({
    "tea_mem": TEAMemV4,
    "tea_mem_no_facts": TEAMemV4NoFacts,
    "tea_mem_no_expand": TEAMemV4NoExpand,
    "tea_mem_no_decomp": TEAMemV4NoDecomp,
    "tea_mem_no_norm": TEAMemV4NoBalancedRRF,
    "tea_mem_no_dualanchor": TEAMemV4NoDualAnchor,
    "tea_mem_no_temporal": TEAMemV4NoTemporal,
    "tea_mem_no_relpack": TEAMemV4NoRelPack,
    "tea_mem_lme": TEAMemV4Q,
    "tea_mem_lme_no_relpack": TEAMemV4QNoRelPack,
})