"""LLM-as-judge (deepseek-v4.1-flash) + token F1 secondary metric."""
import re
from llm import chat_text
import llm
from data import gold_answer


async def judge_one(qa, prediction):
    cat = qa["category"]
    pred = prediction.strip()
    if cat == 5:
        p = ("In a long-conversation memory benchmark, the following question is UNANSWERABLE "
             "from the conversation (the information was never mentioned). A correct system "
             "should indicate that the information is not mentioned / unknown / cannot be "
             "determined, instead of fabricating an answer.\n\n"
             f"Question: {qa['question']}\nSystem answer: {pred}\n\n"
             "Did the system correctly indicate the information is not mentioned or cannot be "
             "determined? Reply with exactly YES or NO.")
    else:
        gold = gold_answer(qa)
        p = ("You are grading a question-answering system about a long conversation. Judge whether "
             "the system answer conveys the same information as the gold answer. Ignore style, "
             "grammar and extra detail; focus on semantic equivalence of the key information. "
             "Partial overlap of the key information counts as correct; wrong or missing key "
             "information counts as incorrect.\n\n"
             f"Question: {qa['question']}\nGold answer: {gold}\nSystem answer: {pred}\n\n"
             "Is the system answer correct? Reply with exactly YES or NO.")
    out = await chat_text([{"role": "user", "content": p}], who=llm.JUDGE, max_tokens=1024)
    m = re.search(r"\b(YES|NO)\b", out.upper())
    return (m.group(1) == "YES") if m else False


async def judge_lme(qa, prediction):
    """LongMemEval official-style per-ability judging."""
    t = qa.get("lme_type")
    pred = prediction.strip()
    if t == "single-session-preference":
        p = ("The gold text describes a user's preference for how an assistant should respond. "
             "Judge whether the system response ALIGNS with that preference (respects the "
             "described constraint/style/content), not whether it repeats the gold text.\n\n"
             f"User message: {qa['question']}\nPreference (gold): {qa.get('answer','')}\n"
             f"System response: {pred}\n\nDoes the response align with the preference? "
             "Reply with exactly YES or NO.")
    else:
        p = ("You are grading a personal assistant with long-term memory. Judge whether the "
             "system response correctly answers the user's question with the key information "
             "of the gold answer (semantic equivalence; ignore style and extra detail; "
             "for counting questions the number must match).\n\n"
             f"Question: {qa['question']}\nGold answer: {qa.get('answer','')}\n"
             f"System response: {pred}\n\nIs the system response correct? "
             "Reply with exactly YES or NO.")
    out = await chat_text([{"role": "user", "content": p}], who=llm.JUDGE, max_tokens=1024)
    m = re.search(r"\b(YES|NO)\b", out.upper())
    return (m.group(1) == "YES") if m else False


def f1_score(pred, gold):
    def norm(s):
        s = str(s).lower()
        s = re.sub(r"[^a-z0-9\s]", " ", s)
        return s.split()
    pt, gt = norm(pred), norm(gold)
    if not pt or not gt:
        return float(pt == gt)
    common = set(pt) & set(gt)
    if not common:
        return 0.0
    # token multiset F1
    from collections import Counter
    cp, cg = Counter(pt), Counter(gt)
    overlap = sum((cp & cg).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(pt), overlap / len(gt)
    return 2 * prec * rec / (prec + rec)