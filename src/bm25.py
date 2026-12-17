"""Pure-Python Okapi BM25 lexical retriever shared identically across all methods.

Using an identical lexical retriever across all baselines isolates differences due
purely to memory organization and context construction rather than embedder choice.
"""
import math, re
from collections import Counter

STOP = set("a an the is are was were be been being am do does did done have has had having i me my we our you your he she it its they them their this that these those of in on at to for with about as by from and or but if then so than too very can will just not no yes what when where who whom which how why all any both each few more most other some such only own same s t don should now".split())


def tok(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.toks = [tok(d) for d in docs]
        self.N = len(docs)
        self.len = [len(t) for t in self.toks]
        self.avg = sum(self.len) / max(1, self.N)
        self.tf = [Counter(t) for t in self.toks]
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = tok(query)
        s = [0.0] * self.N
        for w in q:
            if w not in self.idf:
                continue
            idf = self.idf[w]
            for i, tf in enumerate(self.tf):
                f = tf.get(w, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

    def topk(self, query, k):
        s = self.scores(query)
        idx = sorted(range(self.N), key=lambda i: -s[i])[:k]
        return [(i, s[i]) for i in idx if s[i] > 0]