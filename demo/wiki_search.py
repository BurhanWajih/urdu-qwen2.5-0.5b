"""Small BM25 search over Urdu Wikipedia for the demo: finds a passage that answers a factual question, so the model can answer from it.

Build once:  python demo/wiki_search.py --build      (reads Urdu Wikipedia from the Hugging Face Hub and writes demo/wiki_index/, about 350 MB)
Try it:      python demo/wiki_search.py "کے ٹو کی بلندی کتنی ہے؟"
"""
import argparse
import os
import re
import sys
import zlib
from array import array
from collections import Counter

import numpy as np
from scipy import sparse

ROOT = os.environ.get("PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "data"))
from normalize import normalize  # noqa: E402

INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_index")
STOP = set("""کیا ہے ہیں تھا تھے تھی تھیں کا کی کے کو سے میں پر نے اور یا کہ یہ وہ اس ان جو جس جن کون کونسا کونسی کونسے کون سا سی سے کہاں کب کیوں کیسے کیسا کیسی کتنا کتنی کتنے
ہوتا ہوتی ہوتے ہوا ہوئی ہوئے ہو گا گی گے کر کرنا کرتا کرتے کرتی کریں بتائیں بتائیے بتاؤ بارے بھی ہی تو ایک لیے تک ساتھ والا والی والے گیا گئی گئے رہا رہی رہے جاتا جاتی جاتے اپنے اپنی اپنا مجھے میرے آپ ہم نام""".split())
K1, B, NT = 1.2, 0.6, 1 << 22
PAIR, PRIOR, LATER, FLOOR, TITLE = 0.6, 2.0, 4.0, 0.5, 0.5      # weight of word pairs, of article length, penalty for later parts of an article, what is left of the score without any matching word, weight of a title match


def terms(s, pairs=10 ** 6):
    """Hashed search terms: content words, plus neighbouring word pairs with their small words ("کے ٹو", "تاج محل") from the first `pairs` words."""
    raw = re.sub(r"[^\w\s]|_", " ", normalize(s)).split()
    h = lambda t: zlib.crc32(t.encode("utf-8")) % NT
    one = [h(w) for w in raw if w not in STOP and len(w) > 1]
    r = raw[:pairs]
    two = [h(a + "_" + b) for a, b in zip(r, r[1:]) if not (a in STOP and b in STOP)]
    return one, two


def passages(text, lo=60, hi=170):
    """Cut a long article at sentence ends into pieces of up to `hi` words; at most four pieces, because the start carries the main facts."""
    out, cur, n = [], [], 0
    for s in re.split(r"(?<=[۔؟!])\s+|\n+", text):
        k = len(s.split())
        if n + k > hi and n >= lo:
            out.append(" ".join(cur))
            cur, n = [], 0
            if len(out) == 4:
                return out
        cur.append(s)
        n += k
    if n >= 15:
        out.append(" ".join(" ".join(cur).split()[:hi + 60]))
    return out


def build():
    """Streams the articles: passages go straight to disk and the counts into compact arrays, so this needs well under 1 GB of memory."""
    from datasets import load_dataset
    os.makedirs(INDEX, exist_ok=True)
    rows, cols, vals, lens, off, size, part, art, titles = array("i"), array("i"), array("f"), array("f"), array("q", [0]), array("f"), array("b"), array("i"), []
    with open(os.path.join(INDEX, "passages.txt"), "wb") as f:
        for d in load_dataset("wikimedia/wikipedia", "20231101.ur", split="train", streaming=True):
            text, title = normalize(d["text"]), re.sub(r"\s*\(.*?\)", "", normalize(d["title"])).strip()
            n_words = len(text.split())
            if n_words < 25:
                continue
            t1, t2 = terms(title)
            titles.append(title)
            for k, p in enumerate(passages(text)):
                b, (one, two), i = p.encode("utf-8"), terms(p, 60), len(lens)
                f.write(b)
                off.append(off[-1] + len(b))
                c = Counter(one)
                c.update(two)
                for w in t1 + t2:                        # every passage carries the title of its article
                    c[w] += 2
                lens.append(len(one))
                size.append(n_words)
                part.append(k)
                art.append(len(titles) - 1)
                for w, n in c.items():
                    rows.append(i); cols.append(w); vals.append(n)
    rows, cols, vals, lens = (np.frombuffer(a, dtype=t) for a, t in ((rows, np.int32), (cols, np.int32), (vals, np.float32), (lens, np.float32)))
    n, df = len(lens), np.bincount(cols, minlength=NT)
    idf = np.log(1 + (n - df + .5) / (df + .5)).astype(np.float32)
    w = (idf[cols] * vals * (K1 + 1) / (vals + K1 * (1 - B + B * lens[rows] / lens.mean()))).astype(np.float32)
    sparse.save_npz(os.path.join(INDEX, "bm25.npz"), sparse.csc_matrix((w, (rows, cols)), shape=(n, NT)), compressed=False)
    np.savez(os.path.join(INDEX, "meta.npz"), idf=idf, off=np.frombuffer(off, dtype=np.int64), size=np.frombuffer(size, dtype=np.float32), part=np.frombuffer(part, dtype=np.int8), art=np.frombuffer(art, dtype=np.int32))
    with open(os.path.join(INDEX, "titles.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(titles))
    print(f"{n} passages from {len(titles)} articles, {len(w)} entries")


class WikiSearch:
    def __init__(self, path=INDEX):
        self.m = sparse.load_npz(os.path.join(path, "bm25.npz"))
        z = np.load(os.path.join(path, "meta.npz"))
        self.idf, self.off, self.part, self.art, self.size = z["idf"], z["off"], z["part"], z["art"], z["size"]
        self.titles = open(os.path.join(path, "titles.txt"), encoding="utf-8").read().split("\n")
        self.txt = os.path.join(path, "passages.txt")

    def text(self, i):
        with open(self.txt, "rb") as f:
            f.seek(self.off[i])
            return f.read(int(self.off[i + 1] - self.off[i])).decode("utf-8")

    def search(self, q, k=3):
        """-> [(score, share of the question's content words found in the passage, weighted by rarity, passage)]"""
        one, two = (list(dict.fromkeys(x)) for x in terms(q))
        if not one:
            return []
        s = np.asarray(self.m[:, one].sum(1)).ravel()
        if two:
            s += PAIR * np.asarray(self.m[:, two].sum(1)).ravel()
        s = np.where(s > 0, s + np.log(np.minimum(self.size, 6000) / 25) * PRIOR - (self.part > 0) * LATER, 0)      # long articles are about well-known subjects
        top = np.argpartition(-s, min(200, len(s) - 1))[:200]
        w = self.idf[one]
        cov = (self.m[:, one].tocsr()[top] > 0) @ w / w.sum()
        score = s[top] * (FLOOR + (1 - FLOOR) * cov)
        for j, i in enumerate(top):                      # a title made only of words of the question is probably its subject
            t = terms(self.titles[self.art[i]])[0]
            hit = [x for x in t if x in one]
            if hit:
                score[j] += TITLE * self.idf[hit].sum() * self.idf[hit].sum() / self.idf[t].sum()
        return [(float(score[j]), float(cov[j]), self.text(top[j])) for j in np.argsort(-score)[:k]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.question:
        w = WikiSearch()
        for q in a.question:
            print("==", q)
            for s, c, p in w.search(q):
                print(f"{s:.1f} {c:.2f} | {p[:300]}")
