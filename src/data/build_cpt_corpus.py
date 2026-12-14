"""Phase 1.1-1.2 - Build the Urdu CPT corpus from the Assignment 1 raw sources.

Raw inputs (Assignment1LLM/data/raw/): news_express.jsonl (self-scraped, Oct 2026), wikipedia_ur.jsonl
(2023-11-01 dump), cc100_ur.txt (2018 crawl). The scraper kept headline + paragraphs, not HTML, so
extraction itself cannot be re-run; everything after extraction is redone here.

Pipeline (every stage logs bytes/docs removed and keeps 20 random rejected samples for inspection):
  1  url_strip      URLs and e-mail addresses removed
  2  normalize      Assignment 1 normalize() (NFC, yeh/kaf/heh, digits, invisible chars, ZWNJ policy)
  3  script_filter  drop lines with < 50% Arabic-script letters, and short structural lines (< 10 words
                    with no closing punctuation: wiki headings, category lists, menus; a news headline
                    is kept); drop docs < MIN_WORDS words
  4  lang_id        fastText lid.176 on the whole doc: keep only label 'ur' with p >= LID_MIN
                    (rejects Punjabi-Shahmukhi, Persian, Arabic, Sindhi, Pashto ...)
  5  quality        Gopher-style heuristics adapted to Urdu (see quality_reason)
  6  exact_dedup    hash of the cleaned document
  7  boilerplate    lines that occur in >= BOILER_MIN docs are removed everywhere (2nd pass)
  8  near_dedup     MinHash (5-word shingles, 120 permutations) + LSH (12 bands x 10 rows,
                    threshold ~0.78), candidates confirmed with estimated Jaccard >= NEAR_DUP_J

Splits:
  heldout_news  the newest HELDOUT_NEWS stories by Express story id. Published after Qwen2.5's release
                (Sept 2024), never in CPT training. Training docs that near-duplicate a held-out doc are
                removed (counted as near_dup_of_heldout), so this is a clean "unseen" set.
  val / test    1% / 1% random in-distribution documents (seed 42), for loss curves / final BPB.
  train         the rest.

Usage:
  python src/data/build_cpt_corpus.py                 # full run (~1 h on an M2)
  python src/data/build_cpt_corpus.py --limit 3000    # quick test: first 3,000 docs per source
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import zlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from normalize import normalize  # noqa: E402

RAW = os.path.join(ROOT, "..", "Assignment", "Assignment1LLM", "data", "raw")
OUT = os.path.join(ROOT, "data", "processed", "urdu")
INTERIM = os.path.join(ROOT, "data", "interim", "stage6.jsonl")
STATS_DIR = os.path.join(ROOT, "results", "phase1")
LID_MODEL = os.path.join(ROOT, "models", "lid.176.bin")

SEED = 42
MIN_WORDS = 30
SHORT_LINE_WORDS = 10
MIN_URDU_RATIO = 0.5
LID_MIN = 0.50
BOILER_MIN = 20
HELDOUT_NEWS = 1000
NUM_PERM, BANDS, ROWS = 120, 12, 10
NEAR_DUP_J = 0.80
SHINGLE = 5
SAMPLES_PER_STAGE = 20

URL_RE = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\w+")
LETTER_RE = re.compile(r"[^\W\d_]")
ARABIC_LETTER_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
STORY_RE = re.compile(r"/story/(\d+)")
BULLET_RE = re.compile(r"^\s*[-•*●▪◦·]")
PUNCT_OR_DIGIT_RE = re.compile(r"[\d\W_]", re.UNICODE)
SENT_END = ("۔", "؟", "!", ".", "?", "؛", ":", "\"", "”", "'", ")")


def blen(s):
    return len(s.encode("utf-8"))


# ------------------------------------------------------------------ readers
def read_news(limit):
    with open(os.path.join(RAW, "news_express.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            d = json.loads(line)
            m = STORY_RE.search(d["url"])
            yield {"id": f"news-{m.group(1) if m else i}", "story_id": int(m.group(1)) if m else -1,
                   "text": d["title"] + "\n" + d["text"]}


def read_wikipedia(limit):
    with open(os.path.join(RAW, "wikipedia_ur.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            d = json.loads(line)
            yield {"id": f"wiki-{i}", "text": d["text"]}


def read_cc100(limit, cap_mb):
    buf, n, read_bytes = [], 0, 0
    with open(os.path.join(RAW, "cc100_ur.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                buf.append(line)
                continue
            if not buf:
                continue
            text = "".join(buf)
            buf = []
            read_bytes += blen(text)
            yield {"id": f"cc100-{n}", "text": text}
            n += 1
            if (limit and n >= limit) or read_bytes >= cap_mb * 1e6:
                return


# ------------------------------------------------------------------ helpers
class Stage:
    """Counts what a stage removes and keeps a reservoir sample of rejected docs."""

    def __init__(self, rng):
        self.rng = rng
        self.c = defaultdict(Counter)        # c[source][key]
        self.samples = defaultdict(list)     # samples[stage] = [...]
        self.seen = Counter()

    def reject(self, stage, src, doc_id, text, reason=""):
        self.c[src][f"rejected_{stage}_docs"] += 1
        self.c[src][f"rejected_{stage}_bytes"] += blen(text)
        self.seen[stage] += 1
        item = {"stage": stage, "src": src, "id": doc_id, "reason": reason, "text": text[:600]}
        k = self.seen[stage]
        if len(self.samples[stage]) < SAMPLES_PER_STAGE:
            self.samples[stage].append(item)
        else:
            j = self.rng.randrange(k)
            if j < SAMPLES_PER_STAGE:
                self.samples[stage][j] = item


def is_urdu_line(line):
    letters = LETTER_RE.findall(line)
    if not letters:
        return False
    return sum(1 for ch in letters if ARABIC_LETTER_RE.match(ch)) / len(letters) >= MIN_URDU_RATIO


def quality_reason(text):
    """Gopher/C4-style rules, thresholds loosened for Urdu (shorter words, ۔ as full stop).
    Returns '' if the doc passes, else the first failed rule."""
    words = text.split()
    n = len(words)
    mean_len = sum(len(w) for w in words) / n
    if not 2.0 <= mean_len <= 10.0:
        return f"mean_word_len={mean_len:.1f}"
    nonletter = len(PUNCT_OR_DIGIT_RE.findall(text.replace(" ", "").replace("\n", ""))) / max(1, len(text))
    if nonletter > 0.30:
        return f"digit_punct_ratio={nonletter:.2f}"
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) >= 3:
        bullets = sum(1 for l in lines if BULLET_RE.match(l)) / len(lines)
        if bullets > 0.9:
            return f"bullet_lines={bullets:.2f}"
        dup_lines = 1 - len(set(lines)) / len(lines)
        if dup_lines > 0.30:
            return f"dup_line_frac={dup_lines:.2f}"
    # character-weighted: little of the text sits in punctuated sentences (lists, tables, link dumps)
    ends = sum(len(l) for l in lines if l.rstrip().endswith(SENT_END)) / max(1, sum(len(l) for l in lines))
    if ends < 0.20:
        return f"sentence_end_char_frac={ends:.2f}"
    # repetition: share of characters covered by the most frequent word trigram (Gopher). Only on
    # docs of >= 100 words: in a 35-word doc one phrase used twice already reaches 0.2.
    if n >= 100:
        tri = Counter(tuple(words[i:i + 3]) for i in range(n - 2))
        (top, cnt), = tri.most_common(1)
        share = cnt * sum(len(w) for w in top) / max(1, sum(len(w) for w in words))
        if cnt >= 3 and share > 0.18:
            return f"top_trigram_share={share:.2f}"
    return ""


_rng_perm = np.random.RandomState(SEED)
PERM_A = _rng_perm.randint(1, 2**63 - 1, size=(NUM_PERM, 1), dtype=np.int64).astype(np.uint64) | np.uint64(1)
PERM_B = _rng_perm.randint(0, 2**63 - 1, size=(NUM_PERM, 1), dtype=np.int64).astype(np.uint64)


def minhash(text):
    words = text.split()
    if len(words) < SHINGLE:
        sh = [" ".join(words)]
    else:
        sh = {" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}
    x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in sh), dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = (PERM_A * x + PERM_B) >> np.uint64(32)          # multiply-shift universal hashing
    return h.min(axis=1).astype(np.uint32)


class LSH:
    def __init__(self):
        self.tables = [dict() for _ in range(BANDS)]
        self.sigs = []

    def query_insert(self, sig, insert=True):
        """Return the index of a confirmed near-duplicate already in the index, else None."""
        keys = [sig[b * ROWS:(b + 1) * ROWS].tobytes() for b in range(BANDS)]
        cands = {self.tables[b][k] for b, k in enumerate(keys) if k in self.tables[b]}
        for c in cands:
            if float(np.mean(self.sigs[c] == sig)) >= NEAR_DUP_J:
                return c
        if insert:
            idx = len(self.sigs)
            self.sigs.append(sig)
            for b, k in enumerate(keys):
                self.tables[b].setdefault(k, idx)
        return None


# ------------------------------------------------------------------ pass 1: stages 1-6
def pass1(args, st, lid):
    seen = set()
    line_docs = Counter()
    os.makedirs(os.path.dirname(INTERIM), exist_ok=True)
    sources = [("news_express", read_news(args.limit)),
               ("wikipedia", read_wikipedia(args.limit)),
               ("cc100", read_cc100(args.limit, args.cc_cap_mb))]
    with open(INTERIM, "w", encoding="utf-8") as out:
        for src, reader in sources:
            t0 = time.time()
            c = st.c[src]
            for d in reader:
                raw = d["text"]
                c["raw_docs"] += 1
                c["raw_bytes"] += blen(raw)
                text = URL_RE.sub("", raw)
                c["rejected_url_strip_bytes"] += blen(raw) - blen(text)
                before = text
                text = normalize(text)
                c["rejected_normalize_bytes"] += blen(before) - blen(text)
                before = text
                lines = text.split("\n")
                text = "\n".join(l for i, l in enumerate(lines) if is_urdu_line(l) and (
                    len(l.split()) >= SHORT_LINE_WORDS or l.rstrip().endswith(SENT_END)
                    or (i == 0 and src == "news_express")))
                c["rejected_script_lines_bytes"] += blen(before) - blen(text)
                if len(text.split()) < MIN_WORDS:
                    st.reject("script_filter_short", src, d["id"], before or raw, "too short after line filter")
                    continue
                label, prob = lid.predict(text.replace("\n", " "), k=1)
                lab, p = label[0].replace("__label__", ""), float(prob[0])
                if lab != "ur" or p < LID_MIN:
                    st.reject("lang_id", src, d["id"], text, f"{lab}:{p:.2f}")
                    continue
                q = quality_reason(text)
                if q:
                    st.reject("quality", src, d["id"], text, q)
                    c["quality_rule_" + q.split("=")[0]] += 1
                    continue
                h = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                if h in seen:
                    st.reject("exact_dedup", src, d["id"], text)
                    continue
                seen.add(h)
                for l in set(text.split("\n")):
                    line_docs[hashlib.blake2b(l.encode("utf-8"), digest_size=8).digest()] += 1
                d.update(src=src, text=text, lid_p=round(p, 3))
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
                c["after_pass1_docs"] += 1
                c["after_pass1_bytes"] += blen(text)
            print(f"[pass1] {src}: {dict(c)}  ({time.time() - t0:.0f}s)", flush=True)
    boiler = {k for k, v in line_docs.items() if v >= BOILER_MIN}
    del line_docs
    print(f"[pass1] {len(boiler)} boilerplate lines (in >= {BOILER_MIN} docs)", flush=True)
    return boiler


# ------------------------------------------------------------------ pass 2: stages 7-8 + split
def pass2(st, boiler):
    docs = []
    with open(INTERIM, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lines = d["text"].split("\n")
            kept = [l for l in lines if hashlib.blake2b(l.encode("utf-8"), digest_size=8).digest() not in boiler]
            text = "\n".join(kept)
            st.c[d["src"]]["rejected_boilerplate_lines_bytes"] += blen(d["text"]) - blen(text)
            if len(text.split()) < MIN_WORDS:
                st.reject("boilerplate_short", d["src"], d["id"], d["text"], "too short after boilerplate removal")
                continue
            d["text"] = text
            docs.append(d)
    print(f"[pass2] {len(docs)} docs after boilerplate", flush=True)

    # held-out = newest stories by id; insert them into the LSH index first
    news = sorted((d for d in docs if d["src"] == "news_express"), key=lambda d: -d["story_id"])
    heldout_ids = {d["id"] for d in news[:HELDOUT_NEWS]}
    heldout = [d for d in docs if d["id"] in heldout_ids]
    rest = [d for d in docs if d["id"] not in heldout_ids]
    lsh = LSH()
    kept_heldout = []
    for d in heldout:
        if lsh.query_insert(minhash(d["text"])) is not None:
            st.reject("near_dedup", d["src"], d["id"], d["text"], "within held-out")
            continue
        kept_heldout.append(d)
    n_held = len(lsh.sigs)
    t0 = time.time()
    kept = []
    for i, d in enumerate(rest):
        hit = lsh.query_insert(minhash(d["text"]))
        if hit is not None:
            stage = "near_dup_of_heldout" if hit < n_held else "near_dedup"
            st.reject(stage, d["src"], d["id"], d["text"])
            continue
        kept.append(d)
        if i and i % 50000 == 0:
            print(f"[pass2] near-dedup {i}/{len(rest)} ({time.time() - t0:.0f}s)", flush=True)

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": [], "heldout_news": kept_heldout}
    for d in kept:
        r = rng.random()
        splits["train" if r < 0.98 else ("val" if r < 0.99 else "test")].append(d)
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="docs per source (0 = all), for testing")
    ap.add_argument("--cc-cap-mb", type=float, default=330, help="raw CC-100 MB to read (A1 used ~300 cleaned)")
    args = ap.parse_args()
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    lid = fasttext.load_model(LID_MODEL)
    st = Stage(random.Random(SEED))
    t0 = time.time()
    boiler = pass1(args, st, lid)
    splits = pass2(st, boiler)

    out_dir = OUT if not args.limit else OUT + "_test"
    os.makedirs(out_dir, exist_ok=True)
    split_stats = {}
    for name, ds in splits.items():
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for d in ds:
                f.write(json.dumps({"id": d["id"], "src": d["src"], "text": d["text"]}, ensure_ascii=False) + "\n")
        by_src = Counter(d["src"] for d in ds)
        split_stats[name] = {"docs": len(ds), "bytes": sum(blen(d["text"]) for d in ds),
                             "words": sum(len(d["text"].split()) for d in ds), "docs_by_src": dict(by_src)}
    os.remove(INTERIM)

    sfx = "_test" if args.limit else ""
    os.makedirs(STATS_DIR, exist_ok=True)
    stats = {"settings": {k: globals()[k] for k in ("SEED", "MIN_WORDS", "MIN_URDU_RATIO", "LID_MIN", "BOILER_MIN",
                                                      "HELDOUT_NEWS", "NUM_PERM", "BANDS", "ROWS", "NEAR_DUP_J",
                                                      "SHINGLE")} | {"limit": args.limit, "cc_cap_mb": args.cc_cap_mb},
             "by_source": {k: dict(v) for k, v in st.c.items()},
             "rejected_docs_by_stage": dict(st.seen), "splits": split_stats,
             "boilerplate_lines": len(boiler), "wall_seconds": round(time.time() - t0)}
    with open(os.path.join(STATS_DIR, f"corpus_stats{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    with open(os.path.join(STATS_DIR, f"rejected_samples{sfx}.jsonl"), "w", encoding="utf-8") as f:
        for stage, items in st.samples.items():
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({"rejected_docs_by_stage": stats["rejected_docs_by_stage"], "splits": split_stats},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
