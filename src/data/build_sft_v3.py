"""SFT set v3 for the final model (docs/decisions.md D18): Urdu written by a strong open teacher instead of machine translation.

Teacher: Gemma 4 26B-A4B (Apache 2.0), run on Kaggle GPUs by src/data/teacher_gen.py. It wrote Urdu chat questions and answers,
facts (from its own knowledge and from Urdu Wikipedia articles of our corpus), summaries, translations and short conversations.
Kept from earlier versions: XL-Sum train summaries, the seed set, part of the translation pairs, and SmolTalk for English.
New: sentence pairs translated by people (data/human_pairs.jsonl from src/data/human_pairs.py).
Dropped: the machine-translated Alpaca answers (long, sometimes wrong), urdu-instruct and Aya.

Every row must pass: script check (Urdu answers in Urdu script, no stray scripts), length limits, no repeated phrases, complete
ending. Rows that overlap a test set are removed: the v1 rules, any 13-gram shared with FLORES, Belebele or XL-Sum test, and any
prompt that is close to one of the 64 judge prompts.

Usage: python src/data/build_sft_v3.py --gen <dir with the teacher's jsonl files>

SFT set v4 (docs/decisions.md D19) is built by the same script with: --core-copies 1 --human-trans 100000 --more-magpie 3000 --more-everyday 260
--more-summarize 1500 --fix-summarize --more-xlsum 3000 --dev data/dev_prompts.jsonl data/dev_prompts_en.jsonl --out data/sft_v4
(facts once instead of three times, all human translation pairs, more English chat and summaries, more XL-Sum, and the summary instruction put back).
"""
import argparse, glob, json, os, random, re, sys
from collections import Counter
from difflib import SequenceMatcher
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from build_sft_data import ROOT, SEED, eval_overlap, norm_key, single   # noqa: E402
from build_sft_v2 import EN_UR, UR_EN                                   # noqa: E402
from normalize import normalize                                         # noqa: E402

ARAB, LATIN = re.compile(r"[\u0600-\u06FF\u0750-\u077F]"), re.compile(r"[A-Za-z]")
OTHER = re.compile(r"[\u0400-\u04FF\u0900-\u0DFF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\uFFFD\U0001F000-\U0001FAFF\u2600-\u27BF]")
MARK = re.compile(r"\*\*|^#+\s|`", re.M)
ENDS = tuple("۔؟!.:؛\"”’')]…") + tuple("0123456789")
# a question that starts with one of these has lost its first word (a number), and these answers only ask the user for something missing
LOST = set("کے کی کا سے کو پر نے تک والے والی فیصد روپے سال ہزار لاکھ کروڑ کلو گرام کلومیٹر میٹر سینٹی لیٹر فٹ انچ گھنٹے گھنٹوں منٹ دن دنوں ماہ مہینے افراد لوگوں بچوں ویں جماعت اور یا".split())
ASKS = re.compile("ذکر نہیں کیا|واضح نہیں کیا|نہیں بتایا کہ|نہیں بتائی|فراہم نہیں کی|نہیں دی گئی|سوال نامکمل|پیغام نامکمل|جملہ نامکمل|آپ کا سوال مکمل نہیں|مکمل سوال")
PROSE = 200                                             # longest teacher answer kept, in words

# open-book question answering: the same wording is used by the demo when it looks something up
RC = ["درج ذیل معلومات کی مدد سے سوال کا جواب دیں۔\n\nمعلومات: {p}\n\nسوال: {q}",
      "معلومات: {p}\n\nاوپر دی گئی معلومات کی بنیاد پر جواب دیں: {q}",
      "یہ متن پڑھیں اور سوال کا جواب دیں۔\n\n{p}\n\nسوال: {q}"]
UNKNOWN = ["دی گئی معلومات میں اس سوال کا جواب موجود نہیں ہے۔", "اس متن میں اس بارے میں کوئی معلومات نہیں دی گئی۔"]
WHO_UR = ["تم کون ہو؟", "آپ کون ہیں؟", "آپ کا نام کیا ہے؟", "تمہارا نام کیا ہے؟", "اپنا تعارف کروائیں۔", "تمہیں کس نے بنایا ہے؟", "آپ کو کس نے بنایا؟", "آپ کیا کر سکتے ہیں؟",
          "تم میری کیا مدد کر سکتے ہو؟", "کیا آپ انسان ہیں؟", "کیا تم روبوٹ ہو؟", "آپ کون سی زبانیں جانتے ہیں؟", "سلام", "السلام علیکم", "ہیلو", "آپ کیسے ہیں؟", "شکریہ", "خدا حافظ"]
ANS_UR = {"who": ["میں اردو اور انگریزی کا ایک چھوٹا اے آئی اسسٹنٹ ہوں۔ مجھے ایک یونیورسٹی پروجیکٹ میں طلبہ نے Qwen2.5 ماڈل کو اردو سکھا کر بنایا ہے۔ میں سوالوں کے جواب، خلاصہ، ترجمہ اور تحریر میں مدد کر سکتا ہوں۔",
                  "میں ایک اے آئی اسسٹنٹ ہوں جو اردو اور انگریزی میں بات کر سکتا ہے۔ مجھے طلبہ نے اپنے یونیورسٹی پروجیکٹ کے لیے تیار کیا ہے۔"],
          "can": ["میں اردو اور انگریزی میں سوالوں کے جواب دے سکتا ہوں، متن کا خلاصہ کر سکتا ہوں، دونوں زبانوں میں ترجمہ کر سکتا ہوں اور خط، درخواست یا پیغام لکھنے میں مدد کر سکتا ہوں۔ میں ایک چھوٹا ماڈل ہوں، اس لیے اہم معلومات کی تصدیق ضرور کر لیں۔"],
          "human": ["نہیں، میں انسان نہیں بلکہ ایک اے آئی اسسٹنٹ ہوں۔ میں اردو اور انگریزی میں آپ کی مدد کر سکتا ہوں۔"],
          "lang": ["میں اردو اور انگریزی میں بات کر سکتا ہوں اور دونوں زبانوں کے درمیان ترجمہ بھی کر سکتا ہوں۔"],
          "hi": ["وعلیکم السلام! میں آپ کی کیا مدد کر سکتا ہوں؟"], "hello": ["السلام علیکم! بتائیں، میں آپ کی کیا مدد کر سکتا ہوں؟"],
          "how": ["میں ٹھیک ہوں، شکریہ! بتائیں، میں آپ کی کیا مدد کر سکتا ہوں؟"], "thanks": ["خوش رہیں! اگر کوئی اور سوال ہو تو ضرور پوچھیں۔"], "bye": ["خدا حافظ! اپنا خیال رکھیں۔"]}
WHO_KEY = dict(zip(WHO_UR, ["who"] * 7 + ["can", "can", "human", "human", "lang", "hi", "hi", "hello", "how", "thanks", "bye"]))
WHO_EN = [("Who are you?", "I am a small AI assistant that speaks Urdu and English. Students built me for a university project by teaching Urdu to the Qwen2.5 model."),
          ("What can you do?", "I can answer questions, summarise text, translate between Urdu and English, and help you write letters or messages. I am a small model, so please check important facts."),
          ("Who made you?", "Students made me for a university project, starting from the open Qwen2.5 model."), ("Are you a human?", "No, I am an AI assistant. I can help you in Urdu and English.")]


def clean(s):
    s = normalize(s.replace("**", ""))
    s = re.sub(r"(?m)^\s*[-•*]\s+", "• ", s)
    return re.sub(r"\s+([،۔؟؛])", r"\1", s)


def urdu_share(s):
    a, l = len(ARAB.findall(s)), len(LATIN.findall(s))
    return a / max(1, a + l)


def bad_text(s, lo=1, hi=PROSE):
    """Reason to reject an Urdu answer, or ''."""
    w = s.split()
    if not lo <= len(w) <= hi: return "length"
    if OTHER.search(s): return "script"
    if MARK.search(s): return "markup"
    if urdu_share(s) < .9: return "not_urdu"
    if not s.rstrip().endswith(ENDS) and len(w) > 12 and "\n" not in s: return "cut_off"
    if len(w) >= 24:
        tri = Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
        if tri.most_common(1)[0][1] >= 4: return "repeats"
    return ""


def pair_ok(en, ur):
    return (12 <= len(en) <= 400 and .45 <= len(ur) / len(en) <= 1.7 and not OTHER.search(ur + en) and urdu_share(ur) >= .9 and urdu_share(en) <= .05
            and re.findall(r"\d+", en.replace(",", "")) == re.findall(r"\d+", ur.replace(",", "")))


def words(s):
    return {x for x in re.sub(r"[^\w\s]", " ", normalize(s)).split() if len(x) > 1}


def searched(core, rng, drop):
    """What the demo does, as training data: the teacher's fact questions with a passage found by demo/wiki_search.py. If the passage states the teacher's
    answer, that answer (first sentence) is the target; if the passage does not contain it, the target says so. Unclear cases are left out: other spellings
    of an answer word, or numbers that could be the answer in another unit or a correction of the teacher."""
    sys.path.insert(0, os.path.join(ROOT, "demo"))
    from wiki_search import STOP, WikiSearch
    wiki, yes, no = WikiSearch(), [], []
    digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"); num = lambda t: set(re.findall(r"\d+", t.translate(digits).replace(",", "")))
    alike = lambda w, pw: any(x[0] == w[0] and abs(len(x) - len(w)) <= 2 and SequenceMatcher(None, w, x).ratio() >= .75 for x in pw)
    for r in core:
        q, a = clean(r["q"]), re.split(r"(?<=[۔؟!])\s+", clean(r["a"]))[0]
        new = {w for w in words(a) - words(q) if w not in STOP and not w.isdigit()}; nums = num(a) - num(q)
        if bad_text(a, 3, 60) or not (new or nums) or len(q.split()) > 25: continue
        for rank, (_, cover, p) in enumerate(wiki.search(q, 3)):
            if cover < .5: continue
            pw, pn = words(p), num(p); share = (len(new & pw) + 2 * len(nums & pn)) / (len(new) + 2 * len(nums))
            if share >= .85 and nums <= pn: yes.append((q, p, a)); break
            if share <= .15 and (rank == 0 or rng.random() < .3) and not any(len(x) >= len(y) - 1 for x in pn for y in nums) and not any(alike(w, pw) for w in new if len(w) > 3): no.append((q, p))
    drop["searched:unclear"] += len(core) - len({q for q, *_ in yes + no})
    no = rng.sample(no, min(len(no), int(.6 * len(yes)) + 1))
    print("searched passages: with the answer", len(yes), "| without", len(no))
    return [single(RC[0].format(p=p, q=q), a, "ur", "teacher-search", "teacher-gemma4", "searched") for q, p, a in yes] + [
            single(RC[0].format(p=p, q=q), rng.choice(UNKNOWN), "ur", "teacher-search", "teacher-gemma4", "searched") for q, p in no]


def more_smoltalk(rows, more, fix):
    """SmolTalk rows after those of v1 (the same shuffled order and length limit as build_sft_data.smoltalk), and, with fix, the instruction of the
    summary task put back at the start of the user message: it is SmolTalk's system message, which v1 dropped, so those rows held a bare text and its summary."""
    from datasets import load_dataset
    from build_sft_data import MAX_EN_CHARS
    key = lambda ms: norm_key(" ".join(m["content"] for m in ms if m["role"] == "user"))      # all user turns: conversations often open with the same greeting
    have, out, sys_of = {key(r["messages"]) for r in rows if r["source"].startswith("smoltalk/")}, [], {}
    for cfg, skip, n in (("smol-magpie-ultra", 3000, more[0]), ("everyday-conversations", 2000, more[1]), ("smol-summarize", 1000, more[2])):
        if not n and not (fix and cfg == "smol-summarize"): continue
        short = got = 0
        for r in load_dataset("HuggingFaceTB/smoltalk", cfg, split="train").shuffle(seed=SEED):
            if sum(len(m["content"]) for m in r["messages"]) > MAX_EN_CHARS: continue
            short += 1
            sysm = " ".join(m["content"] for m in r["messages"] if m["role"] == "system").strip()
            msgs = [dict(m) for m in r["messages"] if m["role"] in ("user", "assistant")]
            if sysm and msgs: sys_of[norm_key(msgs[0]["content"])] = sysm
            if short > skip and got < n and msgs and msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant" and key(msgs) not in have:
                if fix and sysm: msgs[0]["content"] = sysm + "\n\n" + msgs[0]["content"]
                out.append({"messages": msgs, "lang": "en", "source": f"smoltalk/{cfg}", "provenance": "english", "category": cfg}); got += 1
            if short >= skip and got >= n: break
        print(f"more SmolTalk {cfg}: {got} rows")
    if fix:
        n_fixed = 0
        for r in rows:
            k = norm_key(r["messages"][0]["content"])
            if r["source"] == "smoltalk/smol-summarize" and k in sys_of:
                r["messages"] = [dict(m) for m in r["messages"]]; r["messages"][0]["content"] = sys_of[k] + "\n\n" + r["messages"][0]["content"]; n_fixed += 1
        print("summary rows of v1 with their instruction put back:", n_fixed, "of", sum(r["source"] == "smoltalk/smol-summarize" for r in rows))
    return out


def more_xlsum(rows, n):
    """More XL-Sum train articles in the v1 form (build_sft_data.xlsum_train); articles whose summary is already in the data are skipped."""
    import io, tarfile, urllib.request
    from build_sft_data import XLSUM_URL
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(XLSUM_URL).read()), mode="r:bz2") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("_train.jsonl"))
        arts = [json.loads(l) for l in tf.extractfile(member).read().decode("utf-8").splitlines()]
    have = {norm_key(r["messages"][-1]["content"]) for r in rows if r["source"] == "xlsum-train"}
    arts = [r for r in arts if norm_key(r["summary"]) not in have]
    random.Random(SEED + 5).shuffle(arts)
    print(f"more XL-Sum: {min(n, len(arts))} of {len(arts)} train articles not in the data")
    return [single(f"درج ذیل خبر کا ایک جملے میں خلاصہ لکھیں۔\n\n{' '.join(r['text'].split()[:500])}", r["summary"], "ur", "xlsum-train", "native-task-derived", "summarization")
            for r in arts[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft_v3"))
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--max-trans", type=int, default=14000)
    ap.add_argument("--human-trans", type=int, default=6000)
    ap.add_argument("--core-copies", type=int, default=3, help="the short general-knowledge facts appear this often in the training set")
    ap.add_argument("--dev", nargs="+", default=[os.path.join(ROOT, "data", "dev_prompts.jsonl")], help="development prompt files; neither prompts nor answers are trained on")
    ap.add_argument("--more-magpie", type=int, default=0, help="SmolTalk rows after those of v1 (D19)")
    ap.add_argument("--more-everyday", type=int, default=0)
    ap.add_argument("--more-summarize", type=int, default=0)
    ap.add_argument("--fix-summarize", action="store_true", help="put the summary instruction (SmolTalk's system message) back into the user message")
    ap.add_argument("--more-xlsum", type=int, default=0, help="more XL-Sum train articles with their summaries (D19)")
    args = ap.parse_args()
    rng = random.Random(SEED)
    gen = {}
    for k in ("chat", "core", "wiki", "summ", "trans", "multi"):
        files = sorted(glob.glob(os.path.join(args.gen, "**", k + ".jsonl"), recursive=True))
        gen[k] = [json.loads(l) for f in files for l in open(f, encoding="utf-8") if l.strip().endswith("}")]
    print("teacher items:", {k: len(v) for k, v in gen.items()})
    rows, drop = [], Counter()

    def add(kind, q, a, lang="ur", prov="teacher-gemma4", lo=1, hi=PROSE, check=True):
        q, a = clean(q), clean(a)
        why = bad_text(a, lo, hi) if check else ""
        if not why and (OTHER.search(q) or not q): why = "bad_question"
        if why: drop[f"{kind}:{why}"] += 1; return
        rows.append(single(q, a, lang, "teacher-" + kind, prov, kind))

    for r in gen["chat"]:
        if r["q"].split()[0] in LOST or ASKS.search(" ".join(r["a"].split()[:45])): drop["chat:lost_first_word"] += 1
        else: add("chat", r["q"], r["a"], lo=3)
    for r in gen["core"]: add("core", r["q"], r["a"], lo=2, hi=90)
    if os.path.exists(os.path.join(ROOT, "demo", "wiki_index", "bm25.npz")): rows += searched(gen["core"], rng, drop)
    for r in gen["summ"]: add("summ", r["q"], r["a"], lo=5, hi=140)
    pool = [(p, words(p)) for p in sorted({r["passage"] for r in gen["wiki"]})]
    for r in gen["wiki"]:
        u = rng.random()
        if u < .10: add("wikiqa", r["q"], r["a"], lo=2, hi=100)                       # closed book: few, because most articles are about little-known subjects
        add("openbook", rng.choice(RC).format(p=r["passage"], q=r["q"]), r["a"], lo=2, hi=100)
        if u > .85:                                                                   # a similar text that does not hold the answer: the model should say so
            qw, aw = words(r["q"]), words(r["a"]) - words(r["q"])
            near = max((c for c in rng.sample(pool, min(300, len(pool))) if c[0] != r["passage"] and len(aw & c[1]) <= .3 * len(aw)), key=lambda c: len(qw & c[1]), default=None)
            if near: add("openbook", rng.choice(RC).format(p=near[0], q=r["q"]), rng.choice(UNKNOWN))
    tr = []
    for r in gen["trans"]:
        en, ur = r["en"].strip(), clean(r["ur"])
        if pair_ok(en, ur): tr.append((en, ur))
        else: drop["trans:mismatch"] += 1
    rng.shuffle(tr)
    hp = os.path.join(ROOT, "data", "human_pairs.jsonl")
    hp = [(r["en"], r["ur"]) for r in map(json.loads, open(hp, encoding="utf-8"))] if os.path.exists(hp) else []
    for source, prov, pairs in (("teacher-trans", "teacher-gemma4", tr[:args.max_trans]), ("human-trans", "human", rng.sample(hp, min(len(hp), args.human_trans)))):
        for i, (en, ur) in enumerate(pairs):
            if i % 2: rows.append(single(rng.choice(EN_UR + ["اس جملے کا اردو میں ترجمہ کریں: {}", "Translate this sentence into Urdu: {}"]).format(en), ur, "en", source, prov, "en-ur"))
            else: rows.append(single(rng.choice(UR_EN + ["اس جملے کا انگریزی میں ترجمہ کریں: {}", "Translate this sentence into English: {}"]).format(ur), en, "ur", source, prov, "ur-en"))
    for r in gen["multi"]:
        t = [clean(x) for x in r["turns"]]
        why = next((b for b in (bad_text(x, 1, 120) for x in t[1::2]) if b), "")
        if why: drop["multi:" + why] += 1; continue
        rows.append({"messages": [{"role": ("user", "assistant")[i % 2], "content": x} for i, x in enumerate(t)], "lang": "ur", "source": "teacher-multi", "provenance": "teacher-gemma4", "category": "chat"})
    for _ in range(8):
        for q in WHO_UR: rows.append(single(q, rng.choice(ANS_UR[WHO_KEY[q]]), "ur", "identity", "hand-written", "identity"))
        for q, a in WHO_EN: rows.append(single(q, a, "en", "identity", "hand-written", "identity"))
    keep = {"xlsum-train": None, "seed-native": None, "smoltalk/smol-magpie-ultra": None, "smoltalk/everyday-conversations": None, "smoltalk/smol-summarize": None, "alpaca-translation": 2000}
    n = Counter()
    for s in ("train", "val"):
        for l in open(f"{ROOT}/data/sft_v2/sft_{s}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["source"] in keep and (keep[r["source"]] is None or n[r["source"]] < keep[r["source"]]): n[r["source"]] += 1; rows.append(r)
    more = (args.more_magpie, args.more_everyday, args.more_summarize)
    if any(more) or args.fix_summarize: rows += more_smoltalk(rows, more, args.fix_summarize)
    if args.more_xlsum: rows += more_xlsum(rows, args.more_xlsum)

    # test-set overlap
    from decontaminate import eval_sets, grams as g13
    banned, test_grams, grams = eval_overlap()
    tg = set()
    for name, items in eval_sets().items():
        for t in items: tg |= g13(t)
    judge = [json.loads(l)["prompt"] for l in open(f"{ROOT}/data/eval/judge_prompts.jsonl", encoding="utf-8")]
    from facts import TEST
    jw = [words(p) for p in judge]; fw = [words(q) for q, _ in TEST]     # the demo's factual test questions are held out as well
    whole = lambda t: re.sub(r"\W+", "", t.lower())     # development prompts (src/eval/dev_compare.py): neither they nor their answers may be trained on
    dev = [whole(r[k]) for d in args.dev if os.path.exists(d) for r in map(json.loads, open(d, encoding="utf-8")) for k in ("prompt", "reference")]
    print("development prompts kept out:", len(dev) // 2, "| missing files:", [d for d in args.dev if not os.path.exists(d)])
    rng.shuffle(rows)
    seen, kept = set(), []
    for r in rows:
        us = [m["content"] for m in r["messages"] if m["role"] == "user"]; k = norm_key(" ".join(us)); w = words(us[0]); free = r["source"] in ("seed-native", "identity")
        # open-book rows share their opening words, so the key covers the whole text there
        k = k if len(" ".join(us)) < 190 else norm_key(" ".join(us)[-190:]) + k
        if norm_key(us[0]) in banned or norm_key(r["messages"][-1]["content"]) in banned: drop[r["source"] + ":eval_overlap"] += 1
        elif any((grams(m["content"]) & test_grams) or (g13(m["content"]) & tg) for m in r["messages"]): drop[r["source"] + ":test_13gram"] += 1
        elif any(len(w & j) >= .7 * min(len(w), len(j)) and min(len(w), len(j)) >= 4 for j in jw): drop[r["source"] + ":near_judge_prompt"] += 1
        elif r["source"].startswith("teacher-") and any(len((words(us[0].split("سوال:")[-1])) & j) >= .75 * len(j) for j in fw): drop[r["source"] + ":near_fact_test"] += 1
        elif not free and any(t in c for c in [whole(m["content"]) for m in r["messages"] if m["role"] != "system"] for t in dev): drop[r["source"] + ":dev_prompt"] += 1
        elif k in seen and not free: drop[r["source"] + ":duplicate_prompt"] += 1
        else: seen.add(k); kept.append(r)
    os.makedirs(args.out, exist_ok=True); unique = len(kept)
    once = [r for r in kept if r["source"] not in ("seed-native", "identity")]; val_ids = {id(r) for r in rng.sample(once, min(args.val, len(once) // 20))}
    val, train = [r for r in kept if id(r) in val_ids], [r for r in kept if id(r) not in val_ids]
    train += [r for r in train if r["source"] == "teacher-core"] * (args.core_copies - 1)
    for s, rs in (("train", train), ("val", val)):
        with open(f"{args.out}/sft_{s}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    stats = {"rows": {"train": len(train), "val": len(val), "different": unique, "copies_of_core_facts": args.core_copies}, "args": vars(args), "by_source": dict(Counter(r["source"] for r in kept).most_common()), "by_lang": dict(Counter(r["lang"] for r in kept)),
             "by_provenance": dict(Counter(r["provenance"] for r in kept)), "dropped": dict(drop.most_common())}
    json.dump(stats, open(f"{args.out}/sft_stats.json", "w"), indent=2); print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
