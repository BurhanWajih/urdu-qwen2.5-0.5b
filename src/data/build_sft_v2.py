"""Rebalanced SFT set for the final model (docs/decisions.md D17). data/sft (used by Q2) is left untouched.

Changes against v1:
  * adds Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered: Alpaca-cleaned translated to Urdu, with its English original.
    Used for everyday questions in Urdu and, from other rows, for translation pairs in both directions.
  * urdu-instruct: drops rows with the "Reasoning: ... Answer:" template, the ethics category and other canned refusals,
    and keeps only a few of the one-word sentiment/classification rows.
  * everything else (Aya, XL-Sum train, seed set, SmolTalk) is carried over from v1.
The overlap rules of v1 apply to every row; also run src/eval/decontaminate.py --train data/sft_v2/sft_train.jsonl.

Usage: python src/data/build_sft_v2.py
"""
import json, os, random, re, sys
from collections import Counter
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_sft_data import ROOT, SEED, eval_overlap, norm_key, single   # noqa: E402

N_CHAT, N_TRANS = 10000, 2500                       # Urdu chat rows; translation pairs per direction
KEEP_UI = {"qa": 1100, "generation": 1100, "translation": 1100, "reasoning": 300, "sentiment": 150, "classification": 150, "ethics": 0}
REFUSAL = re.compile("غیر اخلاقی|غیر قانونی|غیراخلاقی|غیرقانونی")
# tasks about English wording or code: their Urdu translation no longer makes sense
BROKEN = re.compile(r"synonym|antonym|rhym|gramma|spell|acronym|anagram|syllab|punctuat|haiku|alliterat|translat|palindrom|homophone|prefix|suffix|"
                    r"\bwords?\b|\bletters?\b|\bvowel|\bnoun|\bverb|\badjective|\badverb|\btense\b|\bsentence|paraphras|rewrite|rephrase|\bedit\b|"
                    r"\bcode\b|python|java|\bsql\b|html|\bcss\b|regex|algorithm|function|program|script|equation|\bjson\b|\burl\b|tweet|hashtag|\bemoji", re.I)
UR_EN = ["اس متن کو انگریزی میں لکھیں:\n{}", "انگریزی ترجمہ کیجیے: {}", "درج ذیل کا انگریزی ترجمہ کیا ہوگا؟\n{}", "Translate the following Urdu text to English:\n{}", "What does this mean in English?\n{}"]
EN_UR = ["Translate the following text to Urdu:\n{}", "How do you say this in Urdu?\n{}", "Write this in Urdu: {}", "درج ذیل انگریزی متن کا اردو ترجمہ کریں:\n{}", "اسے اردو میں لکھیں: {}"]


def tidy(s):
    s = re.sub(r"(?<=[\u0600-\u06FF\"”)])\s*\.(?=\s|$)", "۔", s.strip())   # Latin full stops left by the translation
    return re.sub(r"\s+([،۔؟؛])", r"\1", s)


def urdu_share(s):
    ur, la = len(re.findall(r"[\u0600-\u06FF]", s)), len(re.findall(r"[A-Za-z]", s))
    return ur / max(1, ur + la)


def alpaca():
    out = []
    for r in load_dataset("Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered", split="train"):
        clean = lambda v: "" if (v or "").strip().lower() in ("none", "nan", "noinput", "<noinput>") else (v or "").strip()
        e = {k: clean(r[k]) for k in ("instruction", "input", "output")}
        u = {k: tidy(clean(r["urdu_" + k])) for k in ("instruction", "input", "output")}
        if not u["instruction"] or not u["output"] or bool(e["input"]) != bool(u["input"]):
            continue
        if any(x in e["output"] + e["input"] for x in ("```", "http", "\\", "{", "<")) or re.search(r"as an ai|language model|i'm sorry|i cannot", e["output"], re.I):
            continue
        nums = re.findall(r"(?m)^\s*(\d+)\.", u["output"])                             # the translation lost list numbers in ~1 in 8 lists
        if [int(x) for x in nums] != list(range(1, len(nums) + 1)) or len(nums) != len(re.findall(r"(?m)^\s*(\d+)\.", e["output"])):
            continue
        if not .5 <= len(u["output"]) / len(e["output"]) <= 1.6:                    # cut or runaway translation
            continue
        if min(urdu_share(u["instruction"]), urdu_share(u["output"])) < .95 or (u["input"] and urdu_share(u["input"]) < .9):
            continue
        out.append((e, u))
    return out


def main():
    rng = random.Random(SEED)
    v1 = [json.loads(l) for s in ("train", "val") for l in open(f"{ROOT}/data/sft/sft_{s}.jsonl", encoding="utf-8")]
    rows, n_ui = [], Counter()
    rng.shuffle(v1)
    for r in v1:
        if r["source"] == "urdu-instruct":
            a, c = r["messages"][-1]["content"], r["category"]
            if "Reasoning:" in a or "Answer:" in a or REFUSAL.search(a) or n_ui[c] >= KEEP_UI[c]:
                continue
            n_ui[c] += 1
        rows.append(r)

    al = alpaca(); rng.shuffle(al)
    print("usable alpaca rows:", len(al))
    chat, pairs = [], []
    for e, u in al:
        broken = BROKEN.search(e["instruction"])
        if not broken and len(chat) < N_CHAT and 15 <= len(u["output"]) <= 1500 and not REFUSAL.search(u["output"]):
            chat.append(single(u["instruction"] + ("\n\n" + u["input"] if u["input"] else ""), u["output"], "ur", "urdu-alpaca", "machine-translated", "alpaca"))
        elif len(pairs) < 2 * N_TRANS:
            # one sentence of the answer (both sides must split into the same number of sentences); every 8th pair is a question instead
            en, ur = e["instruction"], u["instruction"]
            if len(pairs) % 8:
                S, T = re.split(r"(?<=[.!?])\s+", e["output"].replace("\n", " ")), re.split(r"(?<=[۔!؟])\s+", u["output"].replace("\n", " "))
                ok = [(a, b) for a, b in zip(S, T) if 40 <= len(a) <= 250 and .6 <= len(b) / len(a) <= 1.4 and a[0].isupper() and a[-1] in ".!?" and b[-1] in "۔!؟"
                      and re.findall(r"\d+", a) == re.findall(r"\d+", b)] if len(S) == len(T) else []
                if not ok:
                    continue
                en, ur = rng.choice(ok)
            if 25 <= len(en) <= 300 and .5 <= len(ur) / len(en) <= 1.6:
                d = len(pairs) % 2
                pairs.append(single(rng.choice(EN_UR).format(en), ur, "en", "alpaca-translation", "machine-translated", "en-ur") if d == 0
                             else single(rng.choice(UR_EN).format(ur), en, "ur", "alpaca-translation", "machine-translated", "ur-en"))
    banned, test_grams, grams = eval_overlap()
    seen, dropped, kept = set(), Counter(), []
    for r in rows + chat + pairs:
        k = norm_key(" ".join(m["content"] for m in r["messages"] if m["role"] == "user"))
        if k in banned or norm_key(r["messages"][-1]["content"]) in banned: dropped[r["source"] + ":eval_overlap"] += 1
        elif any(grams(m["content"]) & test_grams for m in r["messages"]): dropped[r["source"] + ":xlsum_test_13gram"] += 1
        elif k in seen and r["source"] != "seed-native": dropped[r["source"] + ":duplicate_prompt"] += 1
        else: seen.add(k); kept.append(r)
    rng.shuffle(kept)
    out = f"{ROOT}/data/sft_v2"; os.makedirs(out, exist_ok=True)
    seeds = {norm_key(r["messages"][0]["content"]) for r in kept if r["source"] == "seed-native"}
    val, train = [], []
    for r in kept:                                   # seed rows appear twice: never put one copy in validation
        (val if len(val) < 400 and norm_key(r["messages"][0]["content"]) not in seeds else train).append(r)
    for s, rs in (("train", train), ("val", val)):
        with open(f"{out}/sft_{s}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    stats = {"rows": {"train": len(train), "val": len(val)}, "by_source": dict(Counter(r["source"] for r in kept)),
             "by_lang": dict(Counter(r["lang"] for r in kept)), "urdu_instruct_by_category": dict(n_ui),
             "by_provenance": dict(Counter(r["provenance"] for r in kept)), "dropped": dict(dropped)}
    json.dump(stats, open(f"{out}/sft_stats.json", "w"), indent=2); print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
