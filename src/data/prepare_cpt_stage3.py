"""Data for the third stage of continued pretraining (docs/decisions.md D19): every document of our Urdu corpus that stages 1 and 2 did not take,
with 30% English replay, ordered so that clean text comes last.

Stages 1 and 2 took documents of our corpus in one fixed random order (prepare_cpt_mix.py, prepare_cpt_stage2.py). This script repeats that order
with the same token budgets and keeps the documents that follow (Wikipedia stubs left out as in stage 2). Stage 2 was prepared with 120M tokens but
stopped by the clock after 1,763 of its 3,662 steps, so the blocks it never reached are unseen too: with --stage2-mix they join the main part. Of the
documents that follow, --closing-urdu tokens of Wikipedia articles and news form the closing part; all the others form the main part. With
--repeat-urdu, the main part also gets a second pass over that many tokens of Wikipedia and news that stages 1 and 2 took. English comes from
FineWeb-Edu documents after those of stages 1 and 2, at the same share in both parts. Blocks are shuffled within each part, and the closing part is
written last: CPTData (fast_train.py) reads blocks in file order, so it is trained while the learning rate is lowest.
Leftover HTML and wiki tags, control characters and U+FFFD are removed from the documents; unreached stage-2 blocks that contain any are left out.
Validation blocks are the same as in stages 1 and 2, so the loss curves of all stages can be joined.

Usage: python src/data/prepare_cpt_stage3.py --urdu data/processed/urdu --out data/mixes/stage3 --stage2-mix data/mixes/stage2 [--closing-urdu 24000000]
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_cpt_stage2 import EN_HELD, MIN_WORDS, SEED, SEQ, chunks, english, init, pack, take   # noqa: E402

CLEAN = ("wikipedia", "news_express")
ALL = 10 ** 12
TAG = re.compile(r"</?(?:ref|references|nowiki|gallery|br|p|i|b|u|s|em|strong|small|big|sup|sub|span|div|font|center|blockquote|table|tr|td|th|tbody|ul|ol|li|a|img|h[1-6]|hr|"
                 r"code|pre|math|poem|onlyinclude|includeonly|noinclude|iframe|script|style)\b[^<>\n]{0,300}/?>", re.I)
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]")          # all but tab and newline
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
SPACES = re.compile(r"(?<=\S) {2,}")


def clean(t):
    u = CTRL.sub("", TAG.sub(" ", t))
    return t if u == t else SPACES.sub(" ", u).strip()


def dec(x):
    import prepare_cpt_stage2 as s2
    return s2.TOK.batch_decode(x)


def long_enough(s, t):
    return len(t.split()) >= MIN_WORDS.get(s, 80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu", required=True, help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--closing-urdu", type=int, default=24_000_000, help="Urdu tokens of unseen Wikipedia and news kept for the end")
    ap.add_argument("--repeat-urdu", type=int, default=0, help="Urdu tokens of Wikipedia and news from stages 1 and 2 added to the main part")
    ap.add_argument("--urdu-share", type=float, default=0.70, help="the brief asks for 20-30%% English replay")
    ap.add_argument("--stage1-urdu", type=int, default=42_000_000)
    ap.add_argument("--stage1-english", type=int, default=18_000_000)
    ap.add_argument("--stage2-tokens", type=int, default=120_000_000, help="the token budget stage 2 was prepared with")
    ap.add_argument("--stage2-urdu-share", type=float, default=0.75)
    ap.add_argument("--stage2-mix", default="", help="folder of the stage-2 mix; the blocks after --stage2-trained join the main part")
    ap.add_argument("--stage2-trained", type=int, default=1763 * 16, help="blocks of the stage-2 mix that were trained (1,763 steps of 16 blocks)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    docs = [(d["src"], d["text"]) for d in map(json.loads, open(os.path.join(args.urdu, "train.jsonl"), encoding="utf-8"))]
    random.Random(SEED).shuffle(docs)                        # the order of stages 1 and 2
    pool = mp.get_context("spawn").Pool(args.workers, initializer=init)
    _, used1 = take(pool, [t for _, t in docs], args.stage1_urdu)
    rest = [(s, t) for s, t in docs[used1:] if long_enough(s, t)]
    s2_ur = int(args.stage2_tokens * args.stage2_urdu_share)
    _, used2 = take(pool, [t for _, t in rest], s2_ur)
    fresh = [(s, clean(t)) for s, t in rest[used2:]]
    n_cleaned = sum(a != b for (_, a), (_, b) in zip(rest[used2:], fresh))
    print(f"stage 1 took {used1} documents, stage 2 {used2}; {len(fresh)} documents are left", flush=True)

    clean_idx = [i for i, (s, _) in enumerate(fresh) if s in CLEAN]
    ur_close, n_close = take(pool, [fresh[i][1] for i in clean_idx], args.closing_urdu)
    closing = set(clean_idx[:n_close])
    ur_main, n_main = take(pool, [t for i, (_, t) in enumerate(fresh) if i not in closing], ALL)
    n_rep = 0
    if args.repeat_urdu:
        seen = [t for s, t in docs[:used1] + rest[:used2] if s in CLEAN and long_enough(s, t)]
        random.Random(SEED + 3).shuffle(seen)
        ur_rep, n_rep = take(pool, seen, args.repeat_urdu)
        ur_main = np.concatenate([ur_main, ur_rep])
    print(f"Urdu: main {len(ur_main) / 1e6:.1f}M tokens ({n_main} unseen documents, {n_rep} seen again); closing {len(ur_close) / 1e6:.1f}M tokens "
          f"from {n_close} unseen Wikipedia and news documents", flush=True)

    # the part of the stage-2 mix that was never trained: Urdu and English blocks, told apart by their script
    old, old_ur, old_dropped = np.zeros((0, SEQ), np.uint32), 0, 0
    if args.stage2_mix:
        x = np.fromfile(os.path.join(args.stage2_mix, "train.bin"), dtype=np.uint32).reshape(-1, SEQ)[args.stage2_trained:]
        texts = [t for part in pool.map(dec, list(chunks(x, 256))) for t in part]
        dirty = np.array([bool(TAG.search(t) or CTRL.search(t.strip("\ufffd"))) for t in texts])     # a block may cut a character at its ends
        urdu = np.array([len(ARABIC.findall(t)) > len(t) / 3 for t in texts])
        old, old_ur, old_dropped = x[~dirty], int((urdu & ~dirty).sum()), int(dirty.sum())
        print(f"stage 2 never reached {len(x)} blocks: {old_dropped} with tags or control characters left out, {old_ur} Urdu and {len(old) - old_ur} English kept", flush=True)

    # English at the same share in both parts
    r = (1 - args.urdu_share) / args.urdu_share
    n_en_main, n_en_close = int((len(ur_main) + old_ur * SEQ) * r) - (len(old) - old_ur) * SEQ, int(len(ur_close) * r)
    s2_en = args.stage2_tokens - s2_ur
    en_docs = english(EN_HELD + (args.stage1_english + s2_en + n_en_main + n_en_close) // 700)   # about 1,000 tokens per document; 700 leaves a margin
    val_en, train_en = en_docs[2000:EN_HELD], en_docs[EN_HELD:]
    _, en_used1 = take(pool, train_en, args.stage1_english)
    held = {t.strip() for t in en_docs[:EN_HELD]}
    after = [t for t in train_en[en_used1:] if t.strip() not in held]
    _, en_used2 = take(pool, after, s2_en)
    en_main, k = take(pool, after[en_used2:], n_en_main)
    en_close, k2 = take(pool, after[en_used2 + k:], n_en_close)
    print(f"English: main {len(en_main) / 1e6:.1f}M, closing {len(en_close) / 1e6:.1f}M tokens from {k + k2} documents after the "
          f"{en_used1 + en_used2} of stages 1 and 2", flush=True)
    if len(en_main) < n_en_main or len(en_close) < n_en_close:
        raise SystemExit("not enough English documents were streamed")

    rng = np.random.default_rng(SEED + 4)
    main_blocks, close_blocks = np.concatenate([pack(ur_main), pack(en_main), old]), np.concatenate([pack(ur_close), pack(en_close)])
    rng.shuffle(main_blocks)
    rng.shuffle(close_blocks)
    np.concatenate([main_blocks, close_blocks]).tofile(os.path.join(args.out, "train.bin"))
    val_ur = [json.loads(l)["text"] for l in open(os.path.join(args.urdu, "val.jsonl"), encoding="utf-8")]
    for name, texts in (("urdu", val_ur), ("english", val_en)):
        pack(take(pool, texts, 1_000_000)[0]).tofile(os.path.join(args.out, f"val_{name}.bin"))
    ur, en = len(ur_main) + len(ur_close) + old_ur * SEQ, len(en_main) + len(en_close) + (len(old) - old_ur) * SEQ
    stats = {"blocks": len(main_blocks) + len(close_blocks), "main_blocks": len(main_blocks), "closing_blocks": len(close_blocks), "seq_len": SEQ,
             "urdu_tokens_main": len(ur_main), "urdu_tokens_closing": len(ur_close), "english_tokens_main": len(en_main), "english_tokens_closing": len(en_close),
             "stage2_unreached_urdu_blocks": old_ur, "stage2_unreached_english_blocks": len(old) - old_ur, "stage2_unreached_dirty_blocks_dropped": old_dropped,
             "docs_cleaned": n_cleaned, "urdu_tokens": ur, "english_tokens": en, "urdu_share": round(ur / (ur + en), 4), "urdu_docs_main_unseen": n_main, "urdu_docs_main_seen_again": n_rep, "urdu_docs_closing": n_close,
             "fresh_urdu_docs": len(fresh), "stage1_urdu_docs_skipped": used1, "stage2_urdu_docs_skipped": used2, "english_docs": k + k2,
             "english_docs_skipped": en_used1 + en_used2, "clean_sources": CLEAN, "min_words": MIN_WORDS, "seed": SEED + 4}
    json.dump(stats, open(os.path.join(args.out, "mix_stats.json"), "w"), indent=2)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
