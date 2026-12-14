"""Copied unchanged from Assignment 1 (Assignment1LLM/normalize.py, same group) so this repo is self-contained."""
"""Urdu text normalisation: normalize(text) -> text.

The same Urdu word can be typed with different code points that look the same
on screen. Without this step the tokenizer would learn each variant as a
separate token. The steps run in this order:

  1. Unicode NFC, so that a letter plus combining hamza (e.g. U+06D2 U+0654)
     becomes one precomposed code point (U+06D3). Arabic presentation forms
     (U+FB50-U+FDFF, U+FE70-U+FEFF), which some old websites still use, are
     converted to plain letters with NFKC applied only to those characters.
  2. One str.translate table for single-character fixes:
       Arabic yeh U+064A and alef maksura U+0649  -> Urdu yeh U+06CC
       Arabic kaf U+0643                          -> Urdu kaf U+06A9
       Arabic heh U+0647 and Kurdish ae U+06D5    -> gol heh U+06C1
         (gol heh U+06C1 and do-chashmi heh U+06BE are different letters and stay apart)
       Arabic-Indic digits U+0660-0669 and Extended Arabic-Indic U+06F0-06F9 -> ASCII 0-9
         (one convention; ASCII digits are already common in Urdu news, so
          numbers in Urdu and code-mixed English text share tokens)
       Unicode spaces (NBSP, en/em/thin spaces, U+202F, U+3000, tab) -> ' '
       Unicode line/paragraph separators and \\r -> '\\n'
       Removed: tatweel U+0640, zero-width space U+200B, ZWJ U+200D,
         LRM/RLM/ALM, bidi embeddings and isolates, BOM U+FEFF, soft hyphen.
  3. Zero-width non-joiner U+200C is KEPT. Urdu uses it on purpose to stop a
     letter joining the next one inside a word or compound (e.g. after a
     final-form letter in loanwords), so removing it would change how the word
     is spelled. Only meaningless ZWNJs are cleaned up: runs of them become one,
     and a ZWNJ next to a space, at a line edge or next to a non-Arabic character
     is deleted.
  4. Whitespace: runs of spaces become one space, spaces at the start and end
     of lines are removed, and runs of newlines become a single newline.
"""
import re
import unicodedata

ZWNJ = "‌"

_TABLE = {
    0x064A: "ی",  # ARABIC LETTER YEH -> ARABIC LETTER FARSI (Urdu) YEH
    0x0649: "ی",  # ALEF MAKSURA -> Urdu yeh
    0x0643: "ک",  # ARABIC LETTER KAF -> KEHEH (Urdu kaf)
    0x0647: "ہ",  # ARABIC LETTER HEH -> HEH GOAL
    0x06D5: "ہ",  # ARABIC LETTER AE (Kurdish) -> HEH GOAL
}
for i in range(10):
    _TABLE[0x0660 + i] = str(i)
    _TABLE[0x06F0 + i] = str(i)
for cp in (0x00A0, 0x1680, 0x202F, 0x205F, 0x3000, 0x0009, 0x000B, 0x000C):
    _TABLE[cp] = " "
for cp in range(0x2000, 0x200B):  # en quad .. hair space
    _TABLE[cp] = " "
for cp in (0x2028, 0x2029, 0x0085):
    _TABLE[cp] = "\n"
_TABLE[0x000D] = "\n"
_REMOVE = [0x0640, 0x200B, 0x200D, 0x200E, 0x200F, 0x061C, 0xFEFF, 0x00AD, 0x2060]
_REMOVE += list(range(0x202A, 0x202F))  # LRE RLE PDF LRO RLO
_REMOVE += list(range(0x2066, 0x206A))  # LRI RLI FSI PDI
for cp in _REMOVE:
    _TABLE[cp] = None

_PRESENTATION = re.compile("[ﭐ-﷿ﹰ-﻾]+")
_ARABIC = "؀-ۿݐ-ݿ"
_ZWNJ_RUN = re.compile(ZWNJ + "{2,}")
# a ZWNJ that is not between two Arabic-script characters does nothing visible
_ZWNJ_STRAY = re.compile(f"(?<![{_ARABIC}]){ZWNJ}|{ZWNJ}(?![{_ARABIC}])")
_SPACES = re.compile(" {2,}")
_LINE_EDGE = re.compile(" *\n *")
_NEWLINES = re.compile("\n{2,}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = text.translate(_TABLE)
    text = _ZWNJ_RUN.sub(ZWNJ, text)
    text = _ZWNJ_STRAY.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _LINE_EDGE.sub("\n", text)
    text = _NEWLINES.sub("\n", text)
    return text.strip()


if __name__ == "__main__":
    samples = [
        "علي كتاب پڑهتا ہے",           # Arabic yeh, kaf, heh
        "پاکــــستان",                  # tatweel
        "قیمت ۱۲۳ روپے اور ١٢٣",        # Extended and plain Arabic-Indic digits
        "یہ  جملہ   ہے \n\n\n اگلا",  # NBSP, space runs, blank lines
        "﻿‏اردو‍​",  # BOM, RLM, ZWJ, ZWSP
        "ﺍﺭﺩﻭ",                          # presentation forms
        "گفت‌وگو ‌abc",         # ZWNJ kept inside word, stray one removed
    ]
    for s in samples:
        print(repr(s), "->", repr(normalize(s)))
