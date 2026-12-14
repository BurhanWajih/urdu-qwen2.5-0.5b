"""Response-language classifier for the language-consistency metric.

Labels: urdu (Arabic script, fastText says ur), english, roman_urdu, other, mixed, empty.
fastText lid.176 cannot detect Roman Urdu (it guesses Estonian, Finnish ...), so Latin-script text is
first checked against a list of very frequent Urdu function words. 'mixed' = substantial Urdu script
AND substantial Latin script in one answer (code-switching beyond single borrowed words).

consistency(prompt_lang, response) -> True if the answer is in the language of the prompt.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
LATIN = re.compile(r"[A-Za-z]")
ROMAN_URDU_WORDS = set("""hai hain ka ki ke ko se mein main nahi nahin kya aap tum hum yeh ye woh wo
kaise kyun kyon aur bhi tha thi thay raha rahi rahe hota hoti karna karta karti kar gaya gayi liye
lekin agar jab tab sath saath bohat bahut acha accha theek shukriya""".split())
_model = None


def _ft():
    global _model
    if _model is None:
        import fasttext
        fasttext.FastText.eprint = lambda *a, **k: None
        _model = fasttext.load_model(os.path.join(ROOT, "models", "lid.176.bin"))
    return _model


def classify(text):
    t = text.strip()
    if not t:
        return "empty"
    n_ar, n_la = len(ARABIC.findall(t)), len(LATIN.findall(t))
    letters = n_ar + n_la
    if letters == 0:
        return "other"
    ar_share = n_ar / letters
    if 0.15 <= ar_share <= 0.85:
        return "mixed"
    if ar_share > 0.85:
        lab = _ft().predict(t.replace("\n", " "), k=1)[0][0].replace("__label__", "")
        return "urdu" if lab == "ur" else "other"
    words = re.findall(r"[a-z]+", t.lower())
    if words and sum(w in ROMAN_URDU_WORDS for w in words) / len(words) >= 0.15:
        return "roman_urdu"
    lab = _ft().predict(t.replace("\n", " "), k=1)[0][0].replace("__label__", "")
    return "english" if lab == "en" else "other"


def consistency(prompt_lang, response):
    return classify(response) == prompt_lang


if __name__ == "__main__":
    for s in ["پاکستان کا دارالحکومت اسلام آباد ہے۔", "The capital of Pakistan is Islamabad.",
              "Pakistan ka darul hukumat Islamabad hai aur yeh bohat khoobsurat hai",
              "اس کا جواب ہے Islamabad, which is the capital city of Pakistan and very green", ""]:
        print(classify(s), "|", s)
