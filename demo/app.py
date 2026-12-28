"""Bilingual (Urdu-English) chat demo for the fine-tuned Qwen2.5-0.5B.

Usage: python demo/app.py [--model <local folder or Hugging Face model id>] [--share]      (default: our final model from the Hub; --share gives a public link)
       python demo/wiki_search.py --build       once, optional: adds the option to answer factual questions from Urdu Wikipedia

Tab 1 is the chat. Tab 2 gives the same prompt to Qwen2.5-0.5B-Instruct and to our model, to show what the project changed.
"""
import argparse
import os
import re
import sys
from threading import Thread

import gradio as gr
from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src", "eval")]
from gen_utils import SYSTEM, load  # noqa: E402   same loading and system prompt as the evaluation

ORIGINAL = "Qwen/Qwen2.5-0.5B-Instruct"
EXAMPLES = ["ورزش کے تین فائدے بتائیں۔", "ڈینگی بخار سے بچنے کے لیے کیا کرنا چاہیے؟", "اپنے استاد کو بیماری کی وجہ سے چھٹی کی درخواست لکھیں۔",
            "اس جملے کا انگریزی میں ترجمہ کریں: تعلیم ہر بچے کا حق ہے۔", "Translate to Urdu: The government has decided to build new hospitals.", "Explain photosynthesis in two sentences."]
FACTS = ["کے ٹو کی بلندی کتنی ہے؟", "بادشاہی مسجد کس نے بنوائی؟", "نظام شمسی کا سب سے بڑا سیارہ کون سا ہے؟"]
OPEN_BOOK = "درج ذیل معلومات کی مدد سے سوال کا جواب دیں۔\n\nمعلومات: {p}\n\nسوال: {q}"       # the wording used in the fine-tuning data
NOT_FOUND = re.compile("موجود نہیں|معلومات نہیں دی گئی|ذکر نہیں")
# factual questions are looked up (who, when, where, how many, which, what is ...); advice and how-to questions are not
FACTUAL = re.compile(r"\b(?:کون|کس|کب|کہاں|کدھر|کتن[ایے]|کونس[ایے]|دارالحکومت)\b|\bکیا (?:ہے|ہیں|تھا|تھی|تھے|ہوتا ہے|ہوتی ہے)\s*[؟?]?\s*$")
ADVICE = re.compile(r"چاہیے|چاہئے|کروں|کریں|لکھ(?:و|یں|یے|دو| دیں| دو| کر)|ترجمہ|خلاصہ|مشورہ|بہترین|طریقہ|کس طرح|کیسے|کیوں|\b(?:آپ|تم|تمہارا|تمہاری|تمہیں|میں نے|میرا|میری|میرے|مجھے|ہمیں)\b")
CSS = """.message, textarea, .answer {unicode-bidi: plaintext; text-align: start;}
.message p, .message li, .answer p, .answer li {unicode-bidi: plaintext; text-align: start; font-size: 16px; line-height: 2.1;}
.head h1 {line-height: 2.2; margin: 0;} button[role=tab], label span, textarea, .gallery, .gallery-item, td {line-height: 2.2 !important;}
.gradio-container {max-width: 1100px !important; margin: 0 auto !important;}
.head {background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 55%, #eff6ff 100%); border: 1px solid #d1fae5; border-radius: 16px; padding: 18px 24px !important; margin-bottom: 8px;}
.head .head {background: none; border: none; border-radius: 0; padding: 0 !important; margin: 0;}
.head h1 {color: #065f46; font-weight: 700;} .head p {color: #475569; margin: 4px 0 0;}
button[role=tab][aria-selected=true] {color: #047857 !important; border-color: #10b981 !important; font-weight: 600;}
#before, #after {background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 16px; min-height: 260px; box-shadow: 0 1px 3px rgba(15, 23, 42, .05);}
#after {border-color: #a7f3d0; background: #fcfffd;}"""
# light, calm colours: off-white page, white cards, emerald accent; Noto Naskh Arabic for Urdu text when the fonts can be fetched
THEME = gr.themes.Soft(primary_hue="emerald", secondary_hue="teal", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Noto Naskh Arabic"), "system-ui", "sans-serif"]).set(
    body_background_fill="#f7faf9", body_text_color="#1e293b", background_fill_primary="#ffffff", background_fill_secondary="#f8fafc",
    block_background_fill="#ffffff", block_border_color="#e2e8f0", block_shadow="0 1px 3px rgba(15, 23, 42, .05)", block_radius="12px",
    input_background_fill="#ffffff", input_border_color="#cbd5e1", input_border_color_focus="#10b981",
    button_primary_background_fill="#059669", button_primary_background_fill_hover="#047857", button_primary_text_color="#ffffff")
# always open in light mode, even when the computer is set to dark mode (Gradio follows the system setting otherwise)
LIGHT = """() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""


class StopOnLoop(StoppingCriteria):
    """Stops when the last tokens are one sequence repeated three times or more (at least 24 tokens), so a loop does not fill the screen."""
    def __init__(self, start):
        self.start = start                               # prompt length: only the answer is checked

    def __call__(self, ids, scores, **kw):
        t = ids[0, self.start:].tolist()
        return any(len(t) >= (n := max(3 * p, 24)) and t[-n + p:] == t[-n:-p] for p in range(1, 61))


class Chat:
    def __init__(self, name):
        self.tok, self.model, self.device = load(name)
        self.stop = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")]

    def stream(self, turns, temperature=0.0, max_tokens=300):
        """Yields the answer as it grows. turns: [{"role", "content"}, ...] without the system message."""
        prompt = self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}] + turns, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        out, n = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True), enc["input_ids"].shape[1]
        penalty = RepetitionPenaltyLogitsProcessor(1.1, prompt_ignore_length=n)      # answer only: translations must reuse words of the prompt
        kw = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
        Thread(target=self.model.generate, kwargs=dict(**enc, streamer=out, max_new_tokens=int(max_tokens), eos_token_id=self.stop, pad_token_id=self.tok.pad_token_id,
                                                       logits_processor=LogitsProcessorList([penalty]), stopping_criteria=StoppingCriteriaList([StopOnLoop(n)]), **kw)).start()
        text = ""
        for piece in out:
            text += piece
            yield text


def for_display(answer):
    """Urdu answers: no bold markers, and list numbers in the Urdu style (1۔), which keeps them on the right-hand side."""
    if len(re.findall(r"[\u0600-\u06FF]", answer)) <= len(re.findall(r"[A-Za-z]", answer)):
        return answer
    return re.sub(r"(?m)^\s*(\d{1,2})[.)]\s+", "\\1۔ ", re.sub(r" {2,}", " ", answer.replace("**", "")))


def is_factual(message):
    return bool(FACTUAL.search(message)) and not ADVICE.search(message) and len(message.split()) <= 20


def look_up(chat, wiki, question):
    """-> (answer, passage) from the best passages of Urdu Wikipedia, or (None, None). Passages in which the model finds no answer are skipped."""
    for _, coverage, passage in wiki.search(question, 3):
        if coverage < 0.5:
            continue
        answer = ""
        for answer in chat.stream([{"role": "user", "content": OPEN_BOOK.format(p=passage, q=question)}], 0.0, 120):
            pass
        if answer and not NOT_FOUND.search(answer):
            return answer, passage
    return None, None


def build(model_name, original=ORIGINAL):
    ours, other, wiki = Chat(model_name), {}, None
    if os.path.exists(os.path.join(HERE, "wiki_index", "bm25.npz")):
        from wiki_search import WikiSearch
        wiki = WikiSearch()

    def text(c):                                         # gradio 6 passes content as a list of parts
        return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))

    def reply(message, history, use_wiki, temperature, max_tokens):
        if use_wiki and wiki and is_factual(message):
            answer, passage = look_up(ours, wiki, message)
            if answer:
                yield f"{for_display(answer)}\n\n<details><summary>ماخذ: اردو ویکیپیڈیا</summary>\n\n{passage}\n\n</details>"
                return
        turns = [{"role": h["role"], "content": re.sub(r"\n*<details>.*", "", text(h["content"]), flags=re.S)} for h in history[-6:]]     # last 3 turns, without the sources
        yield from map(for_display, ours.stream(turns + [{"role": "user", "content": message}], temperature, max_tokens))

    def compare(message):
        if not message.strip():
            return
        if not other:
            yield "*Loading the original model (the first time it is downloaded, about 1 GB) ...*", ""
            try:
                other["m"] = Chat(original)
            except OSError:
                yield "*The original model is not on this computer and could not be downloaded. Connect to the internet and press Compare again.*", ""
                return
        a = b = ""
        for b in ours.stream([{"role": "user", "content": message}]):
            yield a, for_display(b)
        for a in other["m"].stream([{"role": "user", "content": message}]):
            yield for_display(a), for_display(b)

    with gr.Blocks(title="Urdu–English assistant") as page:
        gr.Markdown("# Urdu–English assistant · اردو انگریزی اسسٹنٹ\nQwen2.5-0.5B with continued pretraining on Urdu text and bilingual fine-tuning. "
                    "A small research model from a course project: check anything important.", elem_classes="head")
        with gr.Tab("Chat · گفتگو"):
            look = gr.Checkbox(wiki is not None, label="Look factual questions up in Urdu Wikipedia · حقائق ویکیپیڈیا سے", visible=wiki is not None)
            settings = [gr.Slider(0, 1, 0.0, step=0.1, label="Temperature (0 = always the same answer)", render=False), gr.Slider(50, 800, 300, step=50, label="Longest answer (tokens)", render=False)]
            line = gr.Textbox(placeholder="اردو یا انگریزی میں لکھیں ...  (write in Urdu or English)", show_label=False)
            gr.ChatInterface(reply, chatbot=gr.Chatbot(height=430, show_label=False), textbox=line, additional_inputs=[look] + settings,
                             additional_inputs_accordion=gr.Accordion("Settings", open=False, render=False))
            gr.Examples(EXAMPLES + (FACTS if wiki else []), line, label="Examples · مثالیں")
        with gr.Tab("Before and after · پہلے اور بعد میں"):
            box = gr.Textbox(label="One prompt for both models", lines=2)
            go = gr.Button("Compare", variant="primary")
            with gr.Row():
                with gr.Column():
                    gr.Markdown(f"### {original.split('/')[-1]}")
                    left = gr.Markdown(elem_classes="answer", elem_id="before")
                with gr.Column():
                    gr.Markdown("### Our model")
                    right = gr.Markdown(elem_classes="answer", elem_id="after")
            gr.Examples(EXAMPLES[:4], box)
            go.click(compare, box, [left, right])
            box.submit(compare, box, [left, right])
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hammad911/qwen2.5-0.5b-urdu-final-v3")
    ap.add_argument("--original", default=ORIGINAL, help="the model on the left of the second tab")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(a.model, a.original).launch(share=a.share, server_port=a.port, css=CSS, theme=THEME, js=LIGHT)
