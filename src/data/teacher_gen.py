"""Teacher data for the final model (docs/decisions.md D18): Gemma 4 26B-A4B (Apache 2.0) writes Urdu questions and answers, facts,
summaries, translations, reading-comprehension items and short conversations.

It talks to llama.cpp servers (one per GPU) that run the 4-bit model with a shared cache, for example:
  llama-server -m gemma-4-26b-a4b.gguf --port 8001 -ngl 99 -np 14 -c 8192 -kvu -ub 128 -b 512 -ctk q8_0 -ctv q8_0 --cache-ram 0 --jinja
Every finished item is appended to a JSONL file, so the run can be stopped or resumed at any time.

Usage: python src/data/teacher_gen.py <corpus train.jsonl> <out dir> <hours> <ports, e.g. 8001,8002> <parallel per server> [cache tokens]
  GSEED=7 GMIX=chat:86,core:14                        share of requests per kind (chat, core, wiki, summ, trans, multi)
src/data/build_sft_v3.py filters the items and builds the fine-tuning set from them."""
import sys, os, json, random, re, time, threading, queue, hashlib, requests
CORPUS, OUT, HOURS, PORTS, PAR = sys.argv[1], sys.argv[2], float(sys.argv[3]), [int(p) for p in sys.argv[4].split(',')], int(sys.argv[5])
CAP = int(sys.argv[6]) if len(sys.argv) > 6 else 7900       # tokens that fit in one server's shared cache
SEED = int(os.environ.get('GSEED', 7)); os.makedirs(OUT, exist_ok=True); rng = random.Random(SEED); T0 = time.time()

STYLE = ("Write in natural, simple, correct Urdu script, the way an educated Pakistani writes. Facts must be correct; if you are not sure of a detail, leave it out. "
         "Use common Urdu words; keep English only for words people really use in Urdu, and write them in Urdu script. No emojis, no Markdown bold or headings.")
ANSWER = ("You write model answers for a small Urdu assistant used in Pakistan. " + STYLE + " Answer the request directly in the first sentence, then give only what is needed: "
          "a simple question needs 1 to 3 sentences, advice or an explanation 40 to 110 words. No greeting, no closing question, no disclaimer. "
          "Use a numbered list only for steps or separate tips, at most 6 short items. If a letter, speech, message, story or poem is asked for, write it completely and nothing else.")
PAIRS = "Use exactly this format, with no other text:\nسوال: ...\nجواب: ...\n\nسوال: ...\nجواب: ..."

DOMAINS = """home and family life|cooking Pakistani dishes|household budget and saving money|electricity, gas and water problems at home|cleaning and organising the house|gardening and plants at home|keeping birds, goats and pets|weddings and family events|Ramadan and Eid|travel inside Pakistan|buses, trains and rickshaws|driving and road safety|buying and using a mobile phone|safe use of the internet and social media|online fraud and scams|banks, ATMs and mobile wallets|starting a small business or shop|farming and crops|livestock and dairy|weather and seasons|healthy food and nutrition|exercise and walking|sleep and daily routine|stress, sadness and motivation|first aid at home|caring for babies and children|caring for elderly parents|study habits|preparing for exams|choosing a university or a career|job interviews|writing a CV|office work and colleagues|freelancing and online earning|learning English|basic computer use|artificial intelligence explained simply|time management|friendship|solving family disagreements|apologies and making up|thank-you messages|congratulation messages|condolence messages|invitations|complaint letters to an office or company|applications to a government office|applications to a school or college|short speeches for school|short essays|short stories for children|short simple poems|riddles and light jokes|Urdu proverbs and idioms and their meaning|Urdu grammar and word meanings|famous Urdu poets and writers|history of the Pakistan Movement|history of Pakistan after 1947|Mughal and South Asian history|geography of Pakistan|cities of Pakistan|rivers, mountains and deserts|national symbols and national days|cricket|hockey, football and other sports|countries, capitals and continents|the human body|common diseases such as dengue, malaria, diabetes and blood pressure|vaccination and hygiene|plants and trees|animals, birds and insects|everyday physics: heat, light, sound, electricity|everyday chemistry|the solar system and space|air and water pollution|climate change and floods|energy: solar, wind, coal, gas|great inventions and inventors|simple arithmetic word problems with steps|percentages, profit and loss with steps|area, speed and time problems with steps|inflation, taxes and the economy in simple words|how government, parliament and courts work|rights and duties of citizens|Islamic history and well-known personalities|good character, honesty and manners|earthquakes and emergency preparation|tourism in northern Pakistan|dress, crafts and folk culture|women's education|children's education|newspapers, TV and fake news|water shortage and saving water|planting trees|shopping and bargaining|clothes and tailoring|house rent and moving|jobs and labour rights|public health centres and hospitals|books and reading habit|hobbies such as photography and painting|planning a trip or an event|comparing two options and choosing one|explaining a hard word or idea to a child|making a daily or weekly plan|polite messages to a teacher, boss or neighbour|advertisements and captions for a shop|questions about the assistant itself and what it can do""".split('|')
CORE = """Pakistan: basic facts (capital, languages, currency, flag, anthem, neighbours)|provinces and regions of Pakistan|Islamabad, Lahore, Karachi, Peshawar, Quetta and Multan|rivers and dams of Pakistan|mountains and valleys of Pakistan|national symbols of Pakistan|Muhammad Ali Jinnah|Allama Iqbal|Liaquat Ali Khan, Fatima Jinnah and other Pakistan Movement leaders|the Pakistan Movement from 1857 to 1947|presidents and prime ministers in Pakistan's history|Abdul Sattar Edhi, Abdus Salam, Malala and other famous Pakistanis|Mirza Ghalib, Mir, Faiz, Faraz and Parveen Shakir|Urdu literature: well-known books and writers|Urdu language: history and alphabet|crops and industries of Pakistan|seasons and climate of Pakistan|historic places: Mohenjo-daro, Taxila, Badshahi Mosque, Lahore Fort|Mughal emperors|the Ottoman Empire|the two World Wars|capitals of Asian countries|capitals of European countries|capitals of African and American countries|continents and oceans|largest, longest and highest things in the world|the United Nations and world organisations|the solar system and planets|the Moon, the Sun and eclipses|day, night and seasons: why they happen|human organs: heart, lungs, liver, kidneys, brain, stomach|blood, bones and muscles|the five senses|vitamins, proteins and minerals|common diseases and their causes|how vaccines and antibiotics work|plants: photosynthesis, roots, leaves, flowers|animal groups: mammals, birds, reptiles, fish, insects|water cycle, clouds and rain|air, gases and the atmosphere|states of matter, boiling and freezing|force, gravity and motion|light, mirrors and colours|sound and hearing|electricity and magnets|metals, acids and salts in daily life|atoms, elements and compounds in simple words|famous scientists and what they discovered|inventions: telephone, bulb, aeroplane, computer, internet|computer parts and basic terms|internet, email, password and online safety|units of measurement|basic mathematics terms|money terms: inflation, interest, profit, budget, tax|government terms: constitution, parliament, vote, court|Islamic calendar, months and festivals|pillars of Islam and basic terms|early caliphs and Muslim scientists|cricket: rules, World Cup 1992, famous players|sports and the Olympics|musical instruments and arts|food: where wheat, rice, tea, sugar and cotton come from|days, months, time and calendar|birds and animals of Pakistan|earthquakes, volcanoes and floods|environment: pollution, ozone, global warming, recycling|health: exercise, sleep, water, hygiene|traffic signs and road rules""".split('|')
TRANS = """daily life at home|school and study|market and shopping|health and doctors|weather|travel and directions|work and office|family and relatives|food|news about government and economy|sports news|science facts|history facts|technology|farming|feelings and opinions|court and police news|environment|religion and culture|short public notices|phone messages|stories|business and banking|education news""".split('|')

def norm(s): return re.sub(r'[ \t]+', ' ', s).strip()
def pairs(t):
    out = []
    for b in re.split(r'(?m)^\s*سوال\s*(?:\d+)?\s*[:：]', t)[1:]:
        m = re.split(r'(?m)^\s*جواب\s*(?:\d+)?\s*[:：]', b, maxsplit=1)
        if len(m) == 2 and m[0].strip() and m[1].strip(): out.append((m[0].strip(), m[1].strip().strip('-').strip()))
    return out
def cut(text, lo, hi):
    w, out, n = text.split('\n'), [], 0
    for l in w:
        k = len(l.split())
        if n + k > hi: break
        out.append(l); n += k
    return '\n'.join(out) if n >= lo else ' '.join(text.split()[:hi]) if len(text.split()) >= lo else ''

docs = {'wikipedia': [], 'news_express': [], 'cc100': []}
for l in open(CORPUS, encoding='utf-8'):
    d = json.loads(l)
    if len(d['text'].split()) >= (140 if d['src'] == 'wikipedia' else 90): docs[d['src']].append(d)
for v in docs.values(): rng.shuffle(v)
WIKI = [d for d in docs['wikipedia'] if len(d['text'].split()) >= 800]       # questions only from long articles: the short ones are mostly about subjects nobody asks about
print({k: len(v) for k, v in docs.items()}, 'long articles', len(WIKI), flush=True)

def t_prompts(i):
    d = DOMAINS[i % len(DOMAINS)]
    angle = rng.choice(["Make them varied: questions, advice, explanations and writing requests.", "Prefer practical situations with a detail or two about the user.", "Prefer short everyday questions, the way people really type them.", "Prefer how, why and what-is-the-difference questions.", "Prefer requests to write, list, plan, compare or explain something."])
    return dict(type='prompts', domain=d, temp=1.0, n=1300, msgs=[("system", STYLE), ("user", f"Write 24 different messages that Pakistani users could send to an Urdu chat assistant about: {d}. {angle} Each message must make sense on its own, be answerable without the internet or private information, and be 5 to 30 words long. Vary the first words. One message per line, in Urdu only, without numbering.")])
def t_chat(q, d): return dict(type='chat', domain=d, q=q, temp=0.6, n=420, msgs=[("system", ANSWER), ("user", q)])
def t_core(i):
    d = CORE[i % len(CORE)]; a = rng.choice(["the most important and best-known facts", "facts a school student is asked about", "facts people often ask about, including why and how questions", "facts that are often confused; state them clearly"])
    return dict(type='core', domain=d, temp=0.8, n=1500, msgs=[("system", STYLE), ("user", f"Subject: {d}. Write 12 question-answer pairs in Urdu about {a}. Each question must name its subject clearly and make sense on its own. Vary the wording of the questions. Each answer is 1 to 3 complete sentences that repeat the subject. Only use facts you are certain of.\n{PAIRS}")])
def t_wiki(d):
    p = cut(d['text'], 80, 260)
    return dict(type='wiki', passage=p, temp=0.5, n=800, msgs=[("system", STYLE), ("user", f"متن:\n{p}\n\nIf this text is about something an ordinary educated person in Pakistan would hardly ever ask about (for example a tiny foreign village), reply only SKIP. Otherwise write 4 question-answer pairs in Urdu that are answered by the text. Each question must name its subject and make sense without the text. Each answer is 1 to 3 complete sentences, correct according to the text, in your own clear words.\n{PAIRS}")])
def t_summ(d):
    p = cut(d['text'], 70, 330)
    ask = rng.choice(["ایک جملے میں خلاصہ لکھیں۔", "دو جملوں میں خلاصہ کریں۔", "تین جملوں میں خلاصہ لکھیں۔", "مختصر خلاصہ لکھیں۔", "اہم نکات کی فہرست بنائیں۔", "چار نکات میں خلاصہ کریں۔", "آسان الفاظ میں خلاصہ لکھیں۔", "اس کا مرکزی خیال بتائیں۔", "ایک مناسب عنوان اور ایک جملے کا خلاصہ لکھیں۔", "تقریباً چالیس الفاظ میں خلاصہ لکھیں۔"])
    lead = rng.choice(["درج ذیل متن پڑھیں اور ", "نیچے دیے گئے متن کا ", "یہ تحریر پڑھ کر ", "اس خبر یا تحریر کا ", ""])
    body = f"{lead}{ask}\n\n{p}" if rng.random() < .7 else f"{p}\n\nاوپر دیے گئے متن کا {ask}"
    return dict(type='summ', q=body, temp=0.4, n=350, msgs=[("system", "You write short Urdu summaries for a small assistant. " + STYLE + " Use only facts from the text, keep names and numbers exact, write complete sentences in your own words, follow the requested length and form, and output only the summary."), ("user", body)])
def t_trans(i):
    d = TRANS[i % len(TRANS)]; s = rng.choice(["simple sentences of 5 to 12 words", "sentences of 12 to 25 words, as in a newspaper", "longer sentences of 20 to 35 words with two clauses", "everyday spoken sentences", "sentences with names, numbers, dates or places"])
    return dict(type='trans', domain=d, temp=0.9, n=1500, msgs=[("system", "You are a professional English-Urdu translator. The Urdu must be complete, accurate and natural, not word for word."), ("user", f"Write 12 varied English {s} about {d}, each with its Urdu translation. Use exactly this format, one blank line between items, with no other text:\nEN: ...\nUR: ...")])
def t_multi(i):
    d = DOMAINS[(i * 7) % len(DOMAINS)]
    return dict(type='multi', domain=d, temp=0.9, n=900, msgs=[("system", STYLE), ("user", f"Write one natural conversation in Urdu between a user and a helpful assistant about: {d}. Three user messages and three assistant answers. The later user messages are follow-ups that depend on the earlier answers (for example asking for an example, a shorter version, a reason, or a related detail). Assistant answers are direct, correct and 1 to 4 sentences long. Use exactly this format, with no other text:\nصارف: ...\nمعاون: ...\nصارف: ...\nمعاون: ...\nصارف: ...\nمعاون: ...")])

FILES, LOCK = {}, threading.Lock(); N = {}; TOK = [0]
def write(kind, rec):
    with LOCK:
        if kind not in FILES: FILES[kind] = open(os.path.join(OUT, kind + '.jsonl'), 'a', encoding='utf-8')
        FILES[kind].write(json.dumps(rec, ensure_ascii=False) + '\n'); FILES[kind].flush(); N[kind] = N.get(kind, 0) + 1
CHATQ, SEEN = queue.Queue(), set()
def handle(t, text, why):
    k = t['type']
    if why != 'stop' and k in ('chat', 'summ'): return
    if k == 'prompts':
        for l in text.split('\n'):
            l = re.sub(r'^\s*(?:[-•*]\s*|\(?\d{1,2}[.)۔:]\s+)', '', l).strip().strip('"“”')      # list numbering only: "1857 کی جنگ" keeps its year
            h = re.sub(r'\W+', '', l)
            if 3 <= len(l.split()) <= 45 and h not in SEEN:
                SEEN.add(h); CHATQ.put((l, t['domain']))
    elif k == 'chat' or k == 'summ': write(k, {'q': t['q'], 'a': text.strip(), 'domain': t.get('domain', '')})
    elif k == 'core':
        for q, a in pairs(text): write(k, {'q': q, 'a': a, 'domain': t['domain']})
    elif k == 'wiki':
        if 'SKIP' not in text[:40]:
            for q, a in pairs(text): write(k, {'q': q, 'a': a, 'passage': t['passage']})
    elif k == 'trans':
        for m in re.finditer(r'EN:\s*(.+?)\s*\n\s*UR:\s*(.+)', text): write(k, {'en': m[1].strip(), 'ur': m[2].strip(), 'domain': t['domain']})
    elif k == 'multi':
        turns = re.split(r'(?m)^\s*(صارف|معاون)\s*[:：]\s*', text)[1:]; ms = [(turns[i], turns[i + 1].strip()) for i in range(0, len(turns) - 1, 2)]
        if len(ms) >= 4 and [m[0] for m in ms] == ['صارف', 'معاون'] * (len(ms) // 2): write(k, {'turns': [m[1] for m in ms], 'domain': t['domain']})
C = {k: rng.randrange(50) for k in ('prompts', 'core', 'wiki', 'summ', 'trans', 'multi')}
# share of calls per kind; a chat answer is taken whenever the mix asks for one and a prompt is waiting
MIX = [(a, int(b)) for a, b in (x.split(':') for x in os.environ.get('GMIX', 'chat:62,wiki:13,summ:11,core:5,trans:5,multi:4').split(','))]
WANT_CHAT = any(a == 'chat' for a, _ in MIX)
def next_task():
    with LOCK:
        if WANT_CHAT and CHATQ.qsize() < 300: k = 'prompts'
        else: k = rng.choices([m[0] for m in MIX], [m[1] for m in MIX])[0]
        if k == 'chat': q, d = CHATQ.get(); return t_chat(q, d)
        i = C[k]; C[k] += 1
        if k == 'prompts': return t_prompts(i)
        if k == 'core': return t_core(i)
        if k == 'trans': return t_trans(i)
        if k == 'multi': return t_multi(i)
        if k == 'wiki': return t_wiki(WIKI[i % len(WIKI)])
        src = docs['news_express'] if i % 3 else docs['cc100']; return t_summ(src[(i + 2000) % len(src)])
class Budget:                                         # requests share one KV cache: never start more than fits
    def __init__(s, cap): s.cap, s.used, s.c = cap, 0, threading.Condition()
    def take(s, n):
        with s.c:
            while s.used + n > s.cap: s.c.wait()
            s.used += n
    def give(s, n):
        with s.c: s.used -= n; s.c.notify_all()
BUD = {p: Budget(CAP) for p in PORTS}
def ntok(port, t): return 30 + len(requests.post(f'http://127.0.0.1:{port}/tokenize', json={'content': ' '.join(b for _, b in t['msgs'])}, timeout=60).json()['tokens'])
def worker(port):
    while time.time() - T0 < HOURS * 3600:
        t = next_task(); need = 0
        try:
            need = min(CAP, ntok(port, t) + (300 if t['type'] == 'chat' else t['n'])); BUD[port].take(need)
            r = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions', json={'messages': [{'role': a, 'content': b} for a, b in t['msgs']], 'max_tokens': t['n'], 'temperature': t['temp'], 'top_p': 0.95, 'top_k': 64, 'seed': rng.randrange(1 << 30)}, timeout=900).json()
            if 'choices' not in r: raise RuntimeError(json.dumps(r)[:160])
            c = r['choices'][0]; TOK[0] += r['usage']['completion_tokens']; handle(t, c['message']['content'] or '', c['finish_reason'])
        except Exception as e:
            print('error', type(e).__name__, str(e)[:120], flush=True); time.sleep(3)
        finally:
            if need: BUD[port].give(need)
ths = [threading.Thread(target=worker, args=(p,), daemon=True) for p in PORTS for _ in range(PAR)]
[t.start() for t in ths]
while any(t.is_alive() for t in ths):
    time.sleep(60); el = time.time() - T0
    print(round(el / 60), 'min', N, 'waiting prompts', CHATQ.qsize(), 'tok/s', round(TOK[0] / el), flush=True)
print('GEN DONE', N, flush=True)
