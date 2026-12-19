"""Turn a blind rating sheet (human_eval.py export) into one offline HTML page. Each rater opens it, picks A / B / tie for every row and
downloads rater_<name>.csv, which goes into the same folder for `human_eval.py agreement`. Model names are not in the page.
Usage: python src/eval/rating_page.py results/human/<X>__vs__<Y>/sheet.csv   -> rate.html next to it"""
import csv, json, os, sys

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Rate the answers</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#191919}
main{max-width:1100px;margin:0 auto;padding:16px}.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;overflow-wrap:anywhere}
.t{white-space:pre-wrap;unicode-bidi:plaintext;text-align:start;font-family:system-ui,'Noto Naskh Arabic','Geeza Pro',Tahoma,sans-serif;line-height:1.9}
.ab{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}@media(max-width:700px){.ab{grid-template-columns:1fr}}
h2{font-size:15px;margin:0 0 6px}button{font:inherit;padding:10px 16px;border:1px solid #888;border-radius:8px;background:#fff;cursor:pointer}
.pick{display:flex;gap:8px;flex-wrap:wrap;position:sticky;bottom:0;background:#f4f4f2;padding:10px 0}.pick button{flex:1 1 90px}button[aria-pressed=true]{background:#1b64be;color:#fff;border-color:#1b64be}
button:disabled{opacity:.45}input{font:inherit;padding:8px;width:100%;border:1px solid #888;border-radius:8px}</style><main>
<p id="top"></p><div id="start" class="card"><h2>Your name</h2><input id="name" autocomplete="off"><p>For each question, read both answers and pick the better one. First check the language is right, then whether it is correct,
then how useful and natural it is. If they are equally good or equally bad, pick "Same". Don't discuss answers with the others until everyone has finished. Your choices are saved on this device.</p><button id="go">Start</button></div>
<div id="q" hidden><div class="card"><h2>Question</h2><div class="t" id="p"></div></div><div class="ab"><div class="card"><h2>Answer A</h2><div class="t" id="a"></div></div><div class="card"><h2>Answer B</h2><div class="t" id="b"></div></div></div>
<input id="note" placeholder="Note (optional): wrong fact, mixed language, repeats itself..."><div class="pick"><button data-v="A">A is better</button><button data-v="tie">Same</button><button data-v="B">B is better</button></div>
<p><button id="prev">Back</button> <button id="next">Next</button> <button id="save" disabled>Download my file</button></p></div></main><script>
const R=__ROWS__,ID=__ID__,$=i=>document.getElementById(i);let who='',i=0,S={};
const key=()=>ID+'|'+who,keep=()=>{try{localStorage.setItem(key(),JSON.stringify(S))}catch(e){}};
function show(){const r=R[i];$('p').textContent=r.prompt;$('a').textContent=r.a||'(empty answer)';$('b').textContent=r.b||'(empty answer)';$('note').value=(S[r.row]||{}).n||'';
 document.querySelectorAll('[data-v]').forEach(x=>x.setAttribute('aria-pressed',(S[r.row]||{}).v===x.dataset.v));const d=R.filter(r=>(S[r.row]||{}).v).length;
 $('top').textContent=`Question ${i+1} of ${R.length}, ${d} answered`;$('prev').disabled=i===0;$('next').disabled=i===R.length-1;$('save').disabled=d<R.length;}
$('go').onclick=()=>{who=$('name').value.trim().toLowerCase().replace(/[^a-z0-9]+/g,'_').replace(/^_+|_+$/g,'');if(!who){$('name').focus();return}try{S=JSON.parse(localStorage.getItem(key()))||{}}catch(e){S={}}
 i=Math.max(0,R.findIndex(r=>!(S[r.row]||{}).v));$('start').hidden=true;$('q').hidden=false;show()};
document.querySelectorAll('[data-v]').forEach(x=>x.onclick=()=>{const r=R[i].row;S[r]={...S[r],v:x.dataset.v};keep();if(i<R.length-1){i++;scrollTo(0,0)}show()});
$('note').oninput=()=>{const r=R[i].row;S[r]={...S[r],n:$('note').value};keep()};$('prev').onclick=()=>{i--;show()};$('next').onclick=()=>{i++;show()};
const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
window.csv=()=>'\ufeff'+[['row','better (A/B/tie)','notes'],...R.map(r=>[r.row,(S[r.row]||{}).v||'',(S[r.row]||{}).n||''])].map(l=>l.map(q).join(',')).join('\r\n')+'\r\n';
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv()],{type:'text/csv'}));a.download='rater_'+who+'.csv';a.click()};
</script></html>"""

def build(sheet):
    rows = [{"row": r["row"], "prompt": r["prompt"], "a": r["answer_A"], "b": r["answer_B"]} for r in csv.DictReader(open(sheet, encoding="utf-8-sig"))]
    out = os.path.join(os.path.dirname(os.path.abspath(sheet)), "rate.html")
    js = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    import hashlib
    page = PAGE.replace("__ID__", js(hashlib.sha1(js(rows).encode()).hexdigest()[:10])).replace("__ROWS__", js(rows))
    open(out, "w", encoding="utf-8").write(page)
    print(f"wrote {out} ({len(rows)} rows)")
    return out

if __name__ == "__main__":
    build(sys.argv[1])
