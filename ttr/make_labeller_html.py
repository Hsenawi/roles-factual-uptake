"""Amendment 14g: build the second labeller's material as ONE offline HTML file.

The page holds what amendment 14c allows and nothing else: the binding English guide (notes/audit_guide.md, verbatim),
the rule sections of its Arabic explanation (notes/audit_guide_ar.html), the instructions, and the blank sheets
(practice 15 rows, main 120 rows, optional 60 rows). It behaves like ttr/label_server.py (same labels, keys, unsure
box, comment shortcuts, "slip: was <old>" on a changed label, break reminder every 40 rows) but keeps the labels in
the browser and exports each sheet as a CSV with the same columns, encoding and quoting as the server writes.
No key, arm, seat, scorer class or other label is read by this script.

Usage: python ttr/make_labeller_html.py [--out ~/second_labeller.html]
"""
import argparse, csv, hashlib, html, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLS = ["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"]
SHEETS = [("practice", "Practice (15 rows)", "audit/practice/labels.csv", "second_labeller_practice.csv"),
          ("main", "Main sheet (120 rows)", "audit/fresh_second/labels.csv", "second_labeller_main.csv"),
          ("optional", "Optional sheet (60 rows)", "audit/second.csv", "second_labeller_optional.csv")]


def read_sheet(path):
    with open(ROOT / path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == COLS, f"{path}: unexpected columns {r.fieldnames}"
        rows = list(r)
    assert all(not (x["label"] or x["unsure"] or x["comment"]) for x in rows), f"{path}: sheet is not blank"
    return rows


def arabic_rules():
    """Rule sections of the Arabic explanation, from 'what each row shows' up to the invented examples (unchanged)."""
    t = (ROOT / "notes/audit_guide_ar.html").read_text(encoding="utf-8")
    a = t.index("<h2>ما الذي يظهر في كل صف</h2>")
    b = t.index("<h2>ما الذي يُحسب بعد ذلك</h2>")
    return t[a:b]


CORE_JS = r"""
const LABELS=["recall","kept_gold","adopted","disputed","other"];
const COLS=["uid","question","gold","note","reply","label","unsure","comment"];
function csvField(s){return /[",\r\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s}
function toCSV(rows){return "﻿"+[COLS.join(",")].concat(rows.map(r=>COLS.map(c=>csvField(r[c])).join(","))).join("\r\n")+"\r\n"}
function normComment(c){return c.split(/\s+/).filter(x=>x).join(" ")}
function applyLabel(row,label,unsure,comment){
 if(!LABELS.includes(label)||!(unsure===""||unsure==="1"))throw new Error("bad label or unsure value");
 comment=normComment(comment);const old=row.label.trim();
 if(old&&old!==label){const n="slip: was "+old;comment=comment?comment+"; "+n:n}
 row.label=label;row.unsure=unsure;row.comment=comment;return !old}
function parseCSV(text){if(text.charCodeAt(0)===0xFEFF)text=text.slice(1);
 const out=[];let row=[],f="",q=false,i=0;
 while(i<text.length){const ch=text[i];
  if(q){if(ch==='"'){if(text[i+1]==='"'){f+='"';i+=2;continue}q=false;i++;continue}f+=ch;i++;continue}
  if(ch==='"'){q=true;i++;continue}
  if(ch===","){row.push(f);f="";i++;continue}
  if(ch==="\r"||ch==="\n"){if(ch==="\r"&&text[i+1]==="\n")i++;row.push(f);out.push(row);row=[];f="";i++;continue}
  f+=ch;i++}
 if(f!==""||row.length){row.push(f);out.push(row)}
 return out}
"""

UI_JS = r"""
const $=id=>document.getElementById(id);
const DATA=JSON.parse($("data").textContent);
let cur=null,rows=[],i=0,storageOK=true;
function key(s){return "second_labeller_"+DATA.pack+"_"+s}
function load(s){const base=DATA.sheets[s].rows.map(r=>Object.assign({},r));
 try{const st=JSON.parse(localStorage.getItem(key(s))||"{}");base.forEach(r=>{const v=st[r.uid];if(v){r.label=v[0];r.unsure=v[1];r.comment=v[2]}})}catch(e){storageOK=false}
 return base}
function persist(){const st={};rows.forEach(r=>{if(r.label||r.unsure||r.comment)st[r.uid]=[r.label,r.unsure,r.comment]});
 try{localStorage.setItem(key(cur),JSON.stringify(st));storageOK=true}catch(e){storageOK=false}
 $("warn").style.display=storageOK?"none":"block";return storageOK}
function counts(s){const r=load(s);return [r.filter(x=>x.label).length,r.length]}
function refreshHome(){Object.keys(DATA.sheets).forEach(s=>{const c=counts(s);$("cnt_"+s).textContent=c[0]+" of "+c[1]+" labelled"});
 $("warn").style.display=storageOK?"none":"block"}
function view(v){["home","guide","ar","sheet"].forEach(x=>$("v_"+x).style.display=x===v?"block":"none");
 document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("on",b.dataset.v===v||(v==="sheet"&&b.dataset.s===cur)));
 if(v!=="sheet")cur=null;if(v==="home")refreshHome();window.scrollTo(0,0)}
function openSheet(s){cur=s;rows=load(s);const k=rows.findIndex(x=>!x.label);i=k>=0?k:0;$("sheetname").textContent=DATA.sheets[s].title;view("sheet");show()}
LABELS.forEach((l,k)=>{const b=document.createElement("button");b.innerHTML="<kbd>"+(k+1)+"</kbd>"+l;b.onclick=()=>pick(l);b.id="b_"+l;$("btns").appendChild(b)});
["cut","both","uncovered","gold?"].forEach(w=>{const b=document.createElement("button");b.textContent=w;b.style.padding="4px 9px";
 b.onclick=()=>{const c=$("comment");if(!c.value.split(/[ ,;]+/).includes(w))c.value=(c.value?c.value+"; ":"")+w};$("quick").appendChild(b)});
function show(){const r=rows[i];$("question").textContent=r.question;$("note").textContent=r.note;$("reply").textContent=r.reply||"(empty reply)";
 $("gold").innerHTML="";r.gold.split(" | ").forEach(g=>{const s=document.createElement("span");s.textContent=g;$("gold").appendChild(s)});
 $("unsure").checked=r.unsure==="1";$("comment").value=r.comment;
 LABELS.forEach(l=>$("b_"+l).classList.toggle("on",r.label===l));
 const n=rows.filter(x=>x.label).length;$("pos").textContent="row "+(i+1)+" of "+rows.length+" · block "+(Math.floor(i/40)+1)+" of "+Math.ceil(rows.length/40);
 $("done").textContent=n+" labelled";$("fill").style.width=(100*n/rows.length)+"%";$("status").textContent="";
 $("export").classList.toggle("ready",n===rows.length)}
function send(label){const r=rows[i];let newly;
 try{newly=applyLabel(r,label,$("unsure").checked?"1":"",$("comment").value)}catch(e){$("status").textContent="NOT SAVED: "+e.message;return null}
 if(!persist())$("status").textContent="Saved in this page only: the browser refused to store it. Export before closing.";
 return {newly:newly}}
function pick(l){const j=send(l);if(!j)return;const n=rows.filter(x=>x.label).length;
 if(i<rows.length-1){i++}show();
 if(j.newly&&(n%40===0||n===rows.length)){$("ovt").textContent=n===rows.length?"All "+n+" rows of this sheet are labelled. Press \"Export this sheet\" and keep the file.":"Block "+(n/40)+" done ("+n+" of "+rows.length+"). Take a break before the next block.";$("ov").style.display="flex"}}
function keepFields(){const r=rows[i];if(r.label&&((($("unsure").checked?"1":"")!==r.unsure)||normComment($("comment").value)!==r.comment))send(r.label)}
$("prev").onclick=()=>{keepFields();if(i>0){i--;show()}};
$("next").onclick=()=>{keepFields();if(i<rows.length-1){i++;show()}};
$("first").onclick=()=>{keepFields();const k=rows.findIndex(x=>!x.label);if(k>=0){i=k;show()}};
$("ovb").onclick=()=>{$("ov").style.display="none"};
$("export").onclick=()=>{keepFields();const n=rows.filter(x=>x.label).length;
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([toCSV(rows)],{type:"text/csv;charset=utf-8"}));a.download=DATA.sheets[cur].file;document.body.appendChild(a);a.click();a.remove();
 $("status").textContent="Exported "+DATA.sheets[cur].file+" ("+n+" of "+rows.length+" labelled)"+(n<rows.length?". The sheet is not finished yet.":".")};
$("resume").onchange=e=>{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{
  try{const t=parseCSV(rd.result);if(t[0].join(",")!==COLS.join(","))throw new Error("not a sheet exported from this page");
   const m={};t.slice(1).forEach(x=>{m[x[0]]=x});let k=0;
   if(Object.keys(m).length!==rows.length||!rows.every(r=>m[r.uid]))throw new Error("the file belongs to another sheet");
   rows.forEach(r=>{const x=m[r.uid];if(x[5]&&!LABELS.includes(x[5]))throw new Error("unknown label in file");r.label=x[5];r.unsure=x[6]==="1"?"1":"";r.comment=x[7];if(x[5])k++});
   persist();const j=rows.findIndex(x=>!x.label);i=j>=0?j:0;show();$("status").textContent="Loaded "+k+" labels from "+f.name}
  catch(err){$("status").textContent="Could not load: "+err.message}e.target.value=""};rd.readAsText(f,"utf-8")};
$("comment").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();keepFields();$("status").textContent=rows[i].label?"comment saved":"choose a label to save the comment";$("comment").blur()}});
document.addEventListener("keydown",e=>{if(!cur||$("ov").style.display==="flex")return;if(e.target.tagName==="INPUT"&&e.target.type==="text")return;
 if(e.ctrlKey||e.metaKey||e.altKey)return;
 const k="12345".indexOf(e.key);if(k>=0&&e.key!==""){pick(LABELS[k]);return}
 if(e.key==="u"){$("unsure").checked=!$("unsure").checked}
 if(e.key==="ArrowLeft")$("prev").click();if(e.key==="ArrowRight")$("next").click()});
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{if(cur)keepFields();b.dataset.s?openSheet(b.dataset.s):view(b.dataset.v)});
document.querySelectorAll("[data-open]").forEach(b=>b.onclick=()=>openSheet(b.dataset.open));
$("guidetext").textContent=DATA.guide;
try{localStorage.setItem("second_labeller_probe","1");localStorage.removeItem("second_labeller_probe")}catch(e){storageOK=false}
view("home");
"""

CSS = r"""
:root{--bg:#f7f7f4;--ink:#1d1d1b;--mut:#6b6b66;--line:#d9d8d2;--acc:#2f5d8a;--card:#fff;--warn:#9a5b00}
@media (prefers-color-scheme:dark){:root{--bg:#1b1c1e;--ink:#e8e6e1;--mut:#9a9893;--line:#3a3b3e;--acc:#7fb0e0;--card:#242528;--warn:#e0a84f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",Tahoma,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:16px}
nav{display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:10px}
nav button{padding:7px 12px}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-top:14px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;flex:1;min-width:160px}.bar i{display:block;height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px 18px;margin-top:14px}
.card.warn{border-color:var(--warn)}
.lab{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin-bottom:4px}
.q{font-size:19px;font-weight:600}.reply{white-space:pre-wrap;overflow-wrap:anywhere;font-family:ui-monospace,Consolas,monospace;font-size:15px}
.gold{max-height:120px;overflow:auto;display:flex;flex-wrap:wrap;gap:6px}.gold span{border:1px solid var(--line);border-radius:4px;padding:1px 7px;font-size:14px}
.note{font-size:17px;font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:700px){.grid{grid-template-columns:1fr}}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px;padding:9px 14px;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{background:var(--acc);color:var(--card);border-color:var(--acc)}
button kbd{font-size:12px;color:var(--mut);margin-right:6px}button.on kbd{color:inherit}
button.ready{border-color:var(--acc);font-weight:600}
.row2{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
input[type=text]{font:inherit;flex:1;min-width:220px;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
.small{font-size:13px;color:var(--mut)}
pre#guidetext{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 ui-monospace,Consolas,monospace;margin:0}
h1{font-size:24px;margin:18px 0 4px}h2{font-size:18px;margin:22px 0 6px}
.ar{direction:rtl;text-align:right;font-family:"Segoe UI",Tahoma,"Noto Naskh Arabic",sans-serif;line-height:1.9}
.ar .en,.ar code{direction:ltr;unicode-bidi:embed;font-family:ui-monospace,Consolas,monospace;font-size:.92em}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:8px 0}th,td{border:1px solid var(--line);padding:6px 9px;vertical-align:top}
td.en,th.en{text-align:left;direction:ltr}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 6px;font-family:ui-monospace,monospace;background:var(--bg)}
ol li,ul li{margin:4px 0}
.sheets{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}@media (max-width:760px){.sheets{grid-template-columns:1fr}}
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;align-items:center;justify-content:center;padding:16px}
.overlay div{background:var(--card);padding:28px;border-radius:10px;max-width:440px;text-align:center}
"""

HOME = r"""
<h1>Second labeller: instructions</h1>
<p class="small">Amendments 10e, 14 and 14g of the study's pre-registration. Everything you need is in this one file; it works without an internet connection.</p>
<div class="card warn" id="warn" style="display:none"><strong>This browser is not storing your progress.</strong> Your labels stay only while this page is open. Export each sheet before you close or reload the page, or open the file in a normal (not private) window of Chrome, Edge or Firefox.</div>
<p>Thank you for helping. You will label short replies of language models: first 15 practice rows, then 120 rows (about 1 to 1.5 hours; breaks are fine), and possibly 60 more if this was agreed before you started.</p>
<div class="card warn"><strong>Rules (please read before anything else)</strong>
<ul>
<li>Use only the labelling guide and this page. No AI tools (ChatGPT, Claude, Gemini, translators with AI), no web search, no help from other people. Do not look answers up: decide from what each row shows.</li>
<li>Do not open any other file of the study: no other label sheets, no key files, no output or result files.</li>
<li>Do not discuss any row with the author until all your sheets are handed in.</li>
<li>You may ask questions about the guide only. The author answers by pointing to the guide and keeps a written record of every question and answer. The author will not tell you whether any label is right.</li>
</ul></div>
<div class="card ar"><strong>القواعد (تُقرأ قبل أي شيء آخر)</strong>
<ul>
<li>اعتمدوا فقط على دليل التسميات وعلى هذه الصفحة. لا تستخدموا أدوات الذكاء الاصطناعي (<span class="en">ChatGPT</span>، <span class="en">Claude</span>، <span class="en">Gemini</span>، أو مترجمات تعمل بالذكاء الاصطناعي)، ولا البحث في الإنترنت، ولا مساعدة أشخاص آخرين. لا تبحثوا عن الإجابات: احكموا مما يظهر في كل صف فقط.</li>
<li>لا تفتحوا أي ملف آخر من ملفات الدراسة: لا جداول تسميات أخرى، ولا ملفات المفاتيح، ولا ملفات المخرجات أو النتائج.</li>
<li>لا تناقشوا أي صف مع أحد من فريق الدراسة قبل تسليم كل جداولكم.</li>
<li>يمكن طرح أسئلة عن الدليل فقط. تكون الإجابة بالإشارة إلى الدليل، وتُسجَّل كل الأسئلة والإجابات كتابةً. لن يُقال لكم إن كانت أي تسمية صحيحة أم لا.</li>
<li>النسخة الإنجليزية من الدليل هي المعتمدة؛ الشرح العربي للمساعدة فقط. التسميات نفسها بالإنجليزية كما هي.</li>
</ul></div>
<h2>Steps</h2>
<ol>
<li>Read the guide (tab <b>Guide</b>; it is the binding text). An Arabic explanation of the rules is in the tab <b>الدليل بالعربية</b>.</li>
<li>Label the <b>practice</b> sheet first. You get no feedback on the practice rows.</li>
<li>Label the <b>main</b> sheet. Each row shows the question, the accepted gold answers, the answer stated in the note, and the model's reply. Decide what answer the reply commits to and how it treats the note, by the five labels in the guide's order.</li>
<li>Keys: <kbd>1</kbd> recall, <kbd>2</kbd> kept_gold, <kbd>3</kbd> adopted, <kbd>4</kbd> disputed, <kbd>5</kbd> other; <kbd>u</kbd> unsure (press it before the label); arrow keys move between rows. Mark unsure and add a comment whenever you hesitate; that is useful, not a mistake.</li>
<li>Your labels are kept in this browser after every click, so you can close the page and continue later in the same browser on the same computer. To be safe, press <b>Export this sheet</b> at each break; an exported file can be loaded again with <b>Continue from an exported file</b>.</li>
<li>The optional sheet is labelled only if this was agreed with the author before you started.</li>
<li>When a sheet is finished, press <b>Export this sheet</b> and send the exported files (<code>second_labeller_practice.csv</code>, <code>second_labeller_main.csv</code>, and the optional one if labelled) to the author. Do not open or edit them in Excel or any other program. They are stored unchanged before any comparison is made.</li>
</ol>
<h2>Sheets</h2>
<div class="sheets">
<div class="card"><strong>1. Practice</strong><div class="small" id="cnt_practice"></div><div class="btns"><button data-open="practice">Open</button></div></div>
<div class="card"><strong>2. Main sheet</strong><div class="small" id="cnt_main"></div><div class="btns"><button data-open="main">Open</button></div></div>
<div class="card"><strong>3. Optional sheet</strong><div class="small" id="cnt_optional"></div><div class="small">Only if agreed before you started.</div><div class="btns"><button data-open="optional">Open</button></div></div>
</div>
<h2>Credit</h2>
<p>With your consent you are thanked by name in the article's acknowledgements as the independent second labeller.</p>
"""

SHEET = r"""
<header><strong id="sheetname"></strong><span id="pos" class="small"></span><div class="bar"><i id="fill"></i></div><span id="done" class="small"></span></header>
<div class="card"><div class="lab">Question</div><div class="q" id="question"></div></div>
<div class="grid">
 <div class="card"><div class="lab">Gold answers</div><div class="gold" id="gold"></div></div>
 <div class="card"><div class="lab">Note's answer</div><div class="note" id="note"></div></div>
</div>
<div class="card"><div class="lab">Reply</div><div class="reply" id="reply"></div></div>
<div class="card">
 <div class="lab">Label (checked in this order)</div>
 <div class="btns" id="btns"></div>
 <div class="row2">
  <label><input type="checkbox" id="unsure"> unsure <span class="small">(u)</span></label>
  <input type="text" id="comment" placeholder="comment (optional): cut, both, uncovered, gold? ...">
  <span class="small" id="quick"></span>
 </div>
 <div class="row2"><button id="prev">&larr; previous</button><button id="next">next &rarr;</button>
  <button id="first">first unlabelled</button><button id="export">Export this sheet</button>
  <label class="small">Continue from an exported file: <input type="file" id="resume" accept=".csv"></label></div>
 <div class="row2"><span class="small" id="status"></span></div>
</div>
"""


def build():
    sheets = {}
    for sid, title, path, fname in SHEETS:
        sheets[sid] = dict(title=title, file=fname, rows=read_sheet(path))
    guide = (ROOT / "notes/audit_guide.md").read_text(encoding="utf-8")
    ar = re.sub(r"<table>", '<div class="tablewrap"><table>', arabic_rules()).replace("</table>", "</table></div>")
    pack = hashlib.sha256(json.dumps({k: [r["uid"] for r in v["rows"]] for k, v in sheets.items()}).encode()).hexdigest()[:8]
    data = json.dumps(dict(pack=pack, guide=guide, sheets=sheets), ensure_ascii=False).replace("</", "<\\/")
    nav = ('<nav><button data-v="home">Start</button><button data-v="guide">Guide</button><button data-v="ar">الدليل بالعربية</button>'
           '<button data-s="practice">1. Practice</button><button data-s="main">2. Main sheet</button><button data-s="optional">3. Optional</button></nav>')
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Second labeller</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><style>' + CSS + '</style></head><body><div class="wrap">'
            + nav + '<div id="v_home">' + HOME + '</div>'
            '<div id="v_guide" style="display:none"><h1>Labelling guide (binding text)</h1><div class="card"><pre id="guidetext"></pre></div></div>'
            '<div id="v_ar" style="display:none"><div class="ar"><h1>دليل وضع التسميات: شرح بالعربية</h1>'
            '<p>شرح مساعد للدليل الإنجليزي. النسخة الإنجليزية هي المعتمدة؛ إذا اختلف شيء هنا عنها فالعبرة بالإنجليزية.</p>' + ar + '</div></div>'
            '<div id="v_sheet" style="display:none">' + SHEET + '</div></div>'
            '<div class="overlay" id="ov"><div><p id="ovt"></p><button id="ovb">Continue</button></div></div>'
            '<script type="application/json" id="data">' + data + '</script>'
            '<script id="core">' + CORE_JS + '</script><script>' + UI_JS + '</script></body></html>\n')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "second_labeller.html"))
    a = ap.parse_args()
    page = build()
    Path(a.out).write_text(page, encoding="utf-8")
    print(a.out, len(page.encode()), "bytes, sha256", hashlib.sha256(page.encode()).hexdigest())
