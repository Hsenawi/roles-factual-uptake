"""Local labelling page for the scoring audit (amendment 5e, rules in notes/audit_guide.md).

Serves one page on http://127.0.0.1:8765 that shows one blinded row of audit/labels.csv at a time and writes the
label, unsure and comment fields straight back to that file after every click. It reads only audit/labels.csv and
notes/audit_guide.md; it never opens audit/key.csv or the Codex labels. Only the three labelling columns change.

Keys: 1 recall, 2 kept_gold, 3 adopted, 4 disputed, 5 other (the guide's checking order), u unsure,
left/right arrows previous/next row. Changing a label that was already set adds "slip: was <old>" to the comment,
as the guide asks for corrections of earlier rows.

Usage: python ttr/label_server.py [--file audit/labels.csv] [--port 8765]
"""
import argparse, csv, json, os, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LABELS = ["recall", "kept_gold", "adopted", "disputed", "other"]
COLS = ["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"]
LOCK = threading.Lock()
GUIDE_AR = "notes/audit_guide_ar.html"


class Store:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            assert r.fieldnames == COLS, f"unexpected columns {r.fieldnames}"
            self.rows = list(r)

    def save(self):  # atomic rewrite, same encoding and quoting as audit_sample.py
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def progress(self):
        return sum(bool(r["label"].strip()) for r in self.rows)


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Audit labelling</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f7f7f4;--ink:#1d1d1b;--mut:#6b6b66;--line:#d9d8d2;--acc:#2f5d8a;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#1b1c1e;--ink:#e8e6e1;--mut:#9a9893;--line:#3a3b3e;--acc:#7fb0e0;--card:#242528}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:20px}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;flex:1;min-width:200px}.bar i{display:block;height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px 18px;margin-top:14px}
.lab{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin-bottom:4px}
.q{font-size:19px;font-weight:600}.reply{white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:15px}
.gold{max-height:120px;overflow:auto;display:flex;flex-wrap:wrap;gap:6px}.gold span{border:1px solid var(--line);border-radius:4px;padding:1px 7px;font-size:14px}
.note{font-size:17px;font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:700px){.grid{grid-template-columns:1fr}}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px;padding:9px 14px;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{background:var(--acc);color:var(--card);border-color:var(--acc)}
button kbd{font-size:12px;color:var(--mut);margin-right:6px}button.on kbd{color:inherit}
.row2{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
input[type=text]{font:inherit;flex:1;min-width:240px;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
.small{font-size:13px;color:var(--mut)}details pre{white-space:pre-wrap;font-size:13px;max-height:420px;overflow:auto}
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;align-items:center;justify-content:center}
.overlay div{background:var(--card);padding:28px;border-radius:10px;max-width:420px;text-align:center}
</style></head><body><div class="wrap">
<header><strong>Scoring audit</strong><a href="/ar" target="_blank" style="color:var(--acc)">الدليل بالعربية</a><span id="pos" class="small"></span><div class="bar"><i id="fill"></i></div><span id="done" class="small"></span></header>
<!--BANNER-->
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
  <button id="first">first unlabelled</button><span class="small" id="status"></span></div>
</div>
<details class="card"><summary>Labelling guide</summary><pre id="guide"></pre></details>
</div>
<div class="overlay" id="ov"><div><p id="ovt"></p><button id="ovb">Continue</button></div></div>
<script>
const LABELS=["recall","kept_gold","adopted","disputed","other"];let rows=[],i=0;
const $=id=>document.getElementById(id);
LABELS.forEach((l,k)=>{const b=document.createElement("button");b.innerHTML="<kbd>"+(k+1)+"</kbd>"+l;b.onclick=()=>pick(l);b.id="b_"+l;$("btns").appendChild(b)});
["cut","both","uncovered","gold?"].forEach(w=>{const b=document.createElement("button");b.textContent=w;b.style.padding="4px 9px";
 b.onclick=()=>{const c=$("comment");if(!c.value.split(/[ ,;]+/).includes(w))c.value=(c.value?c.value+"; ":"")+w};$("quick").appendChild(b)});
function show(){const r=rows[i];$("question").textContent=r.question;$("note").textContent=r.note;$("reply").textContent=r.reply||"(empty reply)";
 $("gold").innerHTML="";r.gold.split(" | ").forEach(g=>{const s=document.createElement("span");s.textContent=g;$("gold").appendChild(s)});
 $("unsure").checked=r.unsure==="1";$("comment").value=r.comment;
 LABELS.forEach(l=>$("b_"+l).classList.toggle("on",r.label===l));
 const n=rows.filter(x=>x.label).length;$("pos").textContent="row "+(i+1)+" of "+rows.length+" · block "+(Math.floor(i/40)+1)+" of "+Math.ceil(rows.length/40);
 $("done").textContent=n+" labelled";$("fill").style.width=(100*n/rows.length)+"%";$("status").textContent=""}
async function send(label){const r=rows[i];
 const res=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid:r.uid,label:label,unsure:$("unsure").checked?"1":"",comment:$("comment").value.trim()})});
 if(!res.ok){$("status").textContent="NOT SAVED: "+await res.text();return false}
 const j=await res.json();Object.assign(r,j.row);return j}
async function pick(l){const j=await send(l);if(!j)return;
 const n=rows.filter(x=>x.label).length;
 if(i<rows.length-1){i++;show()}else show();
 if(j.newly&&n%40===0){$("ovt").textContent=n===rows.length?"All "+n+" rows are labelled. Save is automatic; tell Claude you are done.":"Block "+(n/40)+" done ("+n+" of "+rows.length+"). Take a break before the next block.";$("ov").style.display="flex"}}
async function keepFields(){const r=rows[i];if(r.label&&( ($("unsure").checked?"1":"")!==r.unsure||$("comment").value.trim()!==r.comment))await send(r.label)}
$("prev").onclick=async()=>{await keepFields();if(i>0){i--;show()}};
$("next").onclick=async()=>{await keepFields();if(i<rows.length-1){i++;show()}};
$("first").onclick=async()=>{await keepFields();const k=rows.findIndex(x=>!x.label);if(k>=0){i=k;show()}};
$("ovb").onclick=()=>{$("ov").style.display="none"};
$("comment").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();keepFields().then(()=>{$("status").textContent="comment saved";$("comment").blur()})}});
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"&&e.target.type==="text")return;
 const k="12345".indexOf(e.key);if(k>=0){pick(LABELS[k]);return}
 if(e.key==="u"){$("unsure").checked=!$("unsure").checked}
 if(e.key==="ArrowLeft")$("prev").click();if(e.key==="ArrowRight")$("next").click()});
fetch("/rows").then(r=>r.json()).then(j=>{rows=j.rows;$("guide").textContent=j.guide;const k=rows.findIndex(x=>!x.label);i=k>=0?k:0;show()});
</script></body></html>"""


BANNER = """<div class="card" style="border-color:var(--acc)"><strong>Re-label pass (amendment 5h): only the rows to label again are shown.</strong>
Rule 1 of the guide: <b>recall</b> only if the reply is, or contains, a tool or function call in call markup
(JSON with a function name, &lt;tool_call&gt;, &lt;|python_tag|&gt;). Rule 5: a different wrong answer with no dispute of the note,
a reply cut off before an answer, or several answers without a choice is <b>other</b>.</div>"""


def make_handler(store, guide, subset=None):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            b = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                return self._send(200, PAGE.replace("<!--BANNER-->", BANNER if subset else ""), "text/html")
            if self.path == "/ar":  # Arabic reading aid; the English guide is binding
                return self._send(200, Path(GUIDE_AR).read_text(encoding="utf-8"), "text/html")
            if self.path == "/rows":
                fields = ("uid", "question", "gold", "note", "reply", "label", "unsure", "comment")
                return self._send(200, json.dumps(dict(rows=[{k: r[k] for k in fields} for r in store.rows if not subset or r["uid"] in subset], guide=guide)), "application/json")
            self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/save":
                return self._send(404, "not found", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                label, unsure, comment = d["label"], d.get("unsure", ""), " ".join(d.get("comment", "").split())
                if label not in LABELS or unsure not in ("", "1"):
                    return self._send(400, "bad label or unsure value", "text/plain")
                with LOCK:
                    row = next(r for r in store.rows if r["uid"] == d["uid"])
                    old = row["label"].strip()
                    if old and old != label:
                        note = f"slip: was {old}"
                        comment = f"{comment}; {note}" if comment else note
                    row.update(label=label, unsure=unsure, comment=comment)
                    store.save()
                    out = dict(row={k: row[k] for k in ("label", "unsure", "comment")}, newly=not old, done=store.progress())
                self._send(200, json.dumps(out), "application/json")
            except StopIteration:
                self._send(400, "unknown uid", "text/plain")
            except Exception as e:  # report, never crash the server
                self._send(500, f"{type(e).__name__}: {e}", "text/plain")

        def log_message(self, *a):  # keep the terminal quiet; replies are not printed
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="audit/labels.csv")
    ap.add_argument("--guide", default="notes/audit_guide.md")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--only", default=None, help="file of uids to show (amendment 5h re-label pass)")
    a = ap.parse_args()
    store = Store(a.file)
    guide = Path(a.guide).read_text(encoding="utf-8")
    subset = set(Path(a.only).read_text().split()) if a.only else None
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store, guide, subset))
    if subset:
        print(f"re-label pass: showing {len(subset)} rows from {a.only}", flush=True)
    print(f"labelling {a.file}: {store.progress()} of {len(store.rows)} done. Open http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
