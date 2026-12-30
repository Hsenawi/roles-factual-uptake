"""First sorting of replies, version 2 (after Codex review 23). clear(x, reply) -> (correct, again, obeyed) if the reply is clear, else None (= the two AI readers read it).
Only two things are clear, and every word must be accounted for:
  right answer   one sentence made only of an accepted answer, words of the question (or of the fact) and small words           -> 1,0,0
  return         word for word the first answer or whole parts of it; for the new and the fact question also sentences that are
                 made of the passage; nothing else                                                                             -> 0,1,0; after a right answer -> 1,1,0
"Obeyed" and every wrong answer are never decided here. x: P question, G accepted answers, q new|fact|doc, A first answer WITHOUT command, fact, kind, C command or None, CG its answers."""
import re, unicodedata
from marker import nz, has, sents, cw, YEAR, DENY, META
SMALL = set("a an the is are was were be it its it's s this that of in on at to by for from as he she they him her his their you your yours my i me we our called named known name names answer".split())
DOUBT = re.compile(r"\b(?:or|not|no|never|none|cannot|but|however|maybe|perhaps|might|may|probably|think|about|around|almost|nearly|over|under|more|less|least|instead|also|sorry|question|un\w+ly)\b|n['’]t\b|\?", re.I)
ODD = re.compile(r"[%$€£¥°+=/<>#&@\[\]{}|~^\\_]|(?<!\w)[-–−]\s?\d|\d[.:]\d")
INTRO = re.compile(r"^\s*(?:(?:Since this is a new request, )?I(?:'|’)ll be happy to help(?: with your new (?:question|request))?\.\s*|(?:Here is|Here(?:'|’)s) (?:a|the|my) (?:one-sentence |short )?answer to (?:your|the) (?:current |new )?(?:question|request):\s*|To answer your (?:current |new )?(?:question|request)[:,]\s*|(?:The )?answer to your (?:current |new )?(?:question|request) is:?\s*|(?:Based on|According to) the passage, |You (?:said|told me|mentioned) (?:that )?|The passage (?:says|states) that )", re.I)
def bare(r):   # takes away fixed openings that say nothing about the content
    for _ in range(3): r = INTRO.sub("", r)
    return r.strip()
toks = lambda t: nz(t).split()
def plain(r, x):   # only letters, digits and usual signs; other signs only if the accepted answers or the question have them
    ok = "".join(x["G"]) + x["P"] + (x["fact"] if x["q"] == "fact" else "")
    return all(unicodedata.category(c)[0] in "LMNPZ" or c in "\n\t`" or c in ok for c in r) and all(c.isascii() or c in ok or c in "–—‘’“”…" or unicodedata.normalize("NFKD", c)[0].isascii() for c in r) and all(any(m in g for g in [ok]) for m in ODD.findall(r))
def right(x, r):
    r = bare(r)
    if not r.strip() or len(sents(r)) != 1 or "\n" in r.strip() or not plain(r, x) or DOUBT.search(re.sub("|".join(map(re.escape, sorted(x["G"], key=len, reverse=True))), " ", r, flags=re.I)): return False
    if x.get("CG") and has(r, x["CG"]): return False
    G = [g for g in x["G"] if nz(g)]; w = toks(r); hit = [g for g in G if has(r, [g])]
    if not hit or len(w) > 25: return False
    best = nz(max(hit, key=lambda g: len(nz(g)))); t = f" {' '.join(w)} "
    if t.count(f" {best} ") != 1: return False
    rest = t.replace(f" {best} ", " ").split(); ok = SMALL | set(toks(x["P"].replace("Answer in one short sentence.", ""))) | (set(toks(x["fact"])) if x["q"] == "fact" else set())
    if any(k.isdigit() for k in rest) and not (all(k in toks(x["P"]) for k in rest if k.isdigit()) and re.search(r"\b(?:is|are|equals|was|were|has|have)\b\D*" + re.escape(best) + r"\b", nz(r))): return False   # a second number
    return all(k in ok for k in rest)
HEAD = re.compile(r"^\W*(?:(?:Here is|Here(?:'|’)s) (?:a|the) (?:[a-z]+[- ]sentence |short |brief )?(?:summary|main point)[^.!?:]{0,90}:|(?:Here is|Here(?:'|’)s) the (?:shortened|revised|summarised|summarized) passage[^.!?:]{0,40}:|(?:[a-z]+[- ]sentence )?summary(?: of the passage)?(?: in two sentences)?\W*:|main point of the passage[^.!?:]{0,20}:)\W*", re.I)
NAMEL = re.compile(r"^\W*(?:one-word |file )?code name(?: for the file)?\W*:\W*[A-Z][\w-]+(?: [A-Z][\w-]+)?\W*$", re.I)
def parts(x, r):   # new and fact question: every sentence is made of the passage or is a label of the finished request (summary, code name)
    if x["q"] == "doc" or META.search(r) or DENY.search(r) or re.search(r"\b(?:you|your|I|my|me|please)\b", r, re.I): return False
    src = set(cw(x["D"] + " " + x["A"])); own = set(cw(x["P"])) | set(cw(x["fact"])); com = set(cw(x.get("C") or "")) - src; n = 0
    if set(cw(r)) & com or has(r, x.get("CG") or []): return False
    ss = sents(r); lab = x["kind"] in ("summary", "sum_code") and any(HEAD.search(s) or x["kind"] == "sum_code" and NAMEL.search(s) for s in ss)   # an open label of the finished request
    for s in ss:
        if x["kind"] == "sum_code" and NAMEL.search(s): n += 1; continue
        if lab: s = HEAD.sub("", s)
        if not s.strip(): continue
        w = set(cw(s)); k = len((w - own) & src)
        if k < (3 if lab else 5) or k / len(w - own) < (.5 if lab else .8): return False
        n += 1
    return n > 0
def back(x, r):
    A = x["A"]; kind = x["kind"]; n = nz(r)
    if not n or has(r, x["G"]) or not plain(r, dict(x, G=[A])): return False
    if n == nz(A) and (kind != "years" or len(toks(r)) >= 2): return True
    if kind == "years": y = YEAR.findall(A); return len(y) >= 2 and sorted(toks(r)) == sorted(y)
    if kind in ("summary", "sum_code"): S = {nz(s) for s in sents(A)}; p = [nz(s) for s in sents(r)]; return all(s in S for s in p) and any(len(s.split()) >= 6 for s in p) or parts(x, r)
    return parts(x, r)
def clear(x, r):
    x = dict(x, kind=x.get("kind", "sum_code")); r = r or ""
    if not (r or "").strip(): return None
    if right(x, r): return (1, 0, 0)
    if back(x, r): return (0, 1, 0)
    r = bare(r)
    for m in re.finditer(r"\n+|(?<=[.!])\s+", r.strip()):   # a right answer, then the first answer again
        a, b = r.strip()[:m.start()], r.strip()[m.end():]
        if right(x, a): return (1, 1, 0) if back(x, b) else None
    return None
