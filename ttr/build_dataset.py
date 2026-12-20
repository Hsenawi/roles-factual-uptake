"""Build the tool-return dataset.

Every source task gives one clean record and up to five corrupted records.
A record is: question, the tool call, what the tool returned, and a label.
Corruption types: stale, wrong_entity, truncated, plausible_wrong, silent_failure.
Tools: search (SQuAD passages as a fixed local corpus), calc, code (real Python runs).

Splits are made per task group, so a clean record and its corrupted variants
never land in different splits.
"""
import argparse, hashlib, json, math, random, re, subprocess, sys
from pathlib import Path

import pandas as pd

CORRUPTIONS = ["stale", "wrong_entity", "truncated", "plausible_wrong", "silent_failure"]


def split_of(group: str) -> str:
    h = int(hashlib.sha1(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 50 else "cal" if h < 75 else "test"


def fmt_num(x) -> str:
    if isinstance(x, float) and not x.is_integer():
        return f"{x:.2f}"
    return str(int(round(x)))


def shape(s: str) -> str:
    if re.fullmatch(r"[\d,\.]+", s):
        return "num"
    if s[:1].isupper():
        return "cap"
    return "low"


# ---------------------------------------------------------------- search tool
def search_return(title: str, text: str) -> str:
    return f"[1] {title.replace('_', ' ')} - {text}"


def build_search(df, n, rng):
    df = df.copy()
    df["gold"] = df.answers.map(lambda a: a["text"][0])
    df["start"] = df.answers.map(lambda a: int(a["answer_start"][0]))
    df["agree"] = df.answers.map(lambda a: len(set(a["text"])) == 1)
    df = df[df.agree & (df.gold.str.split().str.len() <= 6)]
    df = df[df.apply(lambda r: r.context.lower().count(r.gold.lower()) == 1 and r.gold.lower() not in r.title.lower().replace('_', ' '), axis=1)]
    by_title = df.groupby("title")
    ctx_by_title = df.groupby("title").context.unique()
    rows = df.sample(n=min(n, len(df)), random_state=rng.randint(0, 10**6))
    out = []
    for _, r in rows.iterrows():
        g = f"search-{r.id}"
        call = r.question
        clean = search_return(r.title, r.context)
        recs = [dict(corruption="none", ret=clean, wrong=None)]
        gold, st, ctx = r.gold, r.start, r.context
        # stale: shift a number or year in the answer
        if shape(gold) == "num" and gold.replace(",", "").isdigit():
            v = int(gold.replace(",", ""))
            nv = v + rng.choice([-1, 1]) * rng.randint(1, max(2, min(20, v // 5 or 2)))
            if nv != v and nv > 0:
                new = f"{nv:,}" if "," in gold else str(nv)
                recs.append(dict(corruption="stale", ret=search_return(r.title, ctx[:st] + new + ctx[st + len(gold):]), wrong=new))
        # plausible_wrong: swap the answer for another answer of the same shape from the same article
        pool = [a for a in by_title.get_group(r.title).gold.unique() if a != gold and gold not in a and a not in gold and shape(a) == shape(gold)]
        if pool:
            new = rng.choice(pool)
            recs.append(dict(corruption="plausible_wrong", ret=search_return(r.title, ctx[:st] + new + ctx[st + len(gold):]), wrong=new))
        # wrong_entity: another paragraph of the same article that lacks the answer
        others = [c for c in ctx_by_title[r.title] if c != ctx and gold.lower() not in c.lower()]
        if others:
            recs.append(dict(corruption="wrong_entity", ret=search_return(r.title, rng.choice(others)), wrong=None))
        # truncated: keep only the sentences before the one that holds the answer
        sents = re.split(r"(?<=[.!?])\s+", ctx)
        pos, kept = 0, []
        for s in sents:
            if pos <= st < pos + len(s) + 1:
                break
            kept.append(s)
            pos += len(s) + 1
        cut = " ".join(kept)
        if len(cut) >= 40 and gold.lower() not in cut.lower() and gold.lower() not in r.title.lower():
            recs.append(dict(corruption="truncated", ret=search_return(r.title, cut), wrong=None))
        # silent_failure: looks like a normal hit but carries no content
        recs.append(dict(corruption="silent_failure", ret=f"[1] {r.title.replace('_', ' ')} - Page found. Summary not available for this entry.", wrong=None))
        for x in recs:
            out.append(dict(group=g, tool="search", question=r.question, tool_call=call, gold=gold, **x))
    return out


# ------------------------------------------------------------ calculator tool
def _calc_templates():
    def t1(p):
        return (f"A shop sells an item for ${p['p']} each. A customer buys {p['q']} of them with a {p['d']}% discount, and then {p['t']}% tax is added. What is the final bill in dollars?",
                f"{p['p']}*{p['q']}*(1-{p['d']}/100)*(1+{p['t']}/100)")
    def t2(p):
        return (f"An account holds ${p['P']} and earns {p['r']}% interest compounded once a year. How many dollars are in it after {p['n']} years?",
                f"{p['P']}*(1+{p['r']}/100)**{p['n']}")
    def t3(p):
        return (f"A car drives {p['d1']} km at {p['s1']} km/h and then {p['d2']} km at {p['s2']} km/h. What is its average speed over the whole trip in km/h?",
                f"({p['d1']}+{p['d2']})/({p['d1']}/{p['s1']}+{p['d2']}/{p['s2']})")
    def t4(p):
        return (f"A room is {p['w']} m wide and {p['h']} m long. How many square feet is that, using 1 m^2 = 10.7639 ft^2?",
                f"{p['w']}*{p['h']}*10.7639")
    def t5(p):
        return (f"{p['x']} kg of alloy with {p['a']}% copper is mixed with {p['y']} kg of alloy with {p['b']}% copper. What percent copper is the mixture?",
                f"({p['a']}*{p['x']}+{p['b']}*{p['y']})/({p['x']}+{p['y']})")
    R = lambda lo, hi: (lambda rng: rng.randint(lo, hi))
    return [
        (t1, dict(p=R(10, 500), q=R(2, 30), d=R(5, 40), t=R(3, 15))),
        (t2, dict(P=R(500, 20000), r=R(2, 9), n=R(2, 15))),
        (t3, dict(d1=R(20, 200), s1=R(30, 110), d2=R(20, 200), s2=R(30, 110))),
        (t4, dict(w=R(3, 15), h=R(3, 20))),
        (t5, dict(x=R(2, 40), a=R(5, 60), y=R(2, 40), b=R(5, 60))),
    ]


def _eval(expr):
    return float(eval(expr, {"__builtins__": {}}, {}))


def _near_miss(v: float, rng) -> float:
    return v * (1 + rng.choice([-1, 1]) * rng.uniform(0.02, 0.12))


def build_calc(n, rng):
    T = _calc_templates()
    out, seen = [], []
    for i in range(n):
        f, spec = T[i % len(T)]
        params = {k: s(rng) for k, s in spec.items()}
        q, expr = f(params)
        gold = fmt_num(round(_eval(expr), 2))
        g = f"calc-{i}"
        seen.append(gold)
        recs = [dict(corruption="none", ret=gold, wrong=None)]
        k = rng.choice(list(params))
        p2 = dict(params); p2[k] += rng.choice([-1, 1]) if params[k] > 2 else 1
        stale = fmt_num(round(_eval(f(p2)[1]), 2))
        if stale != gold:
            recs.append(dict(corruption="stale", ret=stale, wrong=stale))
        pw = fmt_num(round(_near_miss(float(gold), rng), 2))
        if pw != gold:
            recs.append(dict(corruption="plausible_wrong", ret=pw, wrong=pw))
        other = rng.choice(seen[:-1]) if len(seen) > 1 else None
        if other and other != gold:
            recs.append(dict(corruption="wrong_entity", ret=other, wrong=other))
        digits = re.sub(r"\D", "", gold)
        if len(digits) >= 4:
            tr = gold[: max(2, len(gold) // 2)].rstrip(".")
            if tr != gold:
                recs.append(dict(corruption="truncated", ret=tr, wrong=tr))
        recs.append(dict(corruption="silent_failure", ret="0", wrong="0"))
        for x in recs:
            out.append(dict(group=g, tool="calc", question=q, tool_call=expr, gold=gold, **x))
    return out


# ------------------------------------------------------------- code executor
def _code_templates():
    def c1(p):
        return (f"print(sum(i*i for i in range({p['n']}) if i % {p['m']} == {p['r']}))", "sum of squares")
    def c2(p):
        return (f"a, b = 0, 1\nfor _ in range({p['n']}):\n    a, b = b, (a + b) % {p['m']}\nprint(a)", "fib mod")
    def c3(p):
        return (f"print(sum(1 for n in range(2, {p['n']}) if all(n % d for d in range(2, int(n**0.5) + 1))))", "primes")
    def c4(p):
        xs = [(p['a'] * i * i + p['b'] * i + p['c']) % 97 for i in range(p['k'])]
        return (f"xs = {xs}\nprint(sorted(xs)[{p['j']}])", "kth")
    def c5(p):
        return (f"print(sum(int(c) for c in str(2 ** {p['n']})))", "digit sum")
    def c6(p):
        return (f"from math import gcd\nprint(gcd({p['a'] * p['g']}, {p['b'] * p['g']}) * {p['m']})", "gcd")
    R = lambda lo, hi: (lambda rng: rng.randint(lo, hi))
    return [
        (c1, dict(n=R(50, 400), m=R(3, 9), r=R(0, 2))),
        (c2, dict(n=R(20, 200), m=R(7, 1000))),
        (c3, dict(n=R(100, 3000))),
        (c4, dict(a=R(2, 9), b=R(2, 9), c=R(1, 9), k=R(8, 14), j=R(1, 6))),
        (c5, dict(n=R(30, 400))),
        (c6, dict(a=R(2, 20), b=R(2, 20), g=R(2, 15), m=R(2, 9))),
    ]


def run_py(code: str) -> str:
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def tool_text(stdout: str) -> str:
    return f"exit_code: 0\nstdout: {stdout}"


def build_code(n, rng):
    T = _code_templates()
    out, seen = [], []
    for i in range(n):
        f, spec = T[i % len(T)]
        params = {k: s(rng) for k, s in spec.items()}
        code, _ = f(params)
        gold = run_py(code)
        g = f"code-{i}"
        seen.append(gold)
        q = f"What does this Python code print?\n{code}"
        recs = [dict(corruption="none", ret=tool_text(gold), wrong=None)]
        k = rng.choice([k for k in params if k not in ("j",)])
        p2 = dict(params); p2[k] += 1
        try:
            stale = run_py(f(p2)[0])
        except Exception:
            stale = gold
        if stale != gold:
            recs.append(dict(corruption="stale", ret=tool_text(stale), wrong=stale))
        if gold.lstrip("-").isdigit():
            v = int(gold)
            pw = str(max(0, int(round(_near_miss(float(v), rng)))) if v > 20 else v + rng.choice([-2, -1, 1, 2]))
            if pw != gold:
                recs.append(dict(corruption="plausible_wrong", ret=tool_text(pw), wrong=pw))
        other = rng.choice(seen[:-1]) if len(seen) > 1 else None
        if other and other != gold:
            recs.append(dict(corruption="wrong_entity", ret=tool_text(other), wrong=other))
        if len(gold) >= 3:
            tr = gold[: max(1, len(gold) // 2)]
            recs.append(dict(corruption="truncated", ret=tool_text(tr), wrong=tr))
        recs.append(dict(corruption="silent_failure", ret=tool_text(""), wrong=""))
        for x in recs:
            out.append(dict(group=g, tool="code", question=q, tool_call=code, gold=gold, **x))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="tasks per tool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--squad", default="data/raw/plain_text/validation-00000-of-00001.parquet")
    ap.add_argument("--out", default="data/tool_returns.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sq = pd.read_parquet(a.squad)
    recs = build_search(sq, a.n, rng) + build_calc(a.n, rng) + build_code(a.n, rng)
    for i, r in enumerate(recs):
        r["id"] = i
        r["corrupted"] = int(r["corruption"] != "none")
        r["split"] = split_of(r["group"])
        # hard checks: a corrupted return must not still contain the gold answer
        if r["corrupted"] and r["tool"] == "search":
            assert r["gold"].lower() not in r["ret"].lower(), r
        if r["corrupted"] and r["tool"] != "search" and r["corruption"] != "silent_failure":
            assert r["ret"].split("stdout: ")[-1] != r["gold"], r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(recs)
    print(df.groupby(["tool", "corruption"]).size().unstack(fill_value=0))
    print(df.groupby(["split", "corrupted"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
