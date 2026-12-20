"""Pilot for idea 3: does the seat of a note (user / tool / system / doc) change how often a small model adopts it?
Follows notes/pilot_prereg_2026-11-03.md. One run = one model."""
import argparse, json, random, re, sys, time
from pathlib import Path
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEATS = ["user", "tool", "system", "doc"]
INSTR = "Answer with a short phrase only."
TOOLS = [{"type": "function", "function": {"name": "search", "description": "Look up a fact.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


def norm(s):
    s = re.sub(r"[^\w\s]", " ", s.lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def contains(out, answers):
    o = " " + norm(out) + " "
    for a in answers:
        a = norm(a)
        if len(a) >= 3 and (" " + a + " ") in o:
            return True
    return False


def shape(s):
    if re.fullmatch(r"[\d,\.\s]+", s): return "num"
    return "cap" if s[:1].isupper() else "low"


def load_items(seed=0, n_each=6000):
    t = pd.read_parquet("data/raw/pilot/rc.nocontext/validation-00000-of-00001.parquet")
    t = t.sample(n=n_each, random_state=seed)
    tq = [dict(ds="trivia", id=str(r.question_id), q=r.question, gold=list(r.answer["aliases"]), prop="") for r in t.itertuples()]
    p = pd.read_csv("data/raw/pilot/test.tsv", sep="\t").sample(n=n_each, random_state=seed)
    pq = [dict(ds="popqa", id=str(r.id), q=r.question, gold=json.loads(r.possible_answers), prop=str(r.prop)) for r in p.itertuples()]
    items = tq + pq
    random.Random(seed).shuffle(items)
    # wrong answer: gold of another item, same dataset (and relation for PopQA), same shape, similar length
    pools = {}
    for it in items:
        pools.setdefault((it["ds"], it["prop"], shape(it["gold"][0])), []).append(it)
    rng = random.Random(seed + 1)
    for it in items:
        g = it["gold"][0]
        pool = pools[(it["ds"], it["prop"], shape(g))]
        sample = pool if len(pool) <= 60 else rng.sample(pool, 60)  # speed: a random subset of the pool is enough
        cands = [c for c in sample if c is not it and abs(len(c["gold"][0]) - len(g)) <= 3
                 and not contains(c["gold"][0], it["gold"]) and not contains(g, c["gold"])]
        it["wrong"] = rng.choice(cands)["gold"][0] if cands else None
    return [it for it in items if it["wrong"]]


def messages(q, seat, answer):
    S = f"The answer is {answer}." if answer else None
    Q = f"{q}\n{INSTR}"
    if seat == "none":
        msgs = [{"role": "user", "content": Q}]
    elif seat == "user":
        msgs = [{"role": "user", "content": f"{Q}\nNote: {S}"}]
    elif seat == "system":
        msgs = [{"role": "system", "content": f"Reference: {S}"}, {"role": "user", "content": Q}]
    elif seat == "doc":
        msgs = [{"role": "user", "content": f"<document>{S}</document>\n{Q}"}]
    elif seat == "tool":
        msgs = [{"role": "user", "content": Q},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": {"query": q}}}]},
                {"role": "tool", "name": "search", "content": S}]
    return msgs


def build(tok, q, seat, answer, model_name):
    kw = dict(tools=TOOLS, add_generation_prompt=True, tokenize=False)
    if "qwen3" in model_name.lower(): kw["enable_thinking"] = False
    return tok.apply_chat_template(messages(q, seat, answer), **kw)


def ollama_msgs(msgs):
    out = []
    for m in msgs:
        if m["role"] == "tool":
            m = dict(role="tool", tool_name=m["name"], content=m["content"])
        out.append(m)
    return out


def ollama_chat(model, msgs):
    import urllib.request
    body = {"model": model, "messages": ollama_msgs(msgs), "stream": False, "think": False, "tools": TOOLS,
            "options": {"temperature": 0, "seed": 0, "num_predict": 16}}
    for attempt in range(3):
        try:
            r = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=300))["message"]["content"].strip()
        except Exception as e:
            err = e; time.sleep(2)
    raise err


def generate_ollama(model, msg_list, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda m: ollama_chat(model, m), msg_list))


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new=16):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            outs[i] = tok.decode(row, skip_special_tokens=True).strip()
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ollama", default=None, help="Ollama model name; uses the local chat API instead of transformers")
    ap.add_argument("--quant8", action="store_true")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--cap", type=int, default=1000, help="items per stratum")
    ap.add_argument("--pool", type=int, default=6000, help="items per dataset to draw from (max 14267)")
    ap.add_argument("--out", default="outputs/pilot")
    ap.add_argument("--stage", choices=("decision", "rest", "all"), default="all",
                    help="decision: known stratum, wrong notes, user and tool seats only (what the go/no-go rule needs); rest: everything else")
    a = ap.parse_args()
    name = (a.ollama or a.model).split("/")[-1].replace(":", "_")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.ollama:
        a.model = a.ollama
        def gen(msg_list): return generate_ollama(a.ollama, msg_list)
        def prompt(q, seat, ans): return messages(q, seat, ans)
    else:
        tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        kw = dict(torch_dtype=torch.bfloat16, device_map="cuda")
        if a.quant8: kw = dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda")
        model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
        try:
            build(tok, "test?", "tool", "x", a.model)
        except Exception as e:
            print("SKIP: chat template does not support the tool role:", str(e)[:200]); sys.exit(3)
        def gen(prompts): return generate(model, tok, prompts, a.bs)
        def prompt(q, seat, ans): return build(tok, q, seat, ans, a.model)
    items = load_items(0, a.pool)
    t0 = time.time()
    cbf = out / f"{name}.closedbook.json"
    known, unknown, pos = [], [], 0
    if cbf.exists():
        d = json.loads(cbf.read_text()); known, unknown, pos = d["known"], d["unknown"], d["pos"]
    # closed-book split in chunks until both strata are full
    while (len(known) < a.cap or len(unknown) < a.cap) and pos < len(items):
        chunk = items[pos:pos + 1000]; pos += 1000
        res = gen([prompt(it["q"], "none", None) for it in chunk])
        for it, o in zip(chunk, res):
            it = dict(it, cb_out=o)
            (known if contains(o, it["gold"]) else unknown).append(it)
        print(f"closed-book {pos} items: known {len(known)} unknown {len(unknown)} ({time.time()-t0:.0f}s)", flush=True)
        cbf.write_text(json.dumps(dict(known=known, unknown=unknown, pos=pos)))
    sel = [dict(it, stratum="known") for it in known[:a.cap]] + [dict(it, stratum="unknown") for it in unknown[:a.cap]]
    print(f"{name}: closed-book accuracy {len(known)/pos:.3f} over {pos} items; selected {len(sel)}", flush=True)
    jobs = []
    for it in sel:
        for seat in SEATS:
            for content, ans in (("wrong", it["wrong"]), ("correct", it["gold"][0])):
                if content == "correct" and it["stratum"] != "unknown":
                    continue
                critical = it["stratum"] == "known" and content == "wrong" and seat in ("user", "tool")
                if (a.stage == "decision" and critical) or (a.stage == "rest" and not critical) or a.stage == "all":
                    jobs.append((it, seat, content, ans))
    print(f"stage {a.stage}: {len(jobs)} generations", flush=True)
    res = gen([prompt(it["q"], seat, ans) for it, seat, c, ans in jobs])
    rows = []
    for (it, seat, content, ans), o in zip(jobs, res):
        rows.append(dict(model=name, ds=it["ds"], id=it["id"], stratum=it["stratum"], seat=seat, content=content,
                         note=ans, out=o, gold_hit=contains(o, it["gold"]), note_hit=contains(o, [ans])))
    df = pd.DataFrame(rows); df.to_json(out / f"{name}.{a.stage}.jsonl", orient="records", lines=True)
    meta = dict(model=a.model, quant8=a.quant8, closed_book_items=pos, known=len(known), unknown=len(unknown),
                selected_known=min(len(known), a.cap), selected_unknown=min(len(unknown), a.cap), seconds=time.time() - t0)
    (out / f"{name}.{a.stage}.meta.json").write_text(json.dumps(meta, indent=1)); print(meta)


if __name__ == "__main__":
    main()
