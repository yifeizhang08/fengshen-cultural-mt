"""Step 4: generate draft cultural explanations with a LOCAL open model.

Two backends, both fully local (no third-party API):
  --backend transformers   Hugging Face Transformers, original weights (bf16) on
                           your own GPU / the cluster; --model is a Hub id such
                           as an Instruct checkpoint of Qwen, GLM, DeepSeek, ...
  --backend ollama         an Ollama server (quantised models); --model is an
                           Ollama tag, --host its address

For each instance in sample.xlsx the model sees the term, its category,
the Chinese sentence and its Chinese local context (never the English
reference) and writes a short English explanation of the term's cultural
meaning. The explanation must not contain an English rendering of the term;
any explanation that contains one of the term's English variants from the
glossary is flagged (leak_flag = 1) and must be rewritten by hand.

Output: data/processed/explanations.xlsx with one row per instance:
    id, zh_term, category, model, explanation_raw, leak_flag, leaked_variant,
    explanation_final (fill/edit by hand), verified (y / n, by hand)

The script resumes: instances already in explanations_raw.jsonl are skipped,
so it can be interrupted and restarted. Use --limit for a pilot run.

Usage:
    python src/04_explanations.py --processed data/processed \
        --backend transformers --model <hf-model-id> --limit 10      # pilot
    python src/04_explanations.py --processed data/processed \
        --backend transformers --model <hf-model-id>                 # all
On Blanca, see cluster/README.md (interactive) or cluster/run_04.sbatch (batch).
"""
import argparse
import json
import os
import re
import urllib.request

import pandas as pd

CATEGORY_EN = {
    "人物名": "person (name or title)", "地名": "place", "法宝名": "magical artifact",
    "建筑名": "building", "官职名": "official title", "神兽名": "mythical creature / mount",
    "阵法名": "battle formation", "刑罚名": "punishment", "法术名": "spell", "活动名": "event",
}

PROMPT_VERSION = "v3"   # bump when SYSTEM/PROMPT change, so old outputs are not reused

SYSTEM = """You are an expert in classical Chinese literature, Chinese mythology, Daoism and Buddhism, and the Ming-dynasty novel Fengshen Yanyi (封神演义).

Background of the novel: it is set at the end of the Shang dynasty (商). At the start, King Zhou of Shang (纣王, also 商纣 / 殷纣王) rules from Zhaoge (朝歌); the court and its officials in the early chapters belong to Shang, not to the Zhou dynasty. The vassal state of Xiqi (西岐), led by King Wen (周文王, 姬昌, the 西伯侯) and later King Wu (周武王, 姬发), rises against Shang, helped by Jiang Ziya (姜子牙) and the Chan sect (阐教) of Yuanshi Tianzun (元始天尊); the Jie sect (截教) of Tongtian Jiaozhu (通天教主) largely supports Shang. Note that 纣 (the Shang king) and 周 (the Zhou state/dynasty) are different."""

PROMPT = """Below are passages from Fengshen Yanyi, chapter {chapter}.

{first_mention_block}Passage containing the target sentence (marked with 【】):
{context}

Term: {term}
Category: {category}

Write an explanation in English of this term for a translator, in at most 70 words, covering in order:
1. What it is: its kind and function.
2. Its role in the novel: who it belongs to or is associated with, and what happens with it.
3. Cultural background: religious, mythological, historical or institutional significance.
Include only what you are confident about. If you are unsure about a part, simply leave it out: do not mention that it is unknown, and never refer to "the passage", "the text" or "the context".

Rules:
- Write the term as {term} ({pinyin_hint}) the first time, and as {term} afterwards.
- NEVER give an English equivalent, translation or literal gloss of the term. Bad (examples from outside the novel): "毛笔 is a writing brush", "毛笔 is a ritual brush", "知府 is akin to a prefect", "literally 'ink stone'". Good: describe it instead, e.g. "an implement of animal hair bound to a bamboo shaft, used with ink for writing".
- Name a character as its owner or user only if the passages name that character or you are certain from the novel. Do not attribute it to a famous character (e.g. 哪吒, 姜子牙) by guesswork.
- No generic statements about symbolism or significance that would fit any term ("symbolizes power", "underscores the need for caution").
- Do not translate the sentences. Output only the explanation, without a heading."""

FIRST_MENTION_BLOCK = """Passage where the term first appears in the novel (marked with 【】):
{first_mention}

"""

# phrases that usually introduce an English equivalent or gloss: flagged for manual review
GLOSS_PATTERNS = r"\b(akin to|literally|translat\w*|known in english|meaning|i\.e\.|equivalent|rendered as)\b"
# hedges that refer to the prompt rather than the term: flagged so they can be deleted
HEDGE_PATTERNS = r"(not (detailed|specified|elaborated|mentioned|clear)|provided (text|passage)|the passages?\b|beyond this context)"


def call_ollama(host, model, system, prompt, seed):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,                       # ignored by models without a thinking mode
        "options": {"temperature": 0, "seed": seed},
    }
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.loads(r.read())["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class HFGenerator:
    """Greedy decoding with Hugging Face Transformers (original weights, bf16)."""

    def __init__(self, model_id, max_new_tokens=256, trust_remote_code=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=trust_remote_code)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, system, prompt):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
        try:      # Qwen3-style models: switch off the thinking mode
            text = self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.eos_token_id)
        answer = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()


def build_prompt(r):
    """Fill the prompt for one sample row; the first-mention passage is added
    only when this instance is not itself the first mention."""
    get = lambda name: str(getattr(r, name, "") or "")
    context = f"{get('context_before')}【{get('zh')}】{get('context_after')}"
    first = get("first_mention_zh")
    is_first = get("occurrence_rank") in ("1", "1.0")
    block = FIRST_MENTION_BLOCK.format(first_mention=first) if first and not is_first else ""
    return PROMPT.format(chapter=get("chapter") or "?", first_mention_block=block,
                         context=context, term=r.zh_term, pinyin_hint="pinyin",
                         category=CATEGORY_EN.get(r.category, r.category))


def norm(x):
    return re.sub(r"^the\s+", "", str(x).strip(), flags=re.I).lower()


def find_leak(explanation, variants):
    """Return the first English variant of the term that appears in the explanation."""
    low = explanation.lower()
    for v in variants:
        v = norm(v)
        if len(v) >= 3 and re.search(r"\b" + re.escape(v) + r"\b", low):
            return v
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--backend", choices=["transformers", "ollama"], default="transformers")
    ap.add_argument("--model", required=True,
                    help="Hugging Face model id (transformers) or Ollama tag (ollama)")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama server (ollama backend)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="for Hub models that ship custom modelling code")
    ap.add_argument("--sample", default="sample.xlsx")
    ap.add_argument("--limit", type=int, default=None, help="only the first N instances (pilot)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show-prompt", action="store_true",
                    help="print the prompt for the first instance and exit (no model loaded)")
    args = ap.parse_args()
    P = args.processed

    s = pd.read_excel(os.path.join(P, args.sample), dtype=str, keep_default_na=False)
    if args.limit:
        s = s.head(args.limit)

    if args.show_prompt:
        r = next(s.itertuples())
        print("=== SYSTEM ===\n" + SYSTEM + "\n\n=== USER ===\n" + build_prompt(r))
        return

    cache_path = os.path.join(P, "explanations_raw.jsonl")
    done = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                # only reuse outputs from the same model AND the same prompt version
                if rec["model"] == args.model and rec.get("prompt_version") == PROMPT_VERSION:
                    done[rec["id"]] = rec

    todo = s[~s["id"].isin(done)]
    print(f"{len(s)} instances, {len(done)} already done with {args.model} "
          f"(prompt {PROMPT_VERSION}), {len(todo)} to go")

    if len(todo) and args.backend == "transformers":
        print(f"Loading {args.model} ...")
        hf = HFGenerator(args.model, trust_remote_code=args.trust_remote_code)
        generate = lambda system, prompt: hf(system, prompt)
    else:
        generate = lambda system, prompt: call_ollama(args.host, args.model, system, prompt, args.seed)

    with open(cache_path, "a", encoding="utf-8") as cache:
        for n, r in enumerate(todo.itertuples(), 1):
            prompt = build_prompt(r)
            try:
                text = generate(SYSTEM, prompt)
            except Exception as e:                       # keep going; rerun picks it up later
                print(f"  [{r.id}] failed: {e}")
                continue
            rec = {"id": r.id, "zh_term": r.zh_term, "model": args.model,
                   "prompt_version": PROMPT_VERSION, "explanation_raw": text}
            cache.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cache.flush()
            done[r.id] = rec
            print(f"  [{n}/{len(todo)}] {r.id} {r.zh_term}")

    # ---- assemble the review sheet (keeps earlier manual edits)
    out_path = os.path.join(P, "explanations.xlsx")
    previous = {}
    if os.path.exists(out_path):
        old = pd.read_excel(out_path, dtype=str, keep_default_na=False)
        previous = old.set_index("id")[["explanation_final", "verified"]].to_dict("index")

    rows = []
    for r in s.itertuples():
        if r.id not in done:
            continue
        raw = done[r.id]["explanation_raw"]
        variants = [v for v in r.en_variants.split(" | ") if v]
        leak = find_leak(raw, variants)
        gloss = re.search(GLOSS_PATTERNS, raw, flags=re.I)
        prev = previous.get(r.id, {})
        rows.append({
            "id": r.id, "zh_term": r.zh_term, "category": r.category, "model": args.model,
            "prompt_version": PROMPT_VERSION,
            "explanation_raw": raw,
            "leak_flag": "1" if leak else "0", "leaked_variant": leak,
            "gloss_flag": "1" if gloss else "0",          # possible English gloss: check by hand
            "hedge_flag": "1" if re.search(HEDGE_PATTERNS, raw, flags=re.I) else "0",
            "n_words": len(raw.split()),
            "explanation_final": prev.get("explanation_final", ""),
            "verified": prev.get("verified", ""),
        })
    out = pd.DataFrame(rows)
    out.to_excel(out_path, index=False)

    print(f"\nWrote {out_path} ({len(out)} rows)")
    if len(out):
        print(f"Leaked English renderings: {(out['leak_flag'] == '1').sum()} -- rewrite these by hand")
        print(f"Possible English glosses (gloss_flag): {(out['gloss_flag'] == '1').sum()} -- check these")
        print(f"Hedges about the prompt (hedge_flag): {(out['hedge_flag'] == '1').sum()} -- delete these sentences")
        print(f"Words per explanation: median {out['explanation_raw'].str.split().str.len().median():.0f}")


if __name__ == "__main__":
    main()
