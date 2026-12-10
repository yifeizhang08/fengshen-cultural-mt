"""Step 5: run the evaluated models (local, open weights) on two tasks.

Task "explain"   (RQ1, understanding): explain what the term refers to.
    conditions: baseline (sentence only), context (sentence + surrounding passage)
Task "translate" (RQ2/RQ3, application): translate the sentence into English.
    conditions: baseline, context, knowledge (+ verified explanation of the term),
                context_knowledge (both)

Inputs (data/processed):
    sample.xlsx         id, zh_term, category, chapter, zh, context_before, context_after, ...
    explanations.xlsx   id, explanation_final, verified   (from step 4, checked)
The English reference translation is NEVER shown to the models.

Output: data/processed/model_outputs.jsonl  (one line per id x model x task x condition)
Resumes automatically: finished items are skipped, so a job can be restarted.

Usage:
    python src/05_run_models.py --processed data/processed --model <hf-id> --limit 5   # pilot
    python src/05_run_models.py --processed data/processed --model <hf-id>
    python src/05_run_models.py --processed data/processed --show-prompts            # no model
"""
import argparse
import json
import os

import pandas as pd

PROMPT_VERSION = "p1"     # bump when a prompt changes

CATEGORY_EN = {
    "人物名": "person (name or title)", "地名": "place", "法宝名": "magical artifact",
    "建筑名": "building", "官职名": "official title", "神兽名": "mythical creature / mount",
    "阵法名": "battle formation", "刑罚名": "punishment", "法术名": "spell", "活动名": "event",
}

# Deliberately minimal: we want each model's own knowledge, so no background is given.
SYSTEM = "You are an expert translator of classical Chinese fiction into English."

EXPLAIN = """The following {where} comes from the Ming-dynasty novel 封神演义 (Creation of the Gods).

{text}

Term: {term}
Category: {category}

In at most 70 words of English, explain what {term} refers to here: what it is, who it belongs to or is associated with in the novel, and any relevant cultural, religious or historical background. Output only the explanation."""

TRANSLATE = """Translate the {target} from the Ming-dynasty novel 封神演义 (Creation of the Gods) into English for readers who do not know Chinese.

{text}{knowledge}

Output only the English translation, nothing else."""

KNOWLEDGE = """

Note for the translator on a term in the sentence:
{term}: {explanation}"""

# Added later: "first_mention" gives the passage where the term first appears in the novel
# (column first_mention_zh, from 03b) instead of the local context. Finished outputs of the
# other conditions are cached and skipped, so only the new condition is run.
EXPLAIN_FIRST = """The following passages come from the Ming-dynasty novel 封神演义 (Creation of the Gods).

Passage where the term first appears in the novel (first mention marked with 【】):
{first}

Sentence of interest:
{zh}

Term: {term}
Category: {category}

In at most 70 words of English, explain what {term} refers to in the sentence of interest: what it is, who it belongs to or is associated with in the novel, and any relevant cultural, religious or historical background. Output only the explanation."""

FIRST_BLOCK = """Earlier passage where {term} first appears in the novel (for reference only, do not translate; first mention marked with 【】):
{first}

Sentence to translate:
{zh}"""

CONDITIONS = {
    "explain": ["baseline", "context", "first_mention"],
    "translate": ["baseline", "context", "knowledge", "context_knowledge", "first_mention"],
}


def g(r, name):
    v = getattr(r, name, "")
    return "" if pd.isna(v) else str(v)


def first_passage(r):
    """First-mention passage; if this instance IS the first mention (or the column is empty),
    the local passage around the target sentence is the first-mention context."""
    first = g(r, "first_mention_zh")
    if not first or g(r, "first_sent_id") == g(r, "sent_id"):
        first = f"{g(r, 'context_before')}【{g(r, 'zh')}】{g(r, 'context_after')}"
    return first


def build_prompt(r, task, cond):
    if cond == "first_mention":
        cat = CATEGORY_EN.get(r.category, r.category)
        if task == "explain":
            return EXPLAIN_FIRST.format(first=first_passage(r), zh=g(r, "zh"),
                                        term=r.zh_term, category=cat)
        text = FIRST_BLOCK.format(term=r.zh_term, first=first_passage(r), zh=g(r, "zh"))
        return TRANSLATE.format(target="sentence below", text=text, knowledge="")
    use_ctx = cond in ("context", "context_knowledge")
    if use_ctx:
        passage = f"{g(r, 'context_before')}【{g(r, 'zh')}】{g(r, 'context_after')}"
    if task == "explain":
        if use_ctx:
            where, text = "passage (the sentence of interest is marked with 【】)", passage
        else:
            where, text = "sentence", g(r, "zh")
        return EXPLAIN.format(where=where, text=text, term=r.zh_term,
                              category=CATEGORY_EN.get(r.category, r.category))
    if use_ctx:
        target = "sentence marked with 【】 in the passage below"
        text = "Passage (translate only the part inside 【】):\n" + passage
    else:
        target = "sentence below"
        text = "Sentence:\n" + g(r, "zh")
    know = ""
    if cond in ("knowledge", "context_knowledge"):
        know = KNOWLEDGE.format(term=r.zh_term, explanation=g(r, "explanation_final"))
    return TRANSLATE.format(target=target, text=text, knowledge=know)


def clean(text):
    text = text.strip()
    for prefix in ("Translation:", "English translation:", "Explanation:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text.strip().strip("“”\"").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--model", help="Hugging Face model id")
    ap.add_argument("--tasks", default="explain,translate")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--show-prompts", action="store_true",
                    help="print every prompt variant for the first instance and exit")
    args = ap.parse_args()
    P = args.processed

    s = pd.read_excel(os.path.join(P, "sample.xlsx"), dtype=str, keep_default_na=False)
    e = pd.read_excel(os.path.join(P, "explanations.xlsx"), dtype=str, keep_default_na=False)
    s = s.merge(e[["id", "explanation_final", "verified"]], on="id", how="left")
    if args.limit:
        s = s.head(args.limit)
    tasks = args.tasks.split(",")

    if args.show_prompts:
        r = next(s.itertuples())
        for t in tasks:
            for c in CONDITIONS[t]:
                print(f"===== {t} / {c} =====\n{SYSTEM}\n---\n{build_prompt(r, t, c)}\n")
        return
    if not args.model:
        ap.error("--model is required")

    if "first_mention_zh" not in s.columns:
        raise SystemExit("sample.xlsx has no first_mention_zh column: run src/03b_add_occurrence_info.py first")
    missing = s[s["explanation_final"].fillna("") == ""]
    if "translate" in tasks and len(missing):
        raise SystemExit(f"{len(missing)} instances have no explanation_final: finish step 4 first")

    cache_path = os.path.join(P, "model_outputs.jsonl")
    done = set()
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["model"] == args.model and x["prompt_version"] == PROMPT_VERSION:
                    done.add((x["id"], x["task"], x["condition"]))

    jobs = [(r, t, c) for r in s.itertuples() for t in tasks for c in CONDITIONS[t]
            if (r.id, t, c) not in done]
    print(f"{len(s)} instances, {len(done)} outputs already done, {len(jobs)} to go")
    if not jobs:
        return

    from hf_local import HFGenerator
    print(f"Loading {args.model} ...")
    gen = HFGenerator(args.model, max_new_tokens=300, trust_remote_code=args.trust_remote_code)

    chunk = args.batch_size * 4          # write to disk every few batches
    with open(cache_path, "a", encoding="utf-8") as cache:
        for i in range(0, len(jobs), chunk):
            part = jobs[i:i + chunk]
            prompts = [(SYSTEM, build_prompt(r, t, c)) for r, t, c in part]
            answers = gen.generate(prompts, batch_size=args.batch_size)
            for (r, t, c), a in zip(part, answers):
                cache.write(json.dumps({
                    "id": r.id, "model": args.model, "task": t, "condition": c,
                    "prompt_version": PROMPT_VERSION, "output": clean(a)},
                    ensure_ascii=False) + "\n")
            cache.flush()
            print(f"  {min(i + chunk, len(jobs))}/{len(jobs)}")
    print(f"Wrote {cache_path}")


if __name__ == "__main__":
    main()
