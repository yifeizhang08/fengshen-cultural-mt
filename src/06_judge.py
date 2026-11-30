"""Step 6: score the model outputs of step 5.

1. Automatic scores (no model needed), for translations:
     ref_match  1 if any English rendering of the term from the reference
                translation (glossary variants) appears in the output
     chrf       sentence-level chrF++ against the reference sentence
                (only if sacrebleu is installed)
2. LLM judge (a LOCAL open model that is NOT one of the evaluated models):
     explain    accuracy 0-2 against the verified explanation, plus a
                hallucination flag
     translate  extracts how the term was rendered, labels the strategy and
                scores term accuracy 0-2
   The judge sees the verified explanation and the reference renderings of the
   term, never the reference sentence translation.

Output: data/processed/judgements.jsonl (cache) and data/processed/scores.xlsx
Usage:
    python src/06_judge.py --processed data/processed --auto-only          # no GPU
    python src/06_judge.py --processed data/processed --judge <hf-id>      # full
    python src/06_judge.py --processed data/processed --show-prompts
"""
import argparse
import json
import os
import re
import unicodedata

import pandas as pd

JUDGE_VERSION = "j1"

JUDGE_SYSTEM = ("You are a strict, careful evaluator of English explanations and translations "
                "of culture-specific terms in the Chinese novel 封神演义 (Creation of the Gods). "
                "You answer only with a JSON object.")

JUDGE_EXPLAIN = """Chinese sentence: {zh}
Term: {term}

Verified reference explanation of the term (treat it as correct):
{gold}

Explanation written by a model:
{output}

Rate the model's explanation.
accuracy:
  2 = identifies the term correctly (right kind of thing, right owner/role in the novel) and makes no important factual error
  1 = right general kind of thing, but the role in the novel is missing, vague or partly wrong
  0 = misidentifies the term, or the main claims are wrong
hallucination: 1 if the explanation states a specific fact (owner, event, sect, origin) that contradicts the reference explanation or the sentence, else 0.
Missing details that the reference has but the model does not are NOT hallucinations.

Answer with JSON only: {{"accuracy": 0|1|2, "hallucination": 0|1, "reason": "<one short sentence>"}}"""

JUDGE_TRANSLATE = """Chinese sentence: {zh}
Term: {term}

Verified explanation of the term (treat it as correct):
{gold}

How a published human translation renders the term (for reference only; other good renderings are possible): {variants}

English translation written by a model:
{output}

Tasks:
1. rendering: copy the exact words of the model translation that render {term}. If the term is not translated at all, write "OMITTED".
2. strategy: one of "transliteration" (pinyin only), "literal" (word-for-word meaning of the Chinese characters), "descriptive" (explains what it is or adds a gloss), "substitution" (replaces it with an English/Western equivalent), "transliteration+gloss", "omission".
3. accuracy:
  2 = the rendering refers to the right thing and an English reader could understand what kind of thing it is (an accepted transliterated name of a person or place counts as 2)
  1 = refers to the right thing but is misleading, unclear or loses important meaning
  0 = wrong meaning, wrong referent, or omitted

Answer with JSON only: {{"rendering": "...", "strategy": "...", "accuracy": 0|1|2, "reason": "<one short sentence>"}}"""


def fold(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[-\u2010-\u2015_]+", " ", s)          # demon-summoning = demon summoning


def ref_match(output, variants):
    o = fold(output)
    for v in variants:
        v = re.sub(r"^the\s+", "", fold(v).strip())
        if len(v) >= 3 and re.search(r"\b" + re.escape(v) + r"\b", o):
            return 1
    return 0


def parse_json(text):
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def judge_prompt(row):
    if row["task"] == "explain":
        return JUDGE_EXPLAIN.format(zh=row["zh"], term=row["zh_term"],
                                    gold=row["explanation_final"], output=row["output"])
    return JUDGE_TRANSLATE.format(zh=row["zh"], term=row["zh_term"],
                                  gold=row["explanation_final"],
                                  variants=" / ".join(row["variants"]), output=row["output"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--judge", help="Hugging Face id of the judge model")
    ap.add_argument("--auto-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--show-prompts", action="store_true")
    args = ap.parse_args()
    P = args.processed

    s = pd.read_excel(os.path.join(P, "sample.xlsx"), dtype=str, keep_default_na=False)
    e = pd.read_excel(os.path.join(P, "explanations.xlsx"), dtype=str, keep_default_na=False)
    s = s.merge(e[["id", "explanation_final"]], on="id", how="left")
    outs = pd.read_json(os.path.join(P, "model_outputs.jsonl"), lines=True, dtype=str)
    if args.judge and args.judge in set(outs["model"]):
        raise SystemExit("The judge must not be one of the evaluated models.")
    d = outs.merge(s[["id", "zh_term", "category", "zh", "en", "en_variants",
                      "explanation_final", "term_transparency", "context_info",
                      "occurrence_rank"]], on="id", how="left")
    d["variants"] = d["en_variants"].map(lambda x: [v for v in str(x).split(" | ") if v])

    if args.show_prompts:
        for t in ("explain", "translate"):
            print(f"===== judge / {t} =====\n{JUDGE_SYSTEM}\n---\n"
                  f"{judge_prompt(d[d.task == t].iloc[0])}\n")
        return

    # ---- automatic scores
    tr = d["task"] == "translate"
    d["ref_match"] = None
    d.loc[tr, "ref_match"] = [ref_match(o, v) for o, v in zip(d.loc[tr, "output"], d.loc[tr, "variants"])]
    d["chrf"] = None
    try:
        from sacrebleu.metrics import CHRF
        chrf = CHRF(word_order=2)                      # chrF++
        d.loc[tr, "chrf"] = [chrf.sentence_score(o, [r]).score
                             for o, r in zip(d.loc[tr, "output"], d.loc[tr, "en"])]
    except ImportError:
        print("sacrebleu not installed: chrF skipped (pip install sacrebleu)")

    # ---- LLM judge
    key = lambda r: f"{r['id']}|{r['model']}|{r['task']}|{r['condition']}"
    cache_path = os.path.join(P, "judgements.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["judge_version"] == JUDGE_VERSION and x["judge"] == args.judge:
                    cache[x["key"]] = x
    if not args.auto_only:
        if not args.judge:
            ap.error("--judge is required unless --auto-only")
        todo = [r for _, r in d.iterrows() if key(r) not in cache]
        print(f"{len(d)} outputs, {len(cache)} already judged, {len(todo)} to go")
        if todo:
            from hf_local import HFGenerator
            gen = HFGenerator(args.judge, max_new_tokens=200)
            with open(cache_path, "a", encoding="utf-8") as f:
                step = args.batch_size * 4
                for i in range(0, len(todo), step):
                    part = todo[i:i + step]
                    ans = gen.generate([(JUDGE_SYSTEM, judge_prompt(r)) for r in part],
                                       batch_size=args.batch_size)
                    for r, a in zip(part, ans):
                        x = {"key": key(r), "judge": args.judge, "judge_version": JUDGE_VERSION,
                             "raw": a, **parse_json(a)}
                        cache[x["key"]] = x
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"  {min(i + step, len(todo))}/{len(todo)}")

    for col in ("accuracy", "hallucination", "rendering", "strategy", "reason"):
        d["j_" + col] = [cache.get(key(r), {}).get(col) for _, r in d.iterrows()]
    bad = d["j_accuracy"].isna().sum() if not args.auto_only else 0
    if bad:
        print(f"{bad} judgements could not be parsed: check judgements.jsonl")

    cols = ["id", "model", "task", "condition", "zh_term", "category", "term_transparency",
            "context_info", "occurrence_rank", "zh", "explanation_final", "en_variants",
            "output", "ref_match", "chrf", "j_accuracy", "j_hallucination", "j_rendering",
            "j_strategy", "j_reason"]
    out_path = os.path.join(P, "scores.xlsx")
    d[cols].to_excel(out_path, index=False)
    print(f"Wrote {out_path} ({len(d)} rows)")

    num = d.copy()
    for c in ("ref_match", "chrf", "j_accuracy", "j_hallucination"):
        num[c] = pd.to_numeric(num[c], errors="coerce")
    print(num.groupby(["task", "model", "condition"])[
        ["ref_match", "chrf", "j_accuracy", "j_hallucination"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
