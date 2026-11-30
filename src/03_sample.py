"""Step 3: category-balanced sampling of evaluation instances.

Design
  * one instance per term (sample terms first, then one sentence per term)
  * person names: only culturally loaded ones (title suffix list, reviewed by hand)
  * quotas: equal share per category, capped by available terms,
    leftover redistributed to the other categories

Manual annotation columns in sample.xlsx (see annotation_guidelines.md):
  align_checked      y / n
  term_transparency  0 / 1 / 2  -- what the term's characters alone reveal
  context_info       0 / 1 / 2  -- what the context adds beyond the literal meaning
  note               free text

First run (no --person-list): writes person_candidates.txt for manual review
and samples with the regex-filtered list. Edit that file (delete / add names,
one per line), then rerun with --person-list person_candidates.txt.

Usage:
    python src/03_sample.py --processed data/processed --n 120 --seed 42
    python src/03_sample.py --processed data/processed --n 120 --seed 42 \
                            --person-list data/processed/person_candidates.txt
"""
import argparse
import json
import os
import re

import pandas as pd

TITLE_SUFFIX = (r"(天尊|真人|道人|道长|娘娘|天王|天君|仙|圣|公|侯|伯|王|帝|大夫|"
                r"太师|丞相|老祖|童子|元帅|将军|夫人)$")


# ---------------------------------------------------------------- candidates
def build_candidates(df, oc, min_len, max_len, k):
    """Sentences that are clean, contain exactly one term, have k sentences of
    context on each side, and whose reference contains the glossary translation."""
    last_row = df.groupby("chapter")["row_in_chapter"].transform("max")
    ok = df[(df["flags"] == "")
            & (~df["is_title"])
            & (df["n_terms"] == 1)
            & df["zh_len"].between(min_len, max_len)
            & (df["row_in_chapter"] >= k + 1)              # row 0 is the title
            & (df["row_in_chapter"] <= last_row - k)]
    cands = oc[oc["sent_id"].isin(ok["sent_id"]) & oc["en_term_in_ref"]]
    return cands.merge(df[["sent_id", "chapter", "row_in_chapter", "zh", "en"]], on="sent_id")


def person_filter(cands, person_list_path, out_dir):
    person_terms = sorted(cands.loc[cands["category"] == "人物名", "zh_term"].unique())
    if person_list_path:
        with open(person_list_path, encoding="utf-8") as f:
            keep = {line.strip() for line in f if line.strip() and not line.startswith("#")}
        print(f"Person list: {len(keep)} names from {person_list_path}")
    else:
        keep = {t for t in person_terms if re.search(TITLE_SUFFIX, t)}
        path = os.path.join(out_dir, "person_candidates.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Culturally loaded person names: delete false positives, add missing ones.\n")
            f.write("# All person names available in the candidate pool:\n")
            f.write("# " + "、".join(person_terms) + "\n")
            f.write("\n".join(sorted(keep)) + "\n")
        print(f"Wrote {len(keep)} regex-selected names to {path} -- please review")
    not_in_pool = keep - set(person_terms)
    if not_in_pool:
        print(f"  (not in candidate pool, ignored: {'、'.join(sorted(not_in_pool))})")
    is_person = cands["category"] == "人物名"
    return cands[~is_person | cands["zh_term"].isin(keep)]


# ---------------------------------------------------------------- quotas
def allocate(available, n):
    """Equal share per category, capped by availability; leftovers go to
    categories that still have room. Returns {category: quota}."""
    quota = {c: 0 for c in available}
    remaining = min(n, sum(available.values()))
    open_cats = {c for c in available if available[c] > 0}
    while remaining > 0 and open_cats:
        share = remaining // len(open_cats)
        if share == 0:
            # fewer seats than categories: one each to the categories with most room
            for c in sorted(open_cats, key=lambda c: available[c] - quota[c], reverse=True)[:remaining]:
                quota[c] += 1
            break
        for c in sorted(open_cats):
            add = min(share, available[c] - quota[c])
            quota[c] += add
            remaining -= add
        open_cats = {c for c in open_cats if quota[c] < available[c]}
    return quota


# ---------------------------------------------------------------- sampling
def sample(cands, quota, seed):
    picked = []
    for cat, q in quota.items():
        if q == 0:
            continue
        terms = (cands.loc[cands["category"] == cat, "zh_term"]
                 .drop_duplicates().sample(n=q, random_state=seed))
        sents = (cands[cands["zh_term"].isin(terms)]
                 .groupby("zh_term").sample(n=1, random_state=seed))
        picked.append(sents)
    return pd.concat(picked).sort_values(["chapter", "row_in_chapter"]).reset_index(drop=True)


def add_context(sample_df, df, k):
    by_pos = df.set_index(["chapter", "row_in_chapter"])["zh"]
    before, after = [], []
    for ch, i in zip(sample_df["chapter"], sample_df["row_in_chapter"]):
        before.append("".join(by_pos[(ch, j)] for j in range(i - k, i)))
        after.append("".join(by_pos[(ch, j)] for j in range(i + 1, i + k + 1)))
    sample_df["context_before"] = before
    sample_df["context_after"] = after
    return sample_df


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, help="folder with outputs of steps 1-2")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=2, help="context sentences on each side")
    ap.add_argument("--min-len", type=int, default=15)
    ap.add_argument("--max-len", type=int, default=100)
    ap.add_argument("--person-list", default=None)
    ap.add_argument("--force", action="store_true",
                    help="overwrite sample.xlsx even if it already has manual annotations")
    args = ap.parse_args()
    P = args.processed

    # protect manual annotations from being overwritten by a rerun
    old = os.path.join(P, "sample.xlsx")
    if os.path.exists(old) and not args.force:
        prev = pd.read_excel(old, dtype=str, keep_default_na=False)
        manual = [c for c in ("align_checked", "term_transparency", "context_info", "note")
                  if c in prev.columns]
        if any((prev[c] != "").any() for c in manual):
            raise SystemExit(f"{old} already contains manual annotations. "
                             "Back it up first, or rerun with --force to overwrite.")

    df = pd.read_csv(os.path.join(P, "corpus_master.csv"), keep_default_na=False)
    df["is_title"] = df["is_title"].astype(str) == "True"
    oc = pd.read_excel(os.path.join(P, "glossary_clean.xlsx"), sheet_name="term_occurrences",
                       keep_default_na=False)
    oc["en_term_in_ref"] = oc["en_term_in_ref"].astype(str) == "True"

    cands = build_candidates(df, oc, args.min_len, args.max_len, args.k)
    cands = person_filter(cands, args.person_list, P)

    available = cands.groupby("category")["zh_term"].nunique().to_dict()
    quota = allocate(available, args.n)
    print("\nCategory  available_terms  quota")
    for c in sorted(available, key=available.get, reverse=True):
        print(f"  {c:<6} {available[c]:>6} {quota[c]:>6}")

    s = sample(cands, quota, args.seed)
    s = add_context(s, df, args.k)
    s.insert(0, "id", [f"S{i:03d}" for i in range(1, len(s) + 1)])
    s["explanation"] = ""            # filled in step 4
    s["align_checked"] = ""          # fill by hand: y / n
    # fill by hand, see annotation_guidelines.md
    s["term_transparency"] = ""      # 0/1/2: what the term's characters alone reveal
    s["context_info"] = ""           # 0/1/2: what the context adds beyond the literal meaning
    s["note"] = ""

    cols = ["id", "sent_id", "chapter", "term_id", "zh_term", "category", "method",
            "en_term_matched", "en_variants", "zh", "en", "context_before", "context_after",
            "align_checked", "term_transparency", "context_info", "note", "explanation"]
    s = s[cols]

    with open(os.path.join(P, "sample.jsonl"), "w", encoding="utf-8") as f:
        for rec in s.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    s.to_excel(os.path.join(P, "sample.xlsx"), index=False)

    # sanity checks
    print(f"\nSampled {len(s)} instances (seed={args.seed})")
    assert s["zh_term"].is_unique, "duplicate terms in sample"
    assert s.groupby("category").size().to_dict() == {c: q for c, q in quota.items() if q}
    print("Methods:\n" + s["method"].value_counts().to_string())
    print(f"Chapters covered: {s['chapter'].nunique()} / 100")


if __name__ == "__main__":
    main()
