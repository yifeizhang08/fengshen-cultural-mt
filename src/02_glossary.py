"""Step 2: clean the glossary and find every glossary term in the corpus.

Outputs glossary_clean.xlsx with two sheets:
    glossary          one row per entry, plus frequency stats
    term_occurrences  one row per (sentence, term) match
and updates corpus_master.csv with an n_terms column.

Usage:
    python src/02_glossary.py --glossary "data/raw/《封神演义》专有名词.xlsx" \
                              --corpus data/processed/corpus_master.csv \
                              --output data/processed
"""
import argparse
import os
import re

import openpyxl
import pandas as pd


def clean(x):
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def load_glossary(path):
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)
            if any(c not in (None, "") for c in r)][1:]          # skip header
    # columns: zh-CN, part_of_speech, term_type, feature, trans_note,
    #          en-US, part_of_speech, term_type
    gl = pd.DataFrame([{
        "zh_term": clean(r[0]),
        "category": clean(r[2]),
        "feature": clean(r[3]),
        "method": clean(r[4]),
        "en_term": clean(r[5]),
        "en_category": clean(r[7]),
    } for r in rows])
    gl.insert(0, "term_id", [f"T{i:04d}" for i in range(1, len(gl) + 1)])
    gl["category_mismatch"] = gl["category"] != gl["en_category"]
    return gl


def find_occurrences(corpus, terms):
    """Longest-first matching: once a span is matched, shorter terms
    cannot match inside it (e.g. 玉虚 inside 玉虚宫)."""
    terms = sorted(set(terms), key=len, reverse=True)
    occ = []
    for r in corpus.itertuples():
        s = r.zh
        used = [False] * len(s)
        for t in terms:
            for m in re.finditer(re.escape(t), s):
                if any(used[m.start():m.end()]):
                    continue
                for k in range(m.start(), m.end()):
                    used[k] = True
                occ.append((r.sent_id, t, m.start()))
    return pd.DataFrame(occ, columns=["sent_id", "zh_term", "pos"])


def norm_en(x):
    """Very rough normalisation: drop leading 'the', lowercase."""
    return re.sub(r"^the\s+", "", x, flags=re.I).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glossary", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    gl = load_glossary(args.glossary)
    df = pd.read_csv(args.corpus, keep_default_na=False)
    body = df[~df["is_title"].astype(bool)]

    oc = find_occurrences(body, gl["zh_term"])
    # duplicated glossary entries: category/method come from the first entry,
    # but ALL English variants are accepted when checking the reference
    oc = oc.merge(gl[["term_id", "zh_term", "en_term", "category", "method"]]
                  .drop_duplicates("zh_term"), on="zh_term")
    variants = gl.groupby("zh_term")["en_term"].apply(lambda s: sorted(set(s)))
    oc["en_variants"] = oc["zh_term"].map(lambda t: " | ".join(variants[t]))

    en_by_id = df.set_index("sent_id")["en"]
    matched = []
    for s, t in zip(oc["sent_id"], oc["zh_term"]):
        ref = en_by_id[s].lower()
        hit = next((v for v in variants[t] if norm_en(v) and norm_en(v) in ref), "")
        matched.append(hit)
    oc["en_term_matched"] = matched                 # the variant found in the reference
    oc["en_term_in_ref"] = oc["en_term_matched"] != ""

    # per-sentence term count -> back into the corpus
    n_terms = oc.groupby("sent_id")["zh_term"].nunique()
    df["n_terms"] = df["sent_id"].map(n_terms).fillna(0).astype(int)

    # per-term stats -> back into the glossary
    stats = (oc.groupby("zh_term")
             .agg(freq=("sent_id", "size"),
                  n_chapters=("sent_id", lambda x: x.str[:5].nunique()),
                  en_match_rate=("en_term_in_ref", "mean"))
             .reset_index())
    gl = gl.merge(stats, on="zh_term", how="left").fillna({"freq": 0, "n_chapters": 0})

    with pd.ExcelWriter(os.path.join(args.output, "glossary_clean.xlsx")) as w:
        gl.to_excel(w, sheet_name="glossary", index=False)
        oc.to_excel(w, sheet_name="term_occurrences", index=False)
    df.to_csv(args.corpus, index=False)

    # report
    dup = gl[gl["zh_term"].duplicated(keep=False)]
    print(f"Glossary entries: {len(gl)}")
    print(f"Duplicated zh_term: {dup['zh_term'].nunique()}")
    print(f"Category mismatch zh/en: {gl['category_mismatch'].sum()}")
    print(f"Terms never found: {(gl['freq'] == 0).sum()}")
    print(f"Occurrences: {len(oc)}, EN match rate: {oc['en_term_in_ref'].mean():.3f}")
    print(f"Sentences with >=1 term: {(df['n_terms'] > 0).sum()}, exactly 1: {(df['n_terms'] == 1).sum()}")
    print(oc.groupby("category")
            .agg(occ=("sent_id", "size"), terms=("zh_term", "nunique"),
                 sents=("sent_id", "nunique"), en_match=("en_term_in_ref", "mean"))
            .round(2).to_string())


if __name__ == "__main__":
    main()
