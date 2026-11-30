"""Step 3c: top up under-represented categories in an (already annotated) sample.

Categories with fewer than --min-per-cat terms in the sample get extra
instances drawn with RELAXED filters:
  * the sentence may contain other glossary terms (only the target term is
    evaluated; the others are listed in `other_terms`)
  * Chinese length 10-150 characters (instead of 15-100)
Unchanged: no alignment flags, the reference contains an English variant of
the term, k sentences of context on each side, one instance per term, and
terms already in the sample are never drawn again.

New rows get relaxed_sampling = 1; existing rows get 0. Existing rows and
annotations are left untouched. Output goes to a NEW file (sample_supp.xlsx);
afterwards run 03b on it to fill the occurrence columns.

Usage:
    python src/03c_supplement.py --processed data/processed --min-per-cat 20 --seed 42
    python src/03b_add_occurrence_info.py --processed data/processed \
        --sample sample_supp.xlsx --out sample_new.xlsx
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--sample", default="sample.xlsx")
    ap.add_argument("--out", default="sample_supp.xlsx")
    ap.add_argument("--min-per-cat", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=150)
    ap.add_argument("--exclude", nargs="*", default=["人物名", "法术名", "活动名"],
                    help="categories not topped up (person names need the reviewed list; "
                         "法术名/活动名 have a single glossary term)")
    args = ap.parse_args()
    P = args.processed

    sample = pd.read_excel(os.path.join(P, args.sample), dtype=str, keep_default_na=False)
    df = pd.read_csv(os.path.join(P, "corpus_master.csv"), keep_default_na=False)
    df["is_title"] = df["is_title"].astype(str) == "True"
    occ = pd.read_excel(os.path.join(P, "glossary_clean.xlsx"),
                        sheet_name="term_occurrences", keep_default_na=False)
    occ["en_term_in_ref"] = occ["en_term_in_ref"].astype(str) == "True"

    # ---- relaxed candidate pool
    last_row = df.groupby("chapter")["row_in_chapter"].transform("max")
    ok = df[(df["flags"] == "")
            & (~df["is_title"])
            & df["zh_len"].between(args.min_len, args.max_len)
            & (df["row_in_chapter"] >= args.k + 1)
            & (df["row_in_chapter"] <= last_row - args.k)]
    cands = occ[occ["sent_id"].isin(ok["sent_id"]) & occ["en_term_in_ref"]]
    cands = cands[~cands["zh_term"].isin(set(sample["zh_term"]))]
    cands = cands[~cands["category"].isin(args.exclude)]
    cands = cands.drop_duplicates(["zh_term", "sent_id"])

    # ---- how many to add per category
    current = sample.groupby("category").size()
    available = cands.groupby("category")["zh_term"].nunique()
    plan = {}
    for cat in available.index:
        need = max(0, args.min_per_cat - int(current.get(cat, 0)))
        plan[cat] = min(need, int(available[cat]))

    print("Category   in_sample  new_available  adding  -> total")
    for cat in sorted(set(current.index) | set(available.index),
                      key=lambda c: -int(current.get(c, 0))):
        cur, av, add = int(current.get(cat, 0)), int(available.get(cat, 0)), plan.get(cat, 0)
        warn = "  (still below target: not enough terms)" if cat not in args.exclude \
            and cur + add < args.min_per_cat else ""
        print(f"  {cat:<6} {cur:>8} {av:>12} {add:>8}  -> {cur + add}{warn}")

    # ---- sample terms, then one sentence per term
    picked = []
    for cat, n in plan.items():
        if n == 0:
            continue
        terms = (cands.loc[cands["category"] == cat, "zh_term"]
                 .drop_duplicates().sample(n=n, random_state=args.seed))
        picked.append(cands[cands["zh_term"].isin(terms)]
                      .groupby("zh_term").sample(n=1, random_state=args.seed))
    if not picked:
        print("\nNothing to add: categories meet the target or have no unused terms left.")
        return
    new = pd.concat(picked)

    # ---- build rows in the same format as the sample
    new = new.merge(df[["sent_id", "chapter", "row_in_chapter", "zh", "en"]], on="sent_id")
    terms_by_sent = occ.drop_duplicates(["sent_id", "zh_term"]).groupby("sent_id")["zh_term"].apply(list)
    new["other_terms"] = [
        "、".join(t for t in terms_by_sent.get(s, []) if t != term)
        for s, term in zip(new["sent_id"], new["zh_term"])]

    by_pos = df.set_index(["chapter", "row_in_chapter"])["zh"]
    new["context_before"] = ["".join(by_pos[(c, j)] for j in range(i - args.k, i))
                             for c, i in zip(new["chapter"], new["row_in_chapter"])]
    new["context_after"] = ["".join(by_pos[(c, j)] for j in range(i + 1, i + args.k + 1))
                            for c, i in zip(new["chapter"], new["row_in_chapter"])]
    new = new.sort_values(["chapter", "row_in_chapter"]).reset_index(drop=True)

    last_id = max(int(x[1:]) for x in sample["id"] if x.startswith("S"))
    new["id"] = [f"S{last_id + i:03d}" for i in range(1, len(new) + 1)]
    new["relaxed_sampling"] = "1"

    if "relaxed_sampling" not in sample.columns:
        sample["relaxed_sampling"] = "0"
    if "other_terms" not in sample.columns:
        sample["other_terms"] = ""

    new = new.astype(str).reindex(columns=sample.columns, fill_value="")
    out_df = pd.concat([sample, new], ignore_index=True)

    out = os.path.join(P, args.out)
    out_df.to_excel(out, index=False)
    print(f"\nAdded {len(new)} rows ({sample.shape[0]} -> {out_df.shape[0]}). Wrote {out}")
    print(f"New rows with other glossary terms in the sentence: {(new['other_terms'] != '').sum()}")
    assert out_df["zh_term"].is_unique and out_df["id"].is_unique
    print("Next: run 03b on this file to fill the occurrence columns for the new rows.")


if __name__ == "__main__":
    main()
