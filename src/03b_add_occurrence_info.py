"""Step 3b: add occurrence information to an (already annotated) sample.

For each sampled term, adds:
    occurrence_rank   which occurrence in the whole novel this is (1 = first)
    n_occurrences     total occurrences of the term in the novel
    first_sent_id     sentence of the first occurrence
    first_mention_zh  first-occurrence sentence with k sentences of context
                      on each side; the sentence itself is marked with 【】

"Occurrence" means the exact surface form of the glossary term; aliases
(e.g. 姜子牙 / 子牙 / 姜尚) are not merged.

Existing columns, including manual annotations, are left untouched.
The result is written to a NEW file (default: sample_occ.xlsx); check it,
then replace sample.xlsx with it yourself.

Usage:
    python src/03b_add_occurrence_info.py --processed data/processed
"""
import argparse
import os

import pandas as pd

NEW_COLS = ["occurrence_rank", "n_occurrences", "first_sent_id", "first_mention_zh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--sample", default="sample.xlsx")
    ap.add_argument("--out", default="sample_occ.xlsx")
    ap.add_argument("--k", type=int, default=2, help="context sentences around the first mention")
    args = ap.parse_args()
    P = args.processed

    sample = pd.read_excel(os.path.join(P, args.sample), dtype=str, keep_default_na=False)
    corpus = pd.read_csv(os.path.join(P, "corpus_master.csv"), keep_default_na=False)
    occ = pd.read_excel(os.path.join(P, "glossary_clean.xlsx"),
                        sheet_name="term_occurrences", keep_default_na=False)

    # order all occurrences through the novel; sent_id (chNNN_NNNN) sorts in reading order
    occ = occ.sort_values(["sent_id", "pos"])
    # several matches of one term in one sentence count as one occurrence of that sentence
    occ = occ.drop_duplicates(["zh_term", "sent_id"])
    occ["occurrence_rank"] = occ.groupby("zh_term").cumcount() + 1
    n_total = occ.groupby("zh_term").size()
    first = occ[occ["occurrence_rank"] == 1].set_index("zh_term")["sent_id"]
    rank = occ.set_index(["zh_term", "sent_id"])["occurrence_rank"]

    zh_by_pos = corpus.set_index(["chapter", "row_in_chapter"])["zh"]
    pos_by_id = corpus.set_index("sent_id")[["chapter", "row_in_chapter"]]

    def first_mention(sent_id):
        ch, i = pos_by_id.loc[sent_id]
        parts = []
        for j in range(i - args.k, i + args.k + 1):
            if j < 1 or (ch, j) not in zh_by_pos.index:     # row 0 is the chapter title
                continue
            text = zh_by_pos[(ch, j)]
            parts.append(f"【{text}】" if j == i else text)
        return "".join(parts)

    sample = sample.drop(columns=[c for c in NEW_COLS if c in sample.columns])
    sample["occurrence_rank"] = [int(rank[(t, s)]) for t, s in zip(sample["zh_term"], sample["sent_id"])]
    sample["n_occurrences"] = sample["zh_term"].map(n_total).astype(int)
    sample["first_sent_id"] = sample["zh_term"].map(first)
    sample["first_mention_zh"] = sample["first_sent_id"].map(first_mention)

    out = os.path.join(P, args.out)
    sample.to_excel(out, index=False)

    r = sample["occurrence_rank"]
    print(f"Wrote {out} ({len(sample)} rows, annotations preserved)")
    print(f"First mentions in sample: {(r == 1).sum()}")
    print(f"Occurrence rank: median {r.median():.0f}, max {r.max()}")
    print("Rank groups:\n" + pd.cut(r, [0, 1, 5, 20, 10_000],
                                     labels=["1st", "2-5", "6-20", ">20"]).value_counts()
          .sort_index().to_string())
    print(f"\nCheck the file, then replace {args.sample} with it.")


if __name__ == "__main__":
    main()
