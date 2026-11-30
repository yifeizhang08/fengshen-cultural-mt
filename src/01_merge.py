"""Step 1: merge the 100 per-chapter aligned Excel files into one corpus table.

Output columns:
    sent_id, chapter, row_in_chapter, is_title, zh, en,
    zh_len, en_words, ratio, flags, align_status

Usage:
    python src/01_merge.py --input "data/raw" --output data/processed
"""
import argparse
import glob
import os
import re

import openpyxl
import pandas as pd

CN_DIGITS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    """Convert a Chinese chapter number (一 ~ 一百) to int."""
    if s == "一百":
        return 100
    if "十" in s:
        tens, ones = s.split("十")          # "七十三" -> "七", "三"; "十一" -> "", "一"
        return (CN_DIGITS[tens] if tens else 1) * 10 + (CN_DIGITS[ones] if ones else 0)
    return CN_DIGITS[s]


def clean(x):
    """None -> '', collapse whitespace/newlines, strip."""
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def find_chapter_files(root):
    """Only keep files whose name contains 第X回, so other xlsx files
    (e.g. outputs saved inside the data folder) are never picked up."""
    files = glob.glob(os.path.join(root, "*", "*.xlsx"))
    keep = [f for f in files if re.search(r"第.+?回", os.path.basename(f))]
    for f in sorted(set(files) - set(keep)):
        print(f"Skipping (not a chapter file): {f}")
    return keep


def read_chapter(path):
    m = re.search(r"第(.+?)回", os.path.basename(path))
    if m is None:
        raise ValueError(f"Cannot find chapter number in file name: {path}")
    chapter = cn2int(m.group(1))

    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)
            if any(c not in (None, "") for c in r)]

    records = []
    for i, r in enumerate(rows):
        records.append({
            "chapter": chapter,
            "row_in_chapter": i,
            "is_title": i == 0,          # first row is "第X回 / Chapter X"
            "zh": clean(r[0]),
            "en": clean(r[1] if len(r) > 1 else None),
        })
    return records


def add_flags(df, ratio_factor=3.0, min_zh_len=10):
    """Mark empty sides and suspicious length ratios (possible misalignment)."""
    df["zh_len"] = df["zh"].str.len()
    df["en_words"] = df["en"].str.split().str.len().fillna(0).astype(int)
    df["ratio"] = (df["en_words"] / df["zh_len"].replace(0, float("nan"))).round(2)

    median = df.loc[~df["is_title"], "ratio"].median()

    flags = []
    for r in df.itertuples():
        f = []
        if not r.zh:
            f.append("zh_empty")
        if not r.en:
            f.append("en_empty")
        if r.zh and r.en and not r.is_title and r.zh_len >= min_zh_len:
            if r.ratio > median * ratio_factor:
                f.append("ratio_high")
            if r.ratio < median / ratio_factor:
                f.append("ratio_low")
        flags.append(";".join(f))
    # NB: use df["flags"], not df.flags (that is a built-in pandas attribute)
    df["flags"] = flags
    df["align_status"] = "unchecked"
    return df, median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder containing the 1~10, 11~20, ... subfolders")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    files = find_chapter_files(args.input)
    print(f"Found {len(files)} chapter files")
    chapters = sorted(cn2int(re.search(r"第(.+?)回", os.path.basename(f)).group(1)) for f in files)
    missing = sorted(set(range(1, 101)) - set(chapters))
    if missing or len(chapters) != len(set(chapters)):
        print(f"WARNING: missing chapters {missing}, or duplicated chapter files")

    records = []
    for f in files:
        records.extend(read_chapter(f))

    df = (pd.DataFrame(records)
          .sort_values(["chapter", "row_in_chapter"])
          .reset_index(drop=True))
    df.insert(0, "sent_id",
              [f"ch{c:03d}_{i:04d}" for c, i in zip(df["chapter"], df["row_in_chapter"])])

    df, median = add_flags(df)

    df.to_csv(os.path.join(args.output, "corpus_master.csv"), index=False)
    df.to_excel(os.path.join(args.output, "corpus_master.xlsx"),
                sheet_name="corpus", index=False)

    # report
    print(f"Rows: {len(df)} (non-title: {(~df['is_title']).sum()})")
    print(f"Chapters: {df['chapter'].nunique()}")
    print(f"Median EN-words / ZH-chars ratio: {median}")
    counts = pd.Series([x for f in df["flags"] for x in f.split(";") if x]).value_counts()
    print("Flags:\n" + counts.to_string())


if __name__ == "__main__":
    main()
