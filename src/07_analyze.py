"""Step 7: analyse the scores of step 6, and validate the LLM judge by hand.

Three sub-commands (run on your laptop; no GPU needed):

  sample      draw a random subset of outputs for manual scoring
              -> data/processed/human_check.xlsx   (fill in h_accuracy by hand)
  agreement   compare your scores with the judge's
              (exact agreement, Cohen's kappa, quadratic-weighted kappa)
  tables      result tables for the paper
              -> data/processed/results.xlsx (one sheet per table)

Usage:
    python src/07_analyze.py sample    --processed data/processed --n 40
    python src/07_analyze.py agreement --processed data/processed
    python src/07_analyze.py tables    --processed data/processed
"""
import argparse
import os
import random

import pandas as pd

COND_ORDER = ["baseline", "context", "knowledge", "context_knowledge", "first_mention"]
METRICS = {"j_accuracy": "term accuracy (0-2)", "ref_match": "uses reference rendering",
           "chrf": "chrF++", "j_hallucination": "hallucination rate"}


def load_scores(P):
    d = pd.read_excel(os.path.join(P, "scores.xlsx"), dtype=str, keep_default_na=False)
    for c in ("ref_match", "chrf", "j_accuracy", "j_hallucination"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["model"] = d["model"].str.split("/").str[-1]          # short names for tables
    return d


# ------------------------------------------------------------------ sample
def cmd_sample(args):
    d = load_scores(args.processed)
    d = d[d["j_accuracy"].notna()]
    rng = random.Random(args.seed)
    # half explanations, half translations, spread over models and conditions
    parts = []
    for task, n in (("explain", args.n // 2), ("translate", args.n - args.n // 2)):
        pool = d[d["task"] == task]
        groups = [g for _, g in pool.groupby(["model", "condition"])]
        rows = []
        while len(rows) < n and any(len(g) for g in groups):
            for g in groups:
                if len(rows) >= n or not len(g):
                    continue
                i = rng.choice(list(g.index))
                rows.append(i)
                groups = [x.drop(i) if i in x.index else x for x in groups]
        parts.append(d.loc[rows])
    s = pd.concat(parts).sample(frac=1, random_state=args.seed)   # shuffle
    # judge scores are hidden from the sheet so they do not bias you
    s["h_accuracy"] = ""
    s["h_hallucination"] = ""
    s["h_note"] = ""
    cols = ["id", "model", "task", "condition", "zh_term", "zh", "explanation_final",
            "en_variants", "output", "h_accuracy", "h_hallucination", "h_note"]
    out = os.path.join(args.processed, "human_check.xlsx")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; use --force to overwrite (your scores would be lost)")
    s[cols].to_excel(out, index=False)
    print(f"Wrote {out} ({len(s)} rows). Score h_accuracy (0-2) for every row and "
          f"h_hallucination (0/1) for the explain rows, with the same rubric as the judge.")


# ------------------------------------------------------------------ agreement
def cohen_kappa(a, b, labels, weighted=False):
    n = len(a)
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(r) for r in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: ((i - j) ** 2 / (k - 1) ** 2) if weighted else (0 if i == j else 1)
    po = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(w(i, j) * ra[i] * rb[j] for i in range(k) for j in range(k)) / n ** 2
    return 1 - po / pe if pe else float("nan")


def cmd_agreement(args):
    P = args.processed
    h = pd.read_excel(os.path.join(P, "human_check.xlsx"), dtype=str, keep_default_na=False)
    d = load_scores(P)
    h["model"] = h["model"].str.split("/").str[-1]
    m = h.merge(d[["id", "model", "task", "condition", "j_accuracy", "j_hallucination"]],
                on=["id", "model", "task", "condition"], how="left")
    m = m[m["h_accuracy"].str.strip() != ""]
    if not len(m):
        raise SystemExit("No manual scores yet: fill in h_accuracy in human_check.xlsx")
    m["h_accuracy"] = m["h_accuracy"].astype(float).astype(int)
    m["j_accuracy"] = m["j_accuracy"].astype(int)
    rows = []
    for task, g in [("all", m)] + list(m.groupby("task")):
        a, b = list(g["h_accuracy"]), list(g["j_accuracy"])
        rows.append({"task": task, "n": len(g),
                     "exact agreement": round(sum(x == y for x, y in zip(a, b)) / len(g), 2),
                     "kappa": round(cohen_kappa(a, b, [0, 1, 2]), 2),
                     "weighted kappa": round(cohen_kappa(a, b, [0, 1, 2], weighted=True), 2),
                     "judge minus human (mean)": round(sum(b) / len(b) - sum(a) / len(a), 2)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    print("\nConfusion (rows = you, columns = judge):")
    print(pd.crosstab(m["h_accuracy"], m["j_accuracy"]).to_string())
    dis = m[m["h_accuracy"] != m["j_accuracy"]]
    out = os.path.join(P, "judge_agreement.xlsx")
    with pd.ExcelWriter(out) as w:
        res.to_excel(w, sheet_name="agreement", index=False)
        dis.to_excel(w, sheet_name="disagreements", index=False)
    print(f"\nWrote {out} (the 'disagreements' sheet is useful for the error analysis)")


# ------------------------------------------------------------------ tables
def paired_test(x, y, n_perm=10000, seed=0):
    """Two-sided paired permutation (sign-flip) test on the mean difference."""
    diffs = [b - a for a, b in zip(x, y)]
    obs = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    hits = sum(abs(sum(dd if rng.random() < .5 else -dd for dd in diffs) / len(diffs)) >= obs
               for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def cmd_tables(args):
    P = args.processed
    d = load_scores(P)
    tr, ex = d[d.task == "translate"], d[d.task == "explain"]
    sheets = {}

    # T1: RQ1 understanding
    sheets["RQ1_explain"] = (ex.groupby(["model", "condition"])[["j_accuracy", "j_hallucination"]]
                             .mean().round(2).unstack("condition"))
    # understanding vs application with first-mention context as well
    e2 = ex[ex.condition == "first_mention"][["id", "model", "j_accuracy"]].rename(columns={"j_accuracy": "explain_acc"})
    t2_ = tr[tr.condition == "first_mention"][["id", "model", "j_accuracy"]].rename(columns={"j_accuracy": "translate_acc"})
    if len(e2) and len(t2_):
        m2 = e2.merge(t2_, on=["id", "model"])
        sheets["understand_vs_apply_first"] = pd.crosstab(m2["explain_acc"], m2["translate_acc"])

    # T2: RQ2/RQ3 translation by condition
    t2 = tr.groupby(["model", "condition"])[["j_accuracy", "ref_match", "chrf"]].mean().round(2)
    t2 = t2.unstack("condition")
    sheets["RQ23_translate"] = t2.reindex(columns=[(m, c) for m in t2.columns.levels[0]
                                                   for c in COND_ORDER if (m, c) in t2.columns])

    # T3: each condition vs baseline, paired by instance (same model)
    rows = []
    for model, g in tr.groupby("model"):
        piv = g.pivot_table(index="id", columns="condition", values="j_accuracy")
        for c in COND_ORDER[1:]:
            if c in piv and "baseline" in piv:
                p = piv[["baseline", c]].dropna()
                rows.append({"model": model, "condition": c, "n": len(p),
                             "baseline": round(p["baseline"].mean(), 2),
                             "condition mean": round(p[c].mean(), 2),
                             "diff": round((p[c] - p["baseline"]).mean(), 2),
                             "p (paired permutation)": round(paired_test(p["baseline"], p[c]), 4)})
    sheets["RQ3_vs_baseline"] = pd.DataFrame(rows)

    # first-mention context vs local context, for both tasks
    rows = []
    for task, sub in (("explain", ex), ("translate", tr)):
        for model, g in sub.groupby("model"):
            piv = g.pivot_table(index="id", columns="condition", values="j_accuracy")
            if {"context", "first_mention"} <= set(piv.columns):
                p = piv[["context", "first_mention"]].dropna()
                rows.append({"task": task, "model": model, "n": len(p),
                             "local context": round(p["context"].mean(), 2),
                             "first mention": round(p["first_mention"].mean(), 2),
                             "diff": round((p["first_mention"] - p["context"]).mean(), 2),
                             "p (paired permutation)": round(paired_test(p["context"], p["first_mention"]), 4)})
    sheets["first_vs_context"] = pd.DataFrame(rows)

    # T4-T6: breakdowns of translation accuracy
    for col, name in (("category", "by_category"), ("term_transparency", "by_transparency"),
                      ("context_info", "by_context_info")):
        sheets[name] = (tr.groupby([col, "condition"])["j_accuracy"].mean().round(2)
                        .unstack("condition").reindex(columns=COND_ORDER))
        sheets[name]["n_instances"] = tr.groupby(col)["id"].nunique()

    # T7: translation strategies
    sheets["strategies"] = (pd.crosstab([tr["model"], tr["condition"]], tr["j_strategy"],
                                        normalize="index").round(2))

    # T8: understanding vs application: does a correct explanation predict a correct rendering?
    e = ex[ex.condition == "context"][["id", "model", "j_accuracy"]].rename(
        columns={"j_accuracy": "explain_acc"})
    t = tr[tr.condition == "context"][["id", "model", "j_accuracy"]].rename(
        columns={"j_accuracy": "translate_acc"})
    sheets["understand_vs_apply"] = pd.crosstab(e.merge(t, on=["id", "model"])["explain_acc"],
                                                e.merge(t, on=["id", "model"])["translate_acc"])

    out = os.path.join(P, "results.xlsx")
    with pd.ExcelWriter(out) as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31])
    for name, df in sheets.items():
        print(f"\n=== {name} ===\n{df.to_string()}")
    print(f"\nWrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sample", "agreement", "tables"])
    ap.add_argument("--processed", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"sample": cmd_sample, "agreement": cmd_agreement, "tables": cmd_tables}[args.command](args)


if __name__ == "__main__":
    main()
