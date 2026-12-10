# Evaluating Cultural Knowledge Understanding and Application in LLMs through *Creation of the Gods*

Course project for LING 5200 Computational Corpus Linguistics.  
Yifei Zhang

## Overview

This project examines how large language models understand culture-specific terms in context
and whether they can apply that understanding when translating from Chinese into English.
It uses a Chinese–English parallel corpus of *Creation of the Gods* (《封神演义》) and a bilingual
glossary of culture-specific names and terms.

Research questions:

- **RQ1:** How well do LLMs understand culture-specific terms in context?
- **RQ2:** Can LLMs apply this understanding in translation?
- **RQ3:** How do contextual information and explicit cultural knowledge, separately or together, affect translation quality?

All models are open-weight and run locally (on CU Boulder's Blanca cluster); no corpus text is
sent to an external API.

## Data

The data is included in this **private** repository for the author's own use. The English
translation may be under copyright: do not make this repository public or share it without first
removing `data/`.

- Chinese original: public domain.
- English translation: Gu Zhizhong, *Creation of the Gods* (Library of Chinese Classics). It may
  still be under copyright, so it is used only for non-commercial research and is not redistributed.
- Sentence alignment and glossary (1,130 proper nouns): compiled manually by the author and four
  classmates during an undergraduate research project (2022).

```
data/
├── raw/            # 100 per-chapter aligned Excel files + glossary
└── processed/      # outputs of all steps (corpus, sample, explanations, model outputs, scores)
```

## Pipeline

| Step | Script | Output (in `data/processed/`) | Where |
|---|---|---|---|
| 1 | `src/01_merge.py` | merged corpus with sentence IDs and quality flags | laptop |
| 2 | `src/02_glossary.py` | cleaned glossary, term occurrences | laptop |
| 3 | `src/03_sample.py` | stratified sample (`sample.xlsx`) | laptop |
| 3b | `src/03b_add_occurrence_info.py` | occurrence rank and first-mention passage of each term | laptop |
| 3c | `src/03c_supplement.py` | top-up of under-represented categories | laptop |
| – | manual annotation | `align_checked`, `term_transparency`, `context_info` (see `annotation_guidelines.md`) | by hand |
| 4 | `src/04_explanations.py` | draft cultural explanations → `explanations.xlsx`, then verified by hand | GPU |
| 5 | `src/05_run_models.py` | model explanations and translations (`model_outputs.jsonl`) | GPU |
| 6 | `src/06_judge.py` | automatic scores + LLM-as-a-judge scores (`scores.xlsx`) | GPU |
| 7 | `src/07_analyze.py` | manual check of the judge, agreement, result tables (`results.xlsx`) | laptop |

`src/hf_local.py` is the shared local-inference helper used by steps 5–6.
`cluster/` holds the Blanca batch scripts (`run_04/05/06.sbatch`) and setup notes (`cluster/README.md`).

```bash
pip install -r requirements.txt
python src/01_merge.py --input data/raw --output data/processed
python src/02_glossary.py ...
python src/03_sample.py ...

# on the cluster (see cluster/README.md)
sbatch cluster/run_05.sbatch <model-id> --limit 5        # pilot, then without --limit
HF_HOME=/projects/$USER/huggingface_cache sbatch cluster/run_06.sbatch zai-org/GLM-4-32B-0414

# back on the laptop
python src/07_analyze.py sample    --processed data/processed --n 40   # then score human_check.xlsx (h_* columns)
python src/07_analyze.py agreement --processed data/processed
python src/07_analyze.py tables    --processed data/processed
cp data/processed/results.xlsx results/                          # aggregated numbers only
```

Every model step resumes from its cache, so interrupted jobs can simply be resubmitted.

## Sampling

- Term matching: glossary terms are matched in the Chinese sentences longest-first; a match is
  kept only if one of the term's English renderings also appears in the aligned English sentence.
- Stratification: quotas balanced across 8 term categories, one instance per term, at least 20 per
  category where enough candidates exist (relaxed top-up in `03c_supplement.py`).
- Context: the 2 sentences before and after each target sentence.
- 27 of 146 instances (18%) are the term's first mention; median occurrence rank 6.
- Random seed: 42.
- Final sample: 146 instances.

## Annotation

Each instance is annotated by hand (`annotation_guidelines.md`):

- `align_checked`: the Chinese and English sentences are correctly aligned.
- `term_transparency` (0–2): how much the Chinese characters themselves reveal what the term is.
- `context_info` (0–2): how much the surrounding sentences explain the term.

## Experimental settings

Explanation task (RQ1): Baseline (sentence only) and Context.
Translation task (RQ2/RQ3): the full sentence is translated; scoring focuses on the term.

| Setting | Extra input |
|---|---|
| Baseline | none |
| Context | surrounding Chinese sentences (k = 2) |
| First mention | passage where the term first appears (two sentences on each side) |
| Knowledge | verified cultural explanation of the term (contains no reference English rendering) |
| Context + Knowledge | both |

- Explanation generator (step 4): `zai-org/GLM-4-32B-0414`; all 146 drafts verified against the Chinese text (113 minor edits, 33 rewrites; 45 drafts, 31%, contained factual errors).
- Evaluated models: `Qwen/Qwen3.6-27B`, `google/gemma-4-31B-it`, `mistralai/Mistral-Small-3.2-24B-Instruct-2506`
  (bf16, greedy decoding).
- Judge model: `zai-org/GLM-4-32B-0414` (not one of the evaluated models), validated on a manually
  scored subset of 40 outputs.
- Metrics: term accuracy (0–2, judge), translation strategy (judge), hallucination (explanations,
  judge), use of the reference rendering (`ref_match`), sentence-level chrF++.

## Results

Full tables: `results/results.xlsx` (aggregated scores only; written by `07_analyze.py tables`).

**Judge reliability** (40 outputs): exact agreement 0.70, quadratic-weighted κ = 0.76
(explanations 0.50 / 0.66, the judge being stricter; translations 0.90 / 0.46).

**RQ1 – explanation accuracy (0–2)**

| Model | Sentence | + Local context | + First mention |
|---|---|---|---|
| Qwen3.6-27B | 0.77 | 1.06 | 1.16 |
| Gemma-4-31B-it | 0.88 | 1.12 | 1.18 |
| Mistral-Small-3.2-24B | 0.64 | 0.91 | 1.03 |

Hallucination rate falls from 51–75% (sentence) to 47–60% (local context) and 39–50% (first mention).

**RQ2/RQ3 – term accuracy in translation (0–2)**

| Model | Baseline | Context | First mention | Knowledge | Context + Knowledge |
|---|---|---|---|---|---|
| Qwen3.6-27B | 1.89 | 1.85 | 1.88 | 1.90 | 1.92 |
| Gemma-4-31B-it | 1.86 | 1.88 | 1.93* | 1.95* | 1.95** |
| Mistral-Small-3.2-24B | 1.59 | 1.60 | 1.66 | 1.86**† | 1.77**† |

Paired permutation test against Baseline: \* p < .05, \*\* p < .01; † significant after Bonferroni
correction (12 comparisons). RefMatch (14–23%) and chrF++ (≈30) hardly differ across conditions.

**Main observations**

- Models explain the terms poorly (about 1/2) and often invent facts. Context helps a little;
  the passage where the term first appears helps slightly more, but differences from local context
  are not significant.
- For translation, local context does not help: 130 of 146 instances (89%) have an uninformative context.
  The first-mention passage gives small, mostly non-significant gains. An explicit explanation helps most,
  especially for the weakest model and for opaque terms (+0.23 vs +0.05 for transparent terms).
- Understanding and translating are largely dissociated. With local context, about 80% of term translations
  are correct whether the model's explanation was wrong (79%) or correct (81%). With the first-mention passage,
  a weak link appears (72% vs 87–89%). Literal translation (≈40%) is the main strategy.

**Limitations**: judge checked by another LLM rather than humans; both context conditions use two sentences
on each side; explanations include pinyin, which may encourage transliteration; some subgroups are small.

## Repository structure

```
├── README.md
├── requirements.txt
├── annotation_guidelines.md
├── src/          # pipeline scripts (prompts are defined at the top of each script)
├── cluster/      # Blanca batch scripts and setup notes
├── resources/    # auxiliary lists (person_list.txt)
├── results/      # aggregated result tables only
└── data/         # tracked in this private repo; remove before any public release
```
