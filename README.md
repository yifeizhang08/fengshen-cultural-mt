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

The corpus data is **not included** in this repository. The Chinese original is in the public domain;
the English translation (Gu Zhizhong, *Creation of the Gods*) may be under copyright and is not
redistributed. The sentence alignment and glossary were compiled by the author and four classmates (2022-2024).

- Chinese original: public domain.
- English translation: Gu Zhizhong, *Creation of the Gods* (Library of Chinese Classics). It may
  still be under copyright, so it is used only for non-commercial research and is not redistributed.
- Sentence alignment and glossary (1,130 proper nouns): compiled manually by the author and four
  classmates during an undergraduate research project (2022-2024).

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

**RQ1 – explanation accuracy (0–2) and hallucination rate**

| Model | Accuracy: sentence | Accuracy: + context | Hallucination: sentence | Hallucination: + context |
|---|---|---|---|---|
| Qwen3.6-27B | 0.77 | 1.06 | 69% | 58% |
| Gemma-4-31B-it | 0.88 | 1.12 | 51% | 47% |
| Mistral-Small-3.2-24B | 0.64 | 0.91 | 75% | 60% |

**RQ2/RQ3 – term accuracy in translation (0–2)**

| Model | Baseline | Context | Knowledge | Context + Knowledge |
|---|---|---|---|---|
| Qwen3.6-27B | 1.89 | 1.85 | 1.90 | 1.92 |
| Gemma-4-31B-it | 1.86 | 1.88 | 1.95* | 1.95** |
| Mistral-Small-3.2-24B | 1.59 | 1.60 | 1.86**† | 1.77**† |

Paired permutation test against Baseline: \* p < .05, \*\* p < .01; † significant after Bonferroni
correction (9 comparisons). RefMatch (15–22%) and chrF++ (≈30) hardly differ across conditions.

## Repository structure

```
├── README.md
├── requirements.txt
├── annotation_guidelines.md
├── src/          # pipeline scripts (prompts are defined at the top of each script)
├── cluster/      # Blanca batch scripts and setup notes
├── resources/    # auxiliary lists (person_list.txt)
├── results/      # aggregated result tables only
└── data/         # not included; see Data
```
