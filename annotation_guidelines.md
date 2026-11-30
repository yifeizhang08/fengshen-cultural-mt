# Annotation Guidelines

Manual annotation of the sampled instances in `data/processed/sample.xlsx`.
Each row is one culture-specific term (`zh_term`) in one sentence (`zh` / `en`),
with two sentences of Chinese context on each side (`context_before`, `context_after`).

Four columns are annotated by hand:

| Column | Values | Question |
|---|---|---|
| `align_checked` | y / n | Is the Chinese–English pair correctly aligned, with the term translated? |
| `term_transparency` | 0 / 1 / 2 | How much does the term's wording alone reveal? |
| `context_info` | 0 / 1 / 2 | How much does the context add beyond the literal meaning? |
| `note` | free text | Anything worth remembering for error analysis |

`explanation` is left empty here; it is filled in step 4.

---

## 1. `align_checked` (y / n)

Compare `zh` with `en`.

- **y**: the English translates this Chinese sentence (possibly abridged, reordered,
  split or merged), **and the part containing the term is translated**.
- **n**: any of the following
  - the English belongs to the previous or next sentence (misalignment);
  - only a fragment is translated and the term is not in it;
  - `en_term_matched` actually refers to something else in the sentence.

Rows marked **n** are replaced later by another term from the same category.

---

## 2. `term_transparency` (0 / 1 / 2)

Look **only at the term itself**, ignoring the sentence and context.
What could a reader infer from the characters alone?

| Score | Meaning | Examples |
|---|---|---|
| 0 | Nothing can be inferred | transliterated personal or place names: 哪吒, 余化 |
| 1 | Only the general type is clear (a person, a hall, a weapon), not what it is or does | 九间殿, 乾坤圈 |
| 2 | The wording largely states its function or nature | 招妖旛, 打神鞭, 捆仙绳 |

---

## 3. `context_info` (0 / 1 / 2)

Read **only `context_before`, `zh` and `context_after`**. Do not use your own knowledge
of the novel. Score what the context tells a reader **beyond the literal meaning**
already captured by `term_transparency`.

| Score | Meaning |
|---|---|
| 0 | The context adds nothing beyond the literal meaning |
| 1 | A partial clue: who uses it, in what situation, what kind of thing it is |
| 2 | A concrete description of its appearance, function or effect |

**Cultural background is out of scope.** Who it belongs to, its religious status,
its role in the larger plot: such information almost never appears in local context,
and it is exactly what the *Knowledge* setting supplies. `context_info` only covers
*what it is and what it does*.

---

## General rules

- **When unsure, choose the lower score.** Consistency across all items matters more
  than getting each borderline case "right".
- Annotate the first 10 items, then re-read them before continuing, to make sure
  the standard has not drifted.
- Save as `.xlsx` (not `.csv`) to avoid encoding problems, and back up the file:
  `data/` is not tracked by git.

---

## Worked example

> 白光之上，悬出一首旛来，光分五彩，瑞映千条，名曰"招妖旛"。不一时，悲风飒飒，惨雾迷漫，阴云四合，风过数阵，天下群妖俱到行宫听候法旨。娘娘吩咐彩云："着各处妖魔且退；只留轩辕坟中三妖伺候。"

Term: **招妖旛**

| Column | Value | Reason |
|---|---|---|
| `term_transparency` | 2 | 招妖 "summon demons" + 旛 "banner": a literal rendering already conveys its function. |
| `context_info` | 2 | Appearance (a banner hanging above white light, five-coloured rays) and effect (all demons gather to await orders) are described. |
| `note` | 字面和上下文都充分，但缺少女娲背景 | The context does not say that 娘娘 is Nüwa, that the banner is hers, or that the three demons will go on to bring down the Shang: this is cultural/plot background for the *Knowledge* setting. |

---

## How the annotations are used

Instances can be grouped by the two scores, for example:

- **transparent terms** (`term_transparency` = 2): a literal translation may suffice;
  context and knowledge are expected to help little;
- **opaque term, informative context** (`term_transparency` ≤ 1, `context_info` ≥ 1):
  the clearest test of the *Context* setting;
- **opaque term, uninformative context** (both ≤ 1 / 0): only external *Knowledge* can help.

Comparing the four translation settings across these groups shows when context
and knowledge help, rather than only whether they help on average.
