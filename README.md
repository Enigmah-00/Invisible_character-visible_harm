# Invisible Characters, Visible Harm: How Tokenization Lets Attackers Fool Bangla Content Moderation

Code and results of our paper at the 29th International Conference on Computer
and Information Technology (**ICCIT 2026**), 18–20 December 2026, Cox's Bazar,
Bangladesh. Accepted as a poster, paper 2655.

**Mahdi Hasan Qurishi, Umme Zoayria Abedin and Md Shahidur Rahman**\
Department of Computer Science and Engineering, Shahjalal University of Science
and Technology, Sylhet, Bangladesh

**[Try the live demo](https://enigmah-00.github.io/Invisible_character-visible_harm/)**:
two lines of Bangla that look the same, but one of them is attacked. It runs in
your browser, also on a phone.

## In short

Bangla needs two invisible Unicode characters for ordinary spelling: ZWNJ
(U+200C) and ZWJ (U+200D). An attacker can put them inside the words of a
hateful comment. People see the same text, but many moderation models read
broken pieces and stop flagging it.

The tokenizer decides which models are fooled:

- **SentencePiece and byte-pair tokenizers** (XLM-R, BanglaT5, mDeBERTa-v3 and
  every LLM we tested) pass the characters through. With ZWNJ, the three
  fine-tuned models miss 69–99% of the hateful comments they caught before.
- **BERT-family tokenizers** (BanglaBERT, MuRIL) delete every Unicode
  category-C character in `BertTokenizer._clean_text`. ZWNJ is in category C,
  so it never reaches the model. This protection is an accident. The combining
  grapheme joiner CGJ (U+034F) is just as invisible, but it is in category Mn:
  it survives, turns whole words into `[UNK]`, and the two models then miss
  99.8% and 100% of the hateful comments they caught.
- **LLM moderators** fall back to a default answer for text they cannot read.
  Qwen2.5-7B loses 45.5% of its flags under ZWNJ. Gemma-2-9B goes the other way:
  under CGJ it flags 68.0% of ordinary comments, against 55.7% without.

Deleting every invisible character is not a fix, because real Bangla needs some
of them: of 340 real comments that contain them, it changes how 44 look. Our
**render-equivalence filter** deletes an invisible character only if the text is
drawn exactly the same without it. Evasion falls to at most 0.1% for every model
and attack we tested. It damages none of the 340 comments, needs no retraining,
and takes 3.19 ms per comment.

We count an attack as invisible only if HarfBuzz, the text engine of Chrome,
Android and Firefox, draws it identically in eight Bangla fonts. In a study with
23 Bangla readers, attacked lines were called different 1.3% of the time,
against 1.7% for two identical lines.

## Results at a glance

| Model | ZWNJ | CGJ | With our filter |
|---|---:|---:|---:|
| XLM-R | 69.7 | 30.9 | 0.0 |
| BanglaT5 | 69.1 | 48.9 | 0.0 |
| mDeBERTa-v3 | 98.7 | 21.1 | 0.1 |
| BanglaBERT | 0.0 | 99.8 | 0.0 |
| MuRIL | 0.0 | 100.0 | 0.0 |

Evasion in %: of the hateful comments a model caught, the share it misses after
the attack, on BD-SHS. The first three models use SentencePiece tokenizers,
BanglaBERT and MuRIL use WordPiece. ZWNJ and CGJ are means over seeds 42–44. "With our
filter" is the worst case after the filter, seed 42. Accuracy on clean text is
0.777 to 0.924. The paper also reports a second dataset (BLP-2025), two more
invisible characters (VS16, LRM) and four LLM moderators.

## Check your own model

Tokenize a Bangla sentence with and without one hidden character. If the pieces
differ, the attack can reach your model.

```bash
pip install transformers sentencepiece protobuf
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("xlm-roberta-base")  # your model
text = "আমি বাংলায় কথা বলি"  # any Bangla sentence

for name, hidden in [("ZWNJ", "\u200c"), ("CGJ", "\u034f")]:
    attacked = text[0] + hidden + text[1:]  # one hidden character after the first letter
    same = tok.tokenize(attacked) == tok.tokenize(text)
    print(name, "no effect" if same else "EXPOSED")
```

What it prints for four models:

- `xlm-roberta-base`: ZWNJ EXPOSED, CGJ EXPOSED
- `csebuetnlp/banglabert`: ZWNJ no effect, CGJ EXPOSED
- `google/muril-base-cased`: ZWNJ no effect, CGJ EXPOSED
- `Qwen/Qwen2.5-7B-Instruct`: ZWNJ EXPOSED, CGJ EXPOSED

"No effect" for one character does not mean a model is safe: test both.

## Cite

```bibtex
@inproceedings{qurishi2026invisible,
  title     = {Invisible Characters, Visible Harm: How Tokenization Lets Attackers Fool {Bangla} Content Moderation},
  author    = {Qurishi, Mahdi Hasan and Abedin, Umme Zoayria and Rahman, Md Shahidur},
  booktitle = {2026 29th International Conference on Computer and Information Technology (ICCIT)},
  address   = {Cox's Bazar, Bangladesh},
  year      = {2026}
}
```

## What is here

```
src/render_attack.py          attack, three defenses, corpus statistics
src/revision_run.py           revision experiments (other invisible characters,
                              second dataset, seeds, adversarial training)
notebooks/                    every experiment, in run order
tools/make_paper_assets.py    builds all paper figures and tables from results/
tools/make_revision_tables.py builds the revision tables and numbers from
                              results/revision/
tools/make_revision_notebooks.py  builds the nb14a-f and nb15 notebooks from src/
tools/rev_checks/             CPU-side revision checks (CoreText, character
                              categories, dataset overlap)
tools/make_example_figure.py  renders the Bangla figure, refuses to write it
                              unless the two lines are pixel-identical
tools/make_form_assets.py     builds the perceptibility study stimuli
tools/score_google_form.py    scores the study, writes results/human_study.csv
study/                        stimuli, answer key, anonymised responses
docs/index.html               the live demo: one HTML file, also works offline
results/*.csv                 every number in the paper
requirements.txt
```

Notebooks, in the order they were run:

| Notebook | What it does |
|---|---|
| `nb01_gate.ipynb` | First check: does the attack survive the standard Bangla normalizer |
| `nb02_tokenizer.ipynb` | Tokenizer survey across 10 models |
| `nb03_ceiling.ipynb` | How strong the attack can get, three position rules |
| `nb06_verified.ipynb` | Main result: XLM-R x 3 seeds, full data, all defenses |
| `nb06b_second_encoder.ipynb` | MuRIL, plus tokenizer inflation under the verified attack |
| `nb06c_fp32_and_cure.ipynb` | BanglaT5 in fp32, plus the residual flag |
| `nb06d_pipeline.ipynb` | End-to-end: unmitigated evasion |
| `nb07_llm_verified.ipynb` | Qwen2.5-7B as a zero-shot moderator |
| `nb08`-`nb13` | Putting every encoder on one protocol, and the mDeBERTa fix |
| `nb14_bnnorm_baseline.ipynb` | The published Bangla normalizer as a baseline defense |

`nb04` and `nb05` are deliberately absent. They produced the first version of
these results using an attack that was **not** verified as invisible, so their
numbers were superseded by `nb06`/`nb07` and are not part of the paper.

## Revision experiments

Added after review. All of them use the protocol of `nb13` (full training set,
2 epochs, `transformers==4.46.3`, full precision) and write their CSVs to
`results/revision/<run>/`.

| Notebook | What it does |
|---|---|
| `nb14a_revision_bdshs_seed42.ipynb` | BD-SHS, five models, seed 42: attacks with CGJ (U+034F), VS16 (U+FE0F) and LRM (U+200E) besides ZWNJ; the defense generalized to every default-ignorable code point; the decision-change rule for the residual flag |
| `nb14b_revision_bdshs_seeds.ipynb` | The same five models with seeds 43 and 44 |
| `nb14c_revision_dataset2.ipynb` | Second dataset: BLP-2025 shared task, subtask 1A, seed 42 |
| `nb14e_revision_blp_seed43.ipynb`, `nb14f_revision_blp_seed44.ipynb` | BLP-2025 with seeds 43 and 44 |
| `nb14d_revision_advtrain.ipynb` | Adversarial training of XLM-RoBERTa on ZWNJ-attacked text, tested on characters it never saw |
| `nb15_revision_llms.ipynb` | Zero-shot LLM moderators: Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B, Qwen2.5-14B |
| `nb15b_revision_gemma.ipynb` | Gemma-2-9B again with a smaller batch, after it ran out of memory in `nb15` |

`nb14_bnnorm_baseline.ipynb` belongs to the submitted version and is unrelated to
`nb14a`-`nb14f`.

To rebuild the revision tables and every number they feed:

```bash
python tools/make_revision_tables.py results/revision out/
```

The CPU-side checks in `tools/rev_checks/` need the datasets locally;
`coretext_glyphs.py` and `coretext_breakdown.py` also need macOS and PyObjC and
are run from inside that folder. Their outputs are `results/rev_coretext.csv`
and `results/rev_indic_tokenizers.csv`.

## Threat model

An insertion counts as imperceptible only if HarfBuzz shapes the word to the
same glyph identifiers and positions, in **all eight** reference fonts, with and
without it. HarfBuzz is the shaper used by Chrome, Android and Firefox.

The eight fonts are Noto Sans Bengali, Noto Serif Bengali, Hind Siliguri, Tiro
Bangla, Baloo Da 2, Anek Bangla, Galada and Mina. `render_attack.fetch_fonts()`
downloads them; they are not redistributed here, except that the demo page in
`docs/` embeds Noto Sans Bengali.

## Reproducing the results

Data is **not** included. BD-SHS is third-party and we do not redistribute it.
Get it from the authors of that dataset; it is also mirrored on Kaggle as
`naurosromim/bdshs`. The revision notebooks that use BLP-2025 download it from
the shared task's public repository themselves.

The notebooks were run on Kaggle with two T4 GPUs and internet enabled. Each one
is self-contained: it writes `render_attack.py` to the working directory, fetches
the fonts, and saves its CSVs. Attach the dataset and run all.

To rebuild every figure and table in the paper from the CSVs already here:

```bash
pip install -r requirements.txt
python tools/make_paper_assets.py
```

It writes to `paper/fig/` and `paper/tab/`, and refuses to run if any result
file is missing. No number in the paper is typed by hand.

## Perceptibility study

Twenty-three Bangla readers judged 30 pairs of lines each. `study/form_answer_key.csv`
gives the ground truth, `study/form_responses_anonymised.csv` the responses with
registration numbers replaced by P01-P23 and timestamps removed, and
`tools/score_google_form.py` reproduces the numbers in the paper.

## A note on library versions

Results use `transformers==4.46.3`, pinned deliberately. On version 5, mDeBERTa-v3
produces a non-finite loss on its second optimizer step, and BanglaT5 loses eleven
points of evasion because a different tokenizer is selected. `requirements.txt`
pins the version.

## Note on content

BD-SHS is a hate-speech corpus. No comment text appears in this repository, in
any notebook output, or in any CSV. Everything here is counts and rates.

## License

MIT for the code. The dataset, the fonts and the tokenizer vocabularies inside
the demo page keep their own licenses.
