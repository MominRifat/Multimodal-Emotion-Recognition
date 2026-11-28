# Paper: When Simple Fusion Wins (Bangla multimodal sentiment)

Elsevier `elsarticle` manuscript. Every number, table and data figure comes from the real experiment outputs in `../Model train/` (run of 28 Nov 2026).

## Folder structure

```
Paper_LaTeX/
├── main.tex              preamble, title, authors, placeholders, section order
├── references.bib        40 references (all cited)
├── highlights.txt        Elsevier highlights (separate submission file)
├── sections/
│   ├── 00_abstract.tex
│   ├── 01_introduction.tex
│   ├── 02_related_work.tex
│   ├── 03_dataset.tex
│   ├── 04_methodology.tex     main technical section + Proposition 1 (proof)
│   ├── 05_experimental_setup.tex   protocol, Algorithm 1, metrics, hyperparameters
│   ├── 06_results.tex
│   ├── 07_analysis.tex        why concat wins, complementarity, speakers, limitations
│   ├── 08_conclusion.tex
│   ├── 09_declarations.tex    CRediT, data availability, ethics, AI-use statement
│   └── 10_appendix.tex        training curves, reproducibility checklist
├── tables/               generated .tex tables (do not edit by hand; regenerate)
├── figures/              16 figures (PDF vector + 2 PNG training curves)
└── scripts/
    ├── make_paper_assets.py   regenerates all data figures/tables from the results
    └── paper_numbers.json     every number used in the text
```

## Compile

**Overleaf (recommended):** New Project -> Upload Project -> upload `Paper_LaTeX.zip` (in the parent folder). Main document: `main.tex`. Compiler: pdfLaTeX. Overleaf runs BibTeX automatically.

**Local:** `pdflatex main` -> `bibtex main` -> `pdflatex main` -> `pdflatex main` (needs TeX Live or MiKTeX with `elsarticle`).

For the line-numbered review version, change the first line of `main.tex` to `\documentclass[review,12pt]{elsarticle}`.

## What you must fill in before submission

Search the project for `[` placeholders:

| Where | Placeholder |
|---|---|
| `main.tex` | `\datasetname`, `\datasetlink`, `\codelink`, journal name, all author names, affiliations, e-mail |
| `sections/03_dataset.tex` | how sentences were written/checked; speaker details (age, region), devices/environment, reading instruction; why S09 is withheld; listening test if done |
| `sections/09_declarations.tex` | CRediT roles, ethics/consent, funding, **generative-AI declaration** (Elsevier requires it if AI tools were used) |

## Regenerating figures and tables

```
cd scripts
python make_paper_assets.py --steps diagrams,data
python make_paper_assets.py --steps rep,complexity
```

(Split into two runs because the PC has little free RAM.) No training or feature extraction happens.

## Before submission: checks

1. **References:** verify every entry against its DOI (pages, volumes, spelling). Entries marked `VERIFY` in `references.bib` use `and others` for an incomplete author list.
2. **Optional experiments that strengthen the paper (see Limitations):**
   - rerun `audio_only` with `--epochs 60` (it hit the 35-epoch cap), then rerun the asset script;
   - speaker-disjoint runs (`--split_strategy speaker_disjoint`);
   - a listening test on ~300 clips with Cohen's kappa.
3. Speaker names never appear in the paper; IDs S01-S12 follow alphabetical order of the folder names.

## Alternative titles

- Fusing Bangla-BERT and Wav2Vec2 for Spoken Sentiment Analysis: A Speaker-Rich Corpus and a Leakage-Free Benchmark
- Text and Voice Together: Multimodal Sentiment Analysis of Read Bangla Speech under Sentence-Disjoint Evaluation
