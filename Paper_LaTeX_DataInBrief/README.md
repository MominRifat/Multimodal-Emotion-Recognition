# Data in Brief article: BanglaVoiceSent

Data Article in the Data in Brief layout (A4, Charter font, ARTICLE INFO / ABSTRACT front matter, Specifications Table, Elsevier numbered references). Every number comes from the real dataset files and the trained baseline models (28 Nov 2026).

## Structure

```
Paper_LaTeX/
├── main.tex                 layout, title, authors, front matter; dataset name/link macros
├── references.bib           23 references (all cited)
├── sections/
│   ├── 00_abstract.tex
│   ├── 01_specifications.tex   Specifications Table
│   ├── 02_value.tex            1. Value of the Data
│   ├── 03_background.tex       2. Background + Table 1 (comparison with other datasets)
│   ├── 04_data_description.tex 3. Data Description (Tables 2-3, Figs. 1-3)
│   ├── 05_methods.tex          4. Experimental Design, Materials and Methods (Tables 4-5, Figs. 4-6)
│   └── 06_endmatter.tex        Limitations, Ethics, CRediT, Data Availability, Acknowledgments, AI and competing-interest declarations
├── tables/tab_speakers.tex  generated
├── figures/                 6 figures (vector PDF)
└── scripts/                 make_dib_figures.py (schematics), make_paper_assets.py (data figures/tables)
```

## Compile (Overleaf)
New Project -> Upload Project -> `Paper_LaTeX_DataInBrief.zip` (NOT `Paper_LaTeX_research_article.zip`) -> Menu: Compiler pdfLaTeX, Main document `main.tex` -> Recompile (2-3 times for references).

## Fill in before submission (search for `[`)
- `main.tex`: dataset name (`\datasetname`, currently the suggestion **BanglaVoiceSent**), `\datasetlink`, `\datasetdoi`, `\dataseturl`, authors, affiliations, e-mail.
- `01_specifications.tex`: recording devices, environment, period; city/region; institution.
- `04_data_description.tex`: how the sentences were written and checked; speaker age/region; reading instruction; archive names.
- `05_methods.tex`: why speaker S09 is withheld from the baselines.
- `06_endmatter.tex`: ethics/consent, CRediT roles, Mendeley reference, acknowledgments, AI-use declaration (delete if no AI tool was used).

## Prepare the Mendeley Data upload so it matches the paper
| Current file | Name in the paper |
|---|---|
| speaker folders (real names) | `audio/S01` ... `audio/S12` (alphabetical order of the current folder names) |
| `Copy of Data Collect (group D).xlsx` | `metadata/sentence_script.xlsx` |
| `dataset_audio_metrics.csv` | `metadata/audio_metadata.csv` (replace speaker names by S01-S12) |
| `Model train/data/bangla_multimodal_dataset.csv` | `metadata/multimodal_index.csv` (replace speaker names, fix paths) |

Speaker code mapping: S01 Abdullah, S02 Abidur, S03 Famin, S04 Jannatul, S05 Mahathir, S06 Montasim, S07 Rafiqul, S08 Raisha, S09 Sabekun (withheld from baselines), S10 Samiur, S11 Sanjeda, S12 Shahzadi. Also normalise class folder names (`Negetive`, `positivee`, `Negative dataset` ... -> `Negative`, `Neutral`, `Positive`) and remove nested subfolders.

## The previous research-article version
`../Paper_LaTeX_research_article/` keeps the long Q1-style manuscript (theory section, 16 figures) if a separate research paper is written later.
