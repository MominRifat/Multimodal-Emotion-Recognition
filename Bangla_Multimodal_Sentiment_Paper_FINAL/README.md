# Research article (model paper): Bangla multimodal sentiment

Model-focused research article, typeset in the Elsevier journal style of the reference paper (A4, Charter 10/12 pt, 2.1 cm side margins, journal header, ARTICLE INFO / ABSTRACT, 9 pt captions, page number top right). Target length: about 12 pages. All numbers come from the trained models (28 Nov 2026).

## Upload to Overleaf
`Paper_LaTeX_ModelPaper.zip` -> New Project -> Upload Project -> Compiler pdfLaTeX, Main document `main.tex` -> Recompile 2-3 times.

## Structure
```
main.tex                      layout, journal header, title, authors, ARTICLE INFO / ABSTRACT
sections/00_abstract.tex
sections/01_introduction.tex  motivation, RQ1-RQ4, contributions
sections/02_related_work.tex  Bangla resources (Table 1), fusion methods
sections/03_dataset.tex       corpus summary (Fig. 1)
sections/04_methodology.tex   encoders, regularisation, fusion operators (Figs. 2-3), Proposition 1 + proof, loss
sections/05_experiments.tex   leakage-free protocol (Algorithm 1), metrics, hyperparameters (Table 2)
sections/06_results.tex       main results (Table 3), significance (Table 4), confusion matrices (Fig. 4)
sections/07_discussion.tex    why concatenation wins, complementarity, speakers (Fig. 5), t-SNE (Fig. 6), cost (Table 5)
sections/08_conclusion.tex    RQ answers, limitations, CRediT, data, ethics, AI and competing-interest declarations
tables/, figures/, references.bib (39 references), scripts/
```

## Fill in (search for `[`)
`main.tex`: journal name/short name/URL, publisher, authors, affiliations, e-mail, dates, dataset and code links.
`03_dataset.tex`: how sentences were written; why S09 is withheld.
`08_conclusion.tex`: CRediT roles, ethics/consent, AI-use declaration, acknowledgments.
If the target journal is not published by Elsevier, change `\publisher` and the header text in `main.tex`.

## Other versions kept as backup
- `../Paper_LaTeX_DataInBrief/` : Data in Brief data article.
- `../Paper_LaTeX_research_article/` : long version with all 16 figures.
