# Final report (course LaTeX template)

Two-page report in the course template (CVPR 2026 author kit: `cvpr.sty`, `ieeenat_fullname.bst`,
`main.tex`, `preamble.tex`, unchanged except the title, authors, `graphicx` and the references in
`main.bib`). The long version with every detail is `notes/report/REPORT.md`; every number here
comes from it and from the files it names.

Build (TeX Live):

```bash
cd notes/report/latex && latexmk -pdf main.tex
```

The two figures and their plotted values (`fig_curves.*`: training logs; `fig_tradeoff.*`: final
evaluation summaries in `notes/results/`) are drawn from committed files only:

```bash
.venv/bin/python notes/report/latex/make_figure.py
```

`main.pdf` is committed so the report can be read without building it.
