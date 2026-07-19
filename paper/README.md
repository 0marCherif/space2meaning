# ACL paper

`main.tex` is the anonymous review draft and `references.bib` contains only the
works cited by the paper. `acl.sty` and `acl_natbib.bst` are unmodified copies
of the official ACL template, making this directory self-contained.

From this directory, with `latexmk`, `pdflatex`, and `bibtex` installed:

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

Without `latexmk`, run `pdflatex main.tex`, `bibtex main`, then `pdflatex
main.tex` twice. To prepare a camera-ready version, change
`\usepackage[review]{acl}` to `\usepackage{acl}` and replace the anonymous author
block with the final author and affiliation information.

The current environment does not include a TeX distribution, so the source was
checked structurally but no PDF is committed yet.
