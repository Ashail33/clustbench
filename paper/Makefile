# Build both papers. Requires a TeX distribution (pdflatex + bibtex) and,
# for `make figures`, matplotlib.
PAPERS = clustbench/clustbench.pdf algorithms/algorithms.pdf

all: $(PAPERS)

check:
	python scripts/check_results.py

figures:
	python scripts/make_figures.py

%.pdf: %.tex references.bib $(wildcard figures/*.pdf)
	cd $(dir $<) && pdflatex -interaction=nonstopmode $(notdir $<) >/dev/null \
	  && bibtex $(basename $(notdir $<)) >/dev/null \
	  && pdflatex -interaction=nonstopmode $(notdir $<) >/dev/null \
	  && pdflatex -interaction=nonstopmode $(notdir $<) >/dev/null

clean:
	rm -f */*.aux */*.bbl */*.blg */*.log */*.out

.PHONY: all check figures clean
