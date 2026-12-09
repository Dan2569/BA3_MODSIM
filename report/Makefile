MAIN = main

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex ulb-template.sty bibliography.bib
	lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	biber $(MAIN)
	lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	cp $(MAIN).pdf ../docs/rapport_final.pdf

zip:
	cd ../.. && zip -r BA3_MODSIM.zip BA3_MODSIM \
	  -x "*/__pycache__/*" "*/.git/*" "*/.vscode/*" "*/.ipynb_checkpoints/*" \
	     "*.aux" "*.log" "*.out" "*.toc" "*.bbl" "*.bcf" "*.blg" "*.run.xml" \
	     "*.fls" "*.fdb_latexmk" "*.synctex.gz" \
	     "BA3_MODSIM/notebooks/cache/*" \
	  && zip BA3_MODSIM.zip BA3_MODSIM/notebooks/cache/

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.bcf *.blg *.run.xml *.fls *.fdb_latexmk *.synctex.gz $(MAIN).pdf
.PHONY: all clean zip
