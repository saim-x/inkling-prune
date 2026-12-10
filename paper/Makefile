.PHONY: all figures pdf arxiv clean

PYTHON ?= python3
PDF_OUT := saim2026_loop_aware_moe_compression.pdf
BUILD_DIR := build

all: figures pdf arxiv

figures:
	$(PYTHON) scripts/generate_paper_figures.py

pdf:
	mkdir -p $(BUILD_DIR)
	pdflatex -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex
	BIBINPUTS="$(CURDIR):" bibtex $(BUILD_DIR)/main
	pdflatex -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex
	pdflatex -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex
	cp $(BUILD_DIR)/main.pdf $(PDF_OUT)

arxiv: pdf
	$(PYTHON) -c "import tarfile; from pathlib import Path; p=Path('.'); tf=tarfile.open('arxiv_submission.tar.gz','w:gz',format=tarfile.USTAR_FORMAT); [tf.add(s,arcname=a) for s,a in [('main.tex','main.tex'),('build/main.bbl','main.bbl'),('references.bib','references.bib')]+[(str(f),f'figures/{f.name}') for f in sorted(Path('figures').glob('*.pdf'))]]; tf.close(); print('Built arxiv_submission.tar.gz')"

clean:
	rm -rf $(BUILD_DIR)
