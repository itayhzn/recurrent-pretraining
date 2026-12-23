# Rebuilds the exhibits from the experiment outputs and compiles the manuscript.
# LA_RUN points at the directory that holds the unzipped experiment outputs (default: ../outputs/hpc_run).
# The follow-up experiments on Huginn are read from ../outputs/followup: 07_followup.py computes the statistics
# (once per precision) and 08_followup_exhibits.py writes the tables, figures and number macros.
PY ?= python3
SCRIPTS = 01_setup_accuracy 02_prediction 03_family 04_selectivity 05_function 06_closed_loop

all: pdf

exhibits:
	cd analysis && for s in $(SCRIPTS); do $(PY) $$s.py || exit 1; done

followup:
	cd analysis && $(PY) 07_followup.py q16 q17 q20 q15 q21 q22 q23 geom noise q25
	cd analysis && LA_PREC=fp32 $(PY) 07_followup.py q15 q16 q17 q20 geom
	cd analysis && $(PY) 08_followup_exhibits.py

cache:
	cd analysis && $(PY) 00_build_cache.py

pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex

.PHONY: all exhibits followup cache pdf clean
