# Shortcuts.  On Windows without make, use the python commands shown in README.md.
PY ?= python

.PHONY: install test all quick clean
install:   ## install the dependencies
	$(PY) -m pip install -r requirements.txt
test:      ## fast unit tests of the formulas (a few seconds)
	$(PY) -m pytest -q
all:       ## reproduce every table and figure (4 to 15 minutes)
	$(PY) run_all.py
quick:     ## everything except the two long scripts
	$(PY) run_all.py --quick
clean:     ## delete all generated results
	rm -rf results/figures/* results/tables/* results/data/* results/logs/*
