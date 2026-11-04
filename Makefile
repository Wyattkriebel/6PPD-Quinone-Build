PY := ./.venv/bin/python -I
PIP := ./.venv/bin/pip

.PHONY: all setup test rotamers ligand validate screen design rebuild evaluate vina report denovo clean distclean

## full pipeline, stages 0-8
all: rotamers ligand validate screen design rebuild evaluate vina report

## create the virtualenv and install the package
setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e . pytest
	$(PIP) install meeko prody gemmi   # PDBQT prep for the Vina cross-check

## unit tests (fast; no network)
test:
	$(PY) -m pytest tests/ -q

## stage 0: harvest the side-chain rotamer library
rotamers:
	$(PY) scripts/00_build_rotamers.py

## stage 1: build and characterise 6PPD-quinone
ligand:
	$(PY) scripts/01_prep_ligand.py

## stage 2: prove the docking engine recovers known crystal poses
validate:
	$(PY) scripts/02_validate_docking.py --n-starts 28 --quiet

## stage 3: screen the scaffold panel
screen:
	$(PY) scripts/03_screen_scaffolds.py --n-starts 20

## stage 4: redesign the winning pocket
design:
	$(PY) scripts/04_design.py --n-starts 24 --max-mutations 10

## stage 7: rebuild designed structures from their reports (provenance check)
rebuild:
	$(PY) scripts/07_rebuild_structure.py

## stage 8: matched head-to-head evaluation; the authoritative numbers
evaluate:
	$(PY) scripts/08_evaluate.py --n-starts 18 --n-confs 180 --seeds 11 2027 90210 4242 777
	$(PY) scripts/08_evaluate.py --n-starts 18 --n-confs 240 --seeds 11 2027 90210

## regenerate docs/04-results.md from the stage JSON
report:
	$(PY) scripts/06_report.py

## stage 9: verify the scoring function against the official Vina binary
## and let real Vina arbitrate the design (needs tools/vina)
vina:
	$(PY) scripts/09_vina_crosscheck.py --exhaustiveness 32 --seeds 1 2 3

## stage 5 (optional): write GPU de-novo inputs
denovo:
	$(PY) scripts/05_prepare_denovo.py

## remove generated results, keep downloaded data
clean:
	rm -rf results

## also remove cached downloads and the virtualenv
distclean: clean
	rm -rf data .venv src/*.egg-info
