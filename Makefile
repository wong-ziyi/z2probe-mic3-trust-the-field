# Offline validation, test, and real-data holography evaluation and statistical verification.
PYTHON ?= python
override export OPENBLAS_NUM_THREADS := 1
override export OMP_NUM_THREADS := 1
override export MKL_NUM_THREADS := 1

.PHONY: install test replay verify-stats dashboard fetch-eval clean

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	$(PYTHON) -m pytest -q

replay:
	$(PYTHON) scripts/evaluate_holography.py --mode synthetic --seed 0 --out runs/replay

verify-stats: results/benchmark_summary.json results/per_case_metrics.json
	$(PYTHON) scripts/recompute_benchmark_stats_3_20.py

dashboard:
	mkdir -p runs/replay
	test -s runs/replay/results.json || $(MAKE) replay
	$(PYTHON) scripts/build_review_dashboard.py runs/replay -o runs/replay/dashboard.html

# Optional 11.97 GB of upstream CC-BY-4.0 data. No input is needed for replay.
fetch-eval:
	$(PYTHON) scripts/fetch_artifacts.py --tier eval

# Keep downloaded artifacts, recordings and the published dashboard.
clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find src scripts tests -type d -name __pycache__ -prune -exec rm -rf {} +
