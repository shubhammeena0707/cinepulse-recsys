PYTHON ?= python

.PHONY: quickstart status data data-full index test lint eval charts report serve

quickstart:
	$(PYTHON) -m entertainment_engine quickstart

status:
	$(PYTHON) -m entertainment_engine status

data:
	$(PYTHON) -m entertainment_engine data --source movielens

data-full:
	$(PYTHON) -m entertainment_engine data --source imdb-tmdb --with-movielens

index:
	$(PYTHON) -m entertainment_engine build-index

test:
	$(PYTHON) -m pytest --cov=entertainment_engine --cov-report=term-missing --cov-fail-under=80 -v

lint:
	$(PYTHON) -m ruff check src tests recommend.py
	$(PYTHON) -m mypy src recommend.py

eval:
	$(PYTHON) -m entertainment_engine evaluate

charts:
	$(PYTHON) -m entertainment_engine charts

report: eval charts
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda_and_results.ipynb

serve:
	$(PYTHON) -m entertainment_engine serve --host 0.0.0.0 --port 8000
