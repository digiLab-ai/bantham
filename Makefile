.PHONY: setup test lint format notebook docs clean

# The commit hooks' own environments are built with pip from this index, whatever
# pip is otherwise pointed at (a private index with an expired login breaks them).
HOOKS_INDEX ?= https://pypi.org/simple

## setup: lock, create .venv, install everything (including the notebook extras) and
## build the commit hooks. poetry.lock is not committed, so it is refreshed here
## whenever pyproject changes.
setup:
	poetry lock
	poetry install --extras "hub pandas notebook" --with dev,docs
	PIP_INDEX_URL=$(HOOKS_INDEX) poetry run pre-commit install --install-hooks

## test: run the suite
test:
	poetry run pytest

## lint: ruff check + format check
lint:
	poetry run ruff check src tests examples
	poetry run ruff format --check src tests examples

## format: ruff fix + format
format:
	poetry run ruff check --fix src tests examples
	poetry run ruff format src tests examples

## notebook: execute the example notebook in place (keeps the outputs for GitHub)
notebook:
	poetry run jupyter nbconvert --to notebook --execute --inplace examples/transformer_top_oil.ipynb

## docs: serve the documentation site locally (http://127.0.0.1:8000)
docs:
	poetry run mkdocs serve

## clean: remove caches and build output
clean:
	rm -rf dist build site .pytest_cache .ruff_cache .coverage htmlcov src/*.egg-info
