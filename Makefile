.PHONY: install test

install:
	python -m pip install -e '.[dev,report]'

test:
	python -m pytest
