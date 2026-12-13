.PHONY: all train test app

PYTHON ?= python3

all: test train

train:
	$(PYTHON) -m src.train

test:
	$(PYTHON) -m pytest

app:
	$(PYTHON) -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
