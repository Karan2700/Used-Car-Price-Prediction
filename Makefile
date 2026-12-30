PYTHON ?= python3
.PHONY: data notebook train demo test verify release
data:
	$(PYTHON) scripts/download_data.py
notebook:
	$(PYTHON) scripts/build_notebook.py --execute
train:
	$(PYTHON) scripts/train.py
demo:
	$(PYTHON) scripts/build_demo.py
test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -v
verify:
	$(PYTHON) scripts/verify_release.py
release: notebook demo test verify
	$(PYTHON) scripts/write_summary.py
