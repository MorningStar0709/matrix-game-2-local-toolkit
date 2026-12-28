PYTHON ?= python3

.PHONY: help setup models test train eval clean

help:
	@printf '%s\n' \
	  'setup              Clone pinned upstream and apply patches/0001-worldlab-deviations.patch' \
	  'models             Download public Matrix-Game 2.0 weights' \
	  'test               Run CPU unit tests (requires upstream/ for model tests)' \
	  'train IMAGES=...   Run the LoRA smoke training with explicit images' \
	  'eval               Run evaluation comparison (EVAL_OUT and WORK_DIR configurable)' \
	  'clean              Remove generated outputs (not weights or upstream)'

setup:
	bash scripts/setup_upstream.sh

models:
	bash scripts/download_models.sh

test:
	$(PYTHON) -m unittest discover -s tools -p 'test_*.py'

train:
	bash tools/run-lora-smoke.sh --images $(IMAGES)

eval:
	bash tools/run-eval-compare.sh

clean:
	find outputs -type f -delete 2>/dev/null || true
