SHELL := /bin/sh
.SHELLFLAGS := -ec
.DEFAULT_GOAL := help
.NOTPARALLEL:
PYTHON ?= python
CONFIG ?= configs/netflix.env
NPROC ?= 1
MASTER_PORT ?= 29500
RUN = $(PYTHON) scripts/run.py --config $(CONFIG) --

.PHONY: help install setup check-data augment train train-ddp retrieve test adaptive-labels adaptive-controller adaptive-retrieved graphs graphs-adaptive gnn gnn-adaptive gnn-ddp gnn-adaptive-ddp eval retrieved-k retrieved-mean full-adaptive smoke smoke-ddp check
help:
	@echo 'ADEPT: make <target> CONFIG=configs/{netflix,steam,amazon}.env'
	@echo '  install | setup | help'
	@echo '  check-data | augment | train | retrieve | adaptive-labels | adaptive-controller'
	@echo '  adaptive-retrieved | graphs-adaptive | gnn-adaptive | eval | full-adaptive'
	@echo '  retrieved-k (K=100) | retrieved-mean'
	@echo '  train-ddp | gnn-adaptive-ddp (NPROC=2) | smoke | smoke-ddp | check'

install:
	$(PYTHON) -m pip install -r requirements-min.txt
setup:
	@if [ -e .env ] || [ -L .env ]; then \
		echo 'Using existing .env'; \
	else \
		cp .env.example .env; \
		echo 'Created .env from .env.example'; \
	fi

check-data:
	$(RUN) $(PYTHON) scripts/check_data.py $(ARGS)
augment:
	$(RUN) $(PYTHON) chat_api_query.py $(ARGS)
train:
	$(RUN) $(PYTHON) main.py --stage train
train-ddp:
	$(RUN) $(PYTHON) -m torch.distributed.run --nproc_per_node=$(NPROC) --master_port=$(MASTER_PORT) main.py --stage train
retrieve:
	$(RUN) $(PYTHON) main.py --stage retrieve
test:
	$(RUN) $(PYTHON) main.py --stage test
adaptive-labels:
	$(RUN) $(PYTHON) gen_adaptive_pseudo_labels.py $(ARGS)
adaptive-controller:
	$(RUN) $(PYTHON) train_granularity_controller.py $(ARGS)
adaptive-retrieved:
	$(RUN) $(PYTHON) build_retrieved_adaptive.py --source controller
graphs graphs-adaptive:
	$(RUN) $(PYTHON) construct_graph.py
gnn gnn-adaptive:
	$(RUN) $(PYTHON) gnn.py
gnn-ddp gnn-adaptive-ddp:
	$(RUN) $(PYTHON) -m torch.distributed.run --nproc_per_node=$(NPROC) --master_port=$(MASTER_PORT) gnn.py
eval:
	$(RUN) $(PYTHON) eval_compare.py $(ARGS)
retrieved-k:
	$(RUN) $(PYTHON) build_retrieved_for_k.py $(K)
retrieved-mean:
	$(RUN) $(PYTHON) build_retrieved_for_k.py --mean
# Explicit sequential recursion also keeps make -j from racing dependent stages.
# Feature generation is available separately through make augment.
full-adaptive:
	$(MAKE) check-data
	$(MAKE) train
	$(MAKE) adaptive-labels
	$(MAKE) adaptive-controller
	$(MAKE) adaptive-retrieved
	$(MAKE) graphs-adaptive
	$(MAKE) gnn-adaptive
smoke:
	$(PYTHON) scripts/smoke_test.py
smoke-ddp:
	$(PYTHON) scripts/smoke_test.py --distributed
check:
	$(PYTHON) -m unittest discover -s tests -v
