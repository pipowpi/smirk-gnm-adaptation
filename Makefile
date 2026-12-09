.PHONY: install test prep-celeba prep-celeba-ffhq stage1 stage1-v2 stage1-20k stage2 eval demo

PYTHON ?= python
GPU ?= 0

# Load .env and export a deterministic PYTHONPATH (with local /tmp for DataLoader sockets).
define RUN_ENV
set -a && [ -f .env ] && . ./.env && set +a && \
export TMPDIR=/tmp && \
export PYTHONPATH="$$PWD/src:$$SMIRK_REPO:$$GNM_REPO:$${PYTHONPATH:-}"
endef

install:
	$(PYTHON) -m pip install --no-deps -e .

test:
	@$(RUN_ENV) && $(PYTHON) -m unittest discover -s tests -v

prep-celeba:
	@set -a && [ -f .env ] && . ./.env && set +a && export TMPDIR=/tmp && \
	PYTHONPATH="$$PWD/src" $(PYTHON) scripts/download_celeba.py --output-dir "$$DATA_ROOT/raw/celeba_5k" --max-images 5000 && \
	$(RUN_ENV) && $(PYTHON) scripts/prepare_dataset.py --input-dir "$$DATA_ROOT/raw/celeba_5k" --output-dir "$$DATA_ROOT/processed/celeba_5k_v1" --max-images 5000 --val-ratio 0.1 --seed 42

prep-celeba-ffhq:
	@set -a && [ -f .env ] && . ./.env && set +a && export TMPDIR=/tmp && \
	PYTHONPATH="$$PWD/src" $(PYTHON) scripts/download_celeba.py --dataset-id flwrlabs/celeba --output-dir "$$DATA_ROOT/raw/celeba_ffhq_20k/celeba" --max-images 10000 && \
	PYTHONPATH="$$PWD/src" $(PYTHON) scripts/download_celeba.py --dataset-id merkol/ffhq-256 --output-dir "$$DATA_ROOT/raw/celeba_ffhq_20k/ffhq" --max-images 10000 && \
	$(RUN_ENV) && $(PYTHON) scripts/prepare_dataset.py --input-dir "$$DATA_ROOT/raw/celeba_ffhq_20k" --output-dir "$$DATA_ROOT/processed/celeba_ffhq_20k_v1" --max-images 20000 --val-ratio 0.1 --seed 42

stage1:
	@$(RUN_ENV) && \
	mkdir -p "$$OUTPUT_ROOT/stage1_teacher_celeba_5k" && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) -u scripts/train_encoder.py \
		--config configs/experiments/stage1_teacher_celeba_5k.json \
		2>&1 | tee "$$OUTPUT_ROOT/stage1_teacher_celeba_5k/train.log"

stage1-v2:
	@$(RUN_ENV) && \
	mkdir -p "$$OUTPUT_ROOT/stage1_teacher_celeba_5k_v2" && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) -u scripts/train_encoder.py \
		--config configs/experiments/stage1_teacher_celeba_5k_v2.json \
		2>&1 | tee "$$OUTPUT_ROOT/stage1_teacher_celeba_5k_v2/train.log"

stage1-20k:
	@$(RUN_ENV) && \
	mkdir -p "$$OUTPUT_ROOT/stage1_teacher_celeba_ffhq_20k" && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) -u scripts/train_encoder.py \
		--config configs/experiments/stage1_teacher_celeba_ffhq_20k.json \
		2>&1 | tee "$$OUTPUT_ROOT/stage1_teacher_celeba_ffhq_20k/train.log"

stage2:
	@$(RUN_ENV) && \
	mkdir -p "$$OUTPUT_ROOT/stage2_selfsup_feed" && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) -u scripts/train_encoder.py \
		--config configs/experiments/stage2_selfsup_feed.json \
		2>&1 | tee "$$OUTPUT_ROOT/stage2_selfsup_feed/train.log"

eval:
	@$(RUN_ENV) && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) -u scripts/eval_encoder.py \
		--data-dir "$$DATA_ROOT/processed/celeba_ffhq_20k_v1" \
		--split val --max-samples 300 \
		--checkpoints \
			"$$OUTPUT_ROOT/stage1_teacher_celeba_5k_v2/best.pt" \
			"$$OUTPUT_ROOT/stage1_teacher_celeba_ffhq_20k/best.pt" \
		--out-json "$$OUTPUT_ROOT/eval_stage1_ablation.json"

demo:
	@$(RUN_ENV) && \
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) scripts/demo_gnm.py \
		--input_path "$$SMIRK_REPO/samples/test_image1.png" \
		--encoder_checkpoint "$$OUTPUT_ROOT/stage2_selfsup_feed/best.pt" \
		--crop --use_smirk_generator --render_orig \
		--out_path "$$OUTPUT_ROOT/demo_gnm"
