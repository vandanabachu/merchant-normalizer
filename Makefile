.PHONY: setup data baseline test lint finetune sweep bench-lora bench-claude table

BASE ?= Qwen/Qwen2.5-1.5B-Instruct
NAME ?= $(shell basename $(BASE) | tr '[:upper:]' '[:lower:]')

setup:        ## core + dev tools
	uv venv && uv pip install -e ".[dev]"

data:         ## deterministic synthetic splits + SFT files
	mnorm data

baseline: data
	mnorm bench baseline

test:
	pytest -q

lint:
	ruff check src tests

finetune: data   ## Apple Silicon LoRA (needs: uv pip install -e ".[mlx]")
	BASE=$(BASE) scripts/finetune_mlx.sh

sweep:        ## pick the checkpoint on valid_unseen -> adapters/$(NAME)-best
	mnorm sweep --model $(BASE) --adapter adapters/$(NAME)

bench-lora:
	mnorm bench mlx --model $(BASE) --adapter adapters/$(NAME)-best --tag $(NAME)-lora-best

bench-claude: ## costs money; sized by --limit
	mnorm bench claude --model claude-opus-5-5 --limit 200

table:
	mnorm table
