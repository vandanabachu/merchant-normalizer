"""Predictors share one interface: predict(list[str]) -> list[dict].

Heavy dependencies are imported lazily so the core package (data, baseline,
eval) runs with the standard library only.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .prompt import SYSTEM_PROMPT, build_messages, parse_output

# USD per million tokens (input, output). Snapshot taken 2026-12; check
# https://www.anthropic.com/pricing before quoting numbers in a write-up.
CLAUDE_PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class MLXPredictor:
    """Local inference on Apple Silicon with mlx-lm (base model + LoRA adapter, or a fused model)."""

    def __init__(self, model: str, adapter_path: str | None = None, max_tokens: int = 64):
        from mlx_lm import generate, load

        self._generate = generate
        self.model, self.tokenizer = load(model, adapter_path=adapter_path)
        self.max_tokens = max_tokens
        self.name = f"mlx:{model.split('/')[-1]}" + ("+lora" if adapter_path else "")

    def predict(self, descriptors: list[str]) -> list[dict]:
        out = []
        for d in descriptors:
            prompt = self.tokenizer.apply_chat_template(build_messages(d), add_generation_prompt=True, tokenize=False)
            t0 = time.perf_counter()
            text = self._generate(self.model, self.tokenizer, prompt=prompt, max_tokens=self.max_tokens)
            pred = parse_output(text)
            pred["latency_ms"] = (time.perf_counter() - t0) * 1000
            out.append(pred)
        return out


class HFPredictor:
    """transformers inference: how other people will run the published model."""

    def __init__(self, model: str, max_new_tokens: int = 64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto").to(device).eval()
        self.device, self.max_new_tokens = device, max_new_tokens
        self.name = f"hf:{model.split('/')[-1]}"

    def predict(self, descriptors: list[str]) -> list[dict]:
        out = []
        for d in descriptors:
            ids = self.tokenizer.apply_chat_template(build_messages(d), add_generation_prompt=True,
                                                     return_tensors="pt").to(self.device)
            t0 = time.perf_counter()
            with self.torch.no_grad():
                gen = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            text = self.tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            pred = parse_output(text)
            pred["latency_ms"] = (time.perf_counter() - t0) * 1000
            out.append(pred)
        return out


class ClaudePredictor:
    """Frontier-model reference point. Same prompt and parser as the small model.

    Credentials: `ant auth login` or ANTHROPIC_API_KEY. Every run costs money:
    start with --limit to size it.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", workers: int = 8):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.workers = model, effort, workers
        self.price = CLAUDE_PRICES.get(model)
        self.name = f"{model} ({effort})"

    def _one(self, descriptor: str) -> dict:
        t0 = time.perf_counter()
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=1024,  # room for adaptive thinking before the short JSON answer
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": descriptor}],
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except self.anthropic.RateLimitError:
            raise  # SDK already retried; surface it rather than score a fake failure
        except self.anthropic.APIStatusError as e:
            return {"merchant": "", "category": "other", "valid_json": False, "error": f"{e.status_code}: {e.message}"}
        except self.anthropic.APIConnectionError as e:
            return {"merchant": "", "category": "other", "valid_json": False, "error": f"connection: {e}"}
        latency = (time.perf_counter() - t0) * 1000
        if resp.stop_reason == "refusal":
            pred = {"merchant": "", "category": "other", "valid_json": False, "error": "refusal"}
        else:
            text = "".join(b.text for b in resp.content if b.type == "text")
            pred = parse_output(text)
        pred["latency_ms"] = latency
        if self.price:
            pin, pout = self.price
            pred["cost_usd"] = (resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6
        return pred

    def predict(self, descriptors: list[str]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, descriptors))
