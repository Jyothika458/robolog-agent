"""LLM backends behind one tiny interface: ``llm.chat(messages) -> LLMResponse``.

* ``OpenAICompatLLM`` covers Gemini (OpenAI-compatible endpoint), Groq, OpenRouter,
  Ollama, vLLM and OpenAI itself.
* ``HFLocalLLM`` runs an open model (e.g. Qwen2.5-Coder) on the Colab GPU.
* ``CallableLLM`` wraps a Python function (used for offline tests).

All backends share an on-disk response cache so that re-running an evaluation does not
spend API quota twice.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

PRESETS = {
    # provider: (base_url, default_model, env var holding the key)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-flash-latest", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "qwen/qwen-2.5-coder-32b-instruct", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "qwen2.5-coder:7b", None),
}


@dataclass
class LLMResponse:
    text: str
    latency: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False


@dataclass
class LLM:
    name: str = "llm"
    temperature: float = 0.0
    max_tokens: int = 2048
    cache_dir: str | None = ".llm_cache"
    calls: int = field(default=0, init=False)

    # -- cache helpers -------------------------------------------------------
    def _key(self, messages, temperature, max_tokens):
        blob = json.dumps([self.name, messages, temperature, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = Path(self.cache_dir) / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text())
            return LLMResponse(d["text"], 0.0, d.get("pt", 0), d.get("ct", 0), cached=True)
        return None

    def _cache_put(self, key, r: LLMResponse):
        if not self.cache_dir:
            return
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.cache_dir) / f"{key}.json").write_text(
            json.dumps({"text": r.text, "pt": r.prompt_tokens, "ct": r.completion_tokens}))

    # -- public API ----------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None, use_cache: bool = True) -> LLMResponse:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = max_tokens or self.max_tokens
        key = self._key(messages, temperature, max_tokens)
        if use_cache and (hit := self._cache_get(key)):
            return hit
        t0 = time.time()
        r = self._chat(messages, temperature, max_tokens)
        r.latency = time.time() - t0
        self.calls += 1
        if use_cache and r.text:
            self._cache_put(key, r)
        return r

    def _chat(self, messages, temperature, max_tokens) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


@dataclass
class OpenAICompatLLM(LLM):
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    min_interval: float = 0.0     # seconds between calls (free-tier rate limits)
    max_retries: int = 6
    _last: float = field(default=0.0, init=False)

    def __post_init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key or "none", base_url=self.base_url)
        self.name = f"{self.base_url}|{self.model}"

    def _chat(self, messages, temperature, max_tokens):
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                self._last = time.time()
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens)
                text = resp.choices[0].message.content or ""
                u = getattr(resp, "usage", None)
                return LLMResponse(text, 0.0, getattr(u, "prompt_tokens", 0) or 0,
                                   getattr(u, "completion_tokens", 0) or 0)
            except Exception as e:  # rate limits / transient errors -> exponential backoff
                msg = str(e)
                retryable = any(s in msg for s in ["429", "rate", "Rate", "500", "502", "503",
                                                    "overloaded", "timeout", "Timeout", "UNAVAILABLE"])
                if not retryable or attempt == self.max_retries - 1:
                    raise
                m = re.search(r"(?:retry|try again) in (?:(\d+)m)?([\d.]+)\s*s", msg, flags=re.I)
                sleep = (60 * float(m.group(1) or 0) + float(m.group(2)) + 1) if m else delay
                print(f"[llm] {type(e).__name__}: retrying in {sleep:.0f}s")
                time.sleep(sleep)
                delay = min(delay * 2, 90)
        raise RuntimeError("unreachable")


@dataclass
class HFLocalLLM(LLM):
    """Local open-weights chat model via transformers (Colab T4: use a 3B-7B coder model)."""
    model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    load_in_4bit: bool = True

    def __post_init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = f"hf|{self.model}"
        kw = {"device_map": "auto"}
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            except Exception:
                kw["dtype"] = torch.float16
        else:
            kw["dtype"] = torch.float16
        self.tok = AutoTokenizer.from_pretrained(self.model)
        self.lm = AutoModelForCausalLM.from_pretrained(self.model, **kw)

    def _chat(self, messages, temperature, max_tokens):
        import torch
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.lm.device)
        with torch.no_grad():
            out = self.lm.generate(**inputs, max_new_tokens=max_tokens,
                                   do_sample=temperature > 0, temperature=temperature or None,
                                   pad_token_id=self.tok.eos_token_id)
        n_in = inputs["input_ids"].shape[1]
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        return LLMResponse(text, 0.0, n_in, int(out.shape[1] - n_in))


@dataclass
class CallableLLM(LLM):
    """Wrap ``fn(messages) -> str``; handy for tests and oracle baselines."""
    fn: Callable | None = None

    def _chat(self, messages, temperature, max_tokens):
        return LLMResponse(self.fn(messages))


def make_llm(provider: str = "gemini", model: str | None = None, api_key: str | None = None,
             **kwargs) -> LLM:
    """Factory. ``provider`` in PRESETS or 'hf'. API keys fall back to environment variables."""
    provider = provider.lower()
    if provider == "hf":
        return HFLocalLLM(model=model or HFLocalLLM.model, **kwargs)
    if provider not in PRESETS:
        raise ValueError(f"unknown provider {provider}; choose from {list(PRESETS) + ['hf']}")
    base_url, default_model, env = PRESETS[provider]
    key = api_key or (os.environ.get(env, "") if env else "none")
    if env and not key:
        raise ValueError(f"Set {env} (Colab: Secrets panel) or pass api_key=...")
    defaults = {"gemini": 6.5, "groq": 2.2}  # ~10 RPM / ~30 RPM free tiers
    kwargs.setdefault("min_interval", defaults.get(provider, 0.0))
    kwargs.pop("load_in_4bit", None)
    return OpenAICompatLLM(model=model or default_model, base_url=base_url, api_key=key, **kwargs)


def extract_code(text: str, lang: str = "python") -> str:
    """Pull the code out of a markdown reply (last fenced block of the language wins)."""
    blocks = re.findall(r"```(\w+)?\s*\n(.*?)```", text, flags=re.S)
    preferred = [b for l, b in blocks if (l or "").lower() in {lang, "py" if lang == "python" else lang}]
    if preferred:
        return preferred[-1].strip()
    if blocks:
        return blocks[-1][1].strip()
    # unterminated fence
    m = re.search(r"```(?:\w+)?\s*\n(.*)", text, flags=re.S)
    return (m.group(1) if m else text).strip()
