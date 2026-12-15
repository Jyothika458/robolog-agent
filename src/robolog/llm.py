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


# ---------------------------------------------------------------------------- provider errors
class ProviderError(RuntimeError):
    """An infrastructure failure of the LLM provider (not a mistake of the model).

    Evaluation runners record these separately and retry the case later; they are never
    scored as wrong answers. ``kind`` is one of: quota_exhausted, rate_limited, auth,
    unavailable, budget_exhausted, bad_request.
    """
    kind = "provider_error"
    fatal = False          # True: stop the whole run (retrying now cannot succeed)


class QuotaExhaustedError(ProviderError):
    kind, fatal = "quota_exhausted", True


class RateLimitedError(ProviderError):
    kind = "rate_limited"


class AuthError(ProviderError):
    kind, fatal = "auth", True


class ProviderUnavailableError(ProviderError):
    kind = "unavailable"


class BudgetExhaustedError(ProviderError):
    """The local request budget (``LLM.max_requests``) is used up; nothing was sent."""
    kind, fatal = "budget_exhausted", True


class BadRequestError(ProviderError):
    kind, fatal = "bad_request", True


_DAILY = re.compile(r"PerDay|per[ _-]?day|RESOURCE_EXHAUSTED.*daily|check your plan and billing|"
                    r"insufficient_quota|exceeded your current quota", re.I)


def classify_provider_error(exc: Exception) -> type[ProviderError]:
    """Map an SDK/HTTP exception to a ProviderError subclass (string-based, SDK-agnostic)."""
    msg = f"{type(exc).__name__}: {exc}"
    status = getattr(exc, "status_code", None)
    if status in (401, 403) or re.search(r"\b(401|403)\b|API key not valid|PERMISSION_DENIED|"
                                         r"AuthenticationError|PermissionDenied", msg):
        return AuthError
    if status == 429 or re.search(r"\b429\b|RateLimit|RESOURCE_EXHAUSTED|rate limit|quota", msg, re.I):
        # Gemini reports per-minute and per-day limits with the same status; the quota id
        # (e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier) tells them apart.
        if re.search(r"PerMinute|per[ _-]?minute", msg, re.I):
            return RateLimitedError
        return QuotaExhaustedError if _DAILY.search(msg) else RateLimitedError
    if (status and int(status) >= 500) or re.search(
            r"\b50[0234]\b|InternalServerError|ServiceUnavailable|overloaded|UNAVAILABLE|"
            r"timeout|Timeout|APIConnectionError|ConnectionError", msg):
        return ProviderUnavailableError
    if status == 400 or re.search(r"\b400\b|BadRequest|INVALID_ARGUMENT", msg):
        return BadRequestError
    return ProviderUnavailableError


@dataclass
class LLMResponse:
    text: str
    latency: float = 0.0          # wall time of chat(), including throttling and backoff waits
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    total_tokens: int = 0         # as reported by the provider (may include hidden reasoning)
    reasoning_tokens: int = 0     # provider-reported reasoning/"thinking" tokens, if any
    api_time: float = 0.0         # time spent inside HTTP requests / local generation
    wait_time: float = 0.0        # time spent sleeping (min_interval throttle + retry backoff)
    requests: int = 0             # HTTP requests sent for this call (1 + retries), 0 if cached
    retries: int = 0
    finish_reason: str = ""     # e.g. 'stop' or 'length' (truncated by max_tokens)


@dataclass
class LLM:
    name: str = "llm"
    temperature: float = 0.0
    max_tokens: int = 2048
    cache_dir: str | None = ".llm_cache"
    max_requests: int | None = None   # hard cap on requests actually sent (None = unlimited)
    calls: int = field(default=0, init=False)          # non-cached chat() calls
    requests_sent: int = field(default=0, init=False)  # HTTP requests incl. retries
    cache_hits: int = field(default=0, init=False)

    def _check_budget(self):
        if self.max_requests is not None and self.requests_sent >= self.max_requests:
            raise BudgetExhaustedError(f"request budget of {self.max_requests} used up")

    # -- cache helpers -------------------------------------------------------
    def _key(self, messages, temperature, max_tokens):
        blob = json.dumps([self.name, messages, temperature, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = Path(self.cache_dir) / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return LLMResponse(d["text"], 0.0, d.get("pt", 0), d.get("ct", 0), cached=True,
                               total_tokens=d.get("tt", 0), reasoning_tokens=d.get("rt", 0),
                               finish_reason=d.get("fr", ""))
        return None

    def _cache_put(self, key, r: LLMResponse):
        if not self.cache_dir:
            return
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        p = Path(self.cache_dir) / f"{key}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"text": r.text, "pt": r.prompt_tokens, "ct": r.completion_tokens,
                                   "tt": r.total_tokens, "rt": r.reasoning_tokens,
                                   "fr": r.finish_reason}), encoding="utf-8")
        os.replace(tmp, p)   # atomic: an interrupted write never leaves a corrupt cache entry

    # -- public API ----------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None, use_cache: bool = True) -> LLMResponse:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = max_tokens or self.max_tokens
        key = self._key(messages, temperature, max_tokens)
        if use_cache and (hit := self._cache_get(key)):
            self.cache_hits += 1
            return hit
        t0 = time.time()
        r = self._chat(messages, temperature, max_tokens)
        r.latency = time.time() - t0
        if not r.requests:            # backends that do not count their own requests
            r.requests = 1
            r.api_time = r.api_time or r.latency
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
    max_backoff: float = 90.0     # never sleep longer than this for one retry
    request_timeout: float = 600.0
    _last: float = field(default=0.0, init=False)

    def __post_init__(self):
        from openai import OpenAI
        # max_retries=0: the SDK must not retry silently, otherwise requests are not counted
        self.client = OpenAI(api_key=self.api_key or "none", base_url=self.base_url,
                             max_retries=0, timeout=self.request_timeout)
        self.name = f"{self.base_url}|{self.model}"

    def _chat(self, messages, temperature, max_tokens):
        waited, api_time, requests = 0.0, 0.0, 0
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
            waited += wait
        delay = 5.0
        for attempt in range(self.max_retries):
            self._check_budget()
            t_req = time.time()
            try:
                self._last = t_req
                requests += 1
                self.requests_sent += 1
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens)
                api_time += time.time() - t_req
                text = resp.choices[0].message.content or ""
                finish = str(getattr(resp.choices[0], "finish_reason", "") or "")
                u = getattr(resp, "usage", None)
                details = getattr(u, "completion_tokens_details", None)
                return LLMResponse(text, 0.0, getattr(u, "prompt_tokens", 0) or 0,
                                   getattr(u, "completion_tokens", 0) or 0,
                                   total_tokens=getattr(u, "total_tokens", 0) or 0,
                                   reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
                                   api_time=api_time, wait_time=waited, requests=requests,
                                   retries=requests - 1, finish_reason=finish)
            except Exception as e:
                api_time += time.time() - t_req
                cls = classify_provider_error(e)
                # daily quota / auth / malformed request: retrying now only wastes time
                if cls.fatal or attempt == self.max_retries - 1:
                    raise cls(f"{type(e).__name__}: {str(e)[:600]}") from e
                m = re.search(r"(?:retry|try again) in (?:(\d+)m)?([\d.]+)\s*s", str(e), flags=re.I)
                sleep = (60 * float(m.group(1) or 0) + float(m.group(2)) + 1) if m else delay
                sleep = min(sleep, self.max_backoff)
                print(f"[llm] {cls.kind} ({type(e).__name__}): retrying in {sleep:.0f}s")
                time.sleep(sleep)
                waited += sleep
                delay = min(delay * 2, self.max_backoff)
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
        self._check_budget()
        self.requests_sent += 1
        t0 = time.time()
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.lm.device)
        with torch.no_grad():
            out = self.lm.generate(**inputs, max_new_tokens=max_tokens,
                                   do_sample=temperature > 0, temperature=temperature or None,
                                   pad_token_id=self.tok.eos_token_id)
        n_in = inputs["input_ids"].shape[1]
        n_out = int(out.shape[1] - n_in)
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        return LLMResponse(text, 0.0, n_in, n_out, total_tokens=n_in + n_out,
                           api_time=time.time() - t0, requests=1)


@dataclass
class CallableLLM(LLM):
    """Wrap ``fn(messages) -> str``; handy for tests and oracle baselines."""
    fn: Callable | None = None

    def _chat(self, messages, temperature, max_tokens):
        return LLMResponse(self.fn(messages))


def _load_dotenv(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from a local, git-ignored ``.env`` into os.environ (never printed).

    Looks in the current directory and the repository root. Existing variables win.
    """
    candidates = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for p in candidates:
        if p.is_file():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return


def make_llm(provider: str = "gemini", model: str | None = None, api_key: str | None = None,
             **kwargs) -> LLM:
    """Factory. ``provider`` in PRESETS or 'hf'. API keys fall back to environment variables."""
    provider = provider.lower()
    if provider == "hf":
        return HFLocalLLM(model=model or HFLocalLLM.model, **kwargs)
    if provider not in PRESETS:
        raise ValueError(f"unknown provider {provider}; choose from {list(PRESETS) + ['hf']}")
    base_url, default_model, env = PRESETS[provider]
    if env and not api_key and not os.environ.get(env):
        _load_dotenv()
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
