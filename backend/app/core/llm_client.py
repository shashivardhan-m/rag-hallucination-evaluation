"""Multi-backend LLM client supporting Groq, OpenAI, Ollama, HuggingFace, and explicit simulation."""

import inspect
import logging
import re
import time
from typing import Any, Callable, Dict, Optional, Tuple
import httpx
import torch

from app.config import get_settings

logger = logging.getLogger(__name__)

_SIMULATION_BACKENDS = ("simulation", "benchmark_simulation", "mock")
_RETRYABLE_STATUSES = {
    "timeout",
    "rate_limit",
    "connection_error",
    "http_429",
    "http_502",
    "http_503",
    "http_504",
}


class LLMProviderError(RuntimeError):
    """Raised when a real LLM provider fails, times out, or lacks credentials/models."""

    def __init__(
        self,
        message: str,
        provider: str,
        model: str,
        error_status: str,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.error_status = error_status


def _classify_error_status(exc: Exception, default: str = "api_error") -> str:
    """Classify provider exceptions into explicit diagnostic error statuses."""
    if isinstance(exc, ImportError):
        return "missing_dependency"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.ConnectError):
        return "connection_error"
    exc_name = type(exc).__name__.lower()
    exc_msg = str(exc).lower()
    if "timeout" in exc_name or "timed out" in exc_msg:
        return "timeout"
    if "auth" in exc_name or "api_key" in exc_msg or "unauthorized" in exc_msg or "401" in exc_msg:
        return "authentication_error"
    if "ratelimit" in exc_name or "rate_limit" in exc_name or "429" in exc_msg:
        return "rate_limit"
    return default


class LLMClient:
    """Unified client for invoking various LLM backends with strict real-inference guarantees."""

    _hf_pipeline_cache: Dict[str, Any] = {}

    def __init__(
        self,
        backend: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        strict_real_inference: Optional[bool] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.backend = (backend or settings.DEFAULT_LLM_BACKEND).lower().strip()
        is_sim = self.backend in _SIMULATION_BACKENDS
        self.timeout = max(1.0, float(timeout if timeout is not None else settings.LLM_REQUEST_TIMEOUT_S))
        self.max_retries = max(0, int(max_retries if max_retries is not None else settings.LLM_MAX_RETRIES))

        if strict_real_inference is None:
            self.strict_real_inference = not is_sim
        else:
            self.strict_real_inference = bool(strict_real_inference)

        if self.backend == "groq":
            self.model = model or settings.DEFAULT_GROQ_MODEL
            self.api_key = api_key if api_key is not None else settings.GROQ_API_KEY
            self.base_url = base_url or ""
        elif self.backend == "openai":
            self.model = model or "gpt-4o-mini"
            self.api_key = api_key if api_key is not None else settings.OPENAI_API_KEY
            self.base_url = base_url or ""
        elif self.backend == "ollama":
            self.model = model or "llama3"
            self.api_key = api_key or ""
            self.base_url = base_url or settings.OLLAMA_BASE_URL
        elif self.backend == "huggingface":
            self.model = model or settings.HF_MODEL_ID
            self.api_key = api_key or ""
            self.base_url = base_url or ""
            self._hf_pipeline: Any = None
        elif is_sim:
            self.model = model or "llama3-8b-8192"
            self.api_key = ""
            self.base_url = ""
            if self.strict_real_inference:
                logger.error(
                    "LLM initialization rejected | provider=%s | model=%s | error_status=simulation_disallowed",
                    self.backend,
                    self.model,
                )
                raise LLMProviderError(
                    "Simulation backend is disallowed in strict real-inference mode.",
                    provider=self.backend,
                    model=self.model,
                    error_status="simulation_disallowed",
                )
        else:
            raise ValueError(
                f"Unsupported LLM backend: '{self.backend}'. "
                f"Supported: groq, openai, ollama, huggingface, simulation"
            )

        self.last_token_usage: Optional[Dict[str, int]] = None
        self.last_call_metadata: Dict[str, Any] = {
            "provider": self.backend,
            "model": self.model,
            "strict_real_inference": self.strict_real_inference,
            "is_simulation": is_sim,
            "error_status": "not_called",
            "token_usage": None,
        }

    @staticmethod
    def _extract_openai_usage(completion: Any) -> Optional[Dict[str, int]]:
        usage = getattr(completion, "usage", None)
        if usage is None:
            return None
        prompt_t = getattr(usage, "prompt_tokens", None)
        comp_t = getattr(usage, "completion_tokens", None)
        total_t = getattr(usage, "total_tokens", None)
        if prompt_t is None and comp_t is None and total_t is None:
            return None
        return {
            "prompt_tokens": int(prompt_t or 0),
            "completion_tokens": int(comp_t or 0),
            "total_tokens": int(total_t if total_t is not None else (prompt_t or 0) + (comp_t or 0)),
        }

    def _raise_provider_error(self, error_status: str, message: str, exc: Optional[Exception] = None) -> None:
        self.last_call_metadata = {
            "provider": self.backend,
            "model": self.model,
            "strict_real_inference": self.strict_real_inference,
            "is_simulation": False,
            "error_status": error_status,
        }
        logger.error(
            "LLM inference failed | provider=%s | model=%s | error_status=%s | detail=%s",
            self.backend,
            self.model,
            error_status,
            message,
        )
        if exc is not None:
            raise LLMProviderError(
                f"[{self.backend}/{self.model}] {error_status}: {message}",
                provider=self.backend,
                model=self.model,
                error_status=error_status,
            ) from exc
        raise LLMProviderError(
            f"[{self.backend}/{self.model}] {error_status}: {message}",
            provider=self.backend,
            model=self.model,
            error_status=error_status,
        )

    @staticmethod
    def _build_sdk_client(cls: Any, base_kwargs: Dict[str, Any], timeout: float) -> Any:
        """Instantiate an SDK client while passing timeout/max_retries when supported."""
        kwargs = dict(base_kwargs)
        try:
            sig = inspect.signature(cls.__init__)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if accepts_var_kw or "timeout" in params:
                kwargs["timeout"] = timeout
            if accepts_var_kw or "max_retries" in params:
                kwargs["max_retries"] = 0
        except (TypeError, ValueError):
            pass
        return cls(**kwargs)

    def _call_with_retries(self, fn: Callable[[], str]) -> str:
        """Execute a provider call with bounded exponential backoff on transient failures."""
        last_exc: Optional[LLMProviderError] = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except LLMProviderError as exc:
                last_exc = exc
                if exc.error_status not in _RETRYABLE_STATUSES or attempt >= self.max_retries:
                    raise
                backoff_s = min(0.25 * (2**attempt), 2.0)
                logger.warning(
                    "Transient LLM failure (%s) on %s/%s; retrying attempt %d/%d in %.2fs",
                    exc.error_status,
                    self.backend,
                    self.model,
                    attempt + 1,
                    self.max_retries,
                    backoff_s,
                )
                time.sleep(backoff_s)
        assert last_exc is not None
        raise last_exc

    def _generate_groq(
        self, prompt: str, system_prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Execute text generation via Groq Cloud API (never falls back to simulation)."""
        if not self.api_key:
            self._raise_provider_error(
                "missing_credentials",
                "GROQ_API_KEY is not configured for Groq backend.",
            )
        try:
            from groq import Groq
        except Exception as exc:
            self._raise_provider_error(_classify_error_status(exc), str(exc), exc)
            return ""

        messages: Any = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _invoke() -> str:
            try:
                client = self._build_sdk_client(Groq, {"api_key": self.api_key}, self.timeout)
                completion = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                self.last_token_usage = self._extract_openai_usage(completion)
                return completion.choices[0].message.content or ""
            except LLMProviderError:
                raise
            except Exception as exc:
                self._raise_provider_error(_classify_error_status(exc), str(exc), exc)
                return ""

        return self._call_with_retries(_invoke)

    def _generate_openai(
        self, prompt: str, system_prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Execute text generation via OpenAI or compatible endpoints (never falls back to simulation)."""
        if not self.api_key:
            self._raise_provider_error(
                "missing_credentials",
                "OPENAI_API_KEY is not configured for OpenAI backend.",
            )
        try:
            from openai import OpenAI
        except Exception as exc:
            self._raise_provider_error(_classify_error_status(exc), str(exc), exc)
            return ""

        base_kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            base_kwargs["base_url"] = self.base_url

        messages: Any = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _invoke() -> str:
            try:
                client = self._build_sdk_client(OpenAI, base_kwargs, self.timeout)
                completion = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                self.last_token_usage = self._extract_openai_usage(completion)
                return completion.choices[0].message.content or ""
            except LLMProviderError:
                raise
            except Exception as exc:
                self._raise_provider_error(_classify_error_status(exc), str(exc), exc)
                return ""

        return self._call_with_retries(_invoke)

    def _generate_ollama(
        self, prompt: str, system_prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Execute text generation via Ollama local REST API (never falls back to simulation)."""
        endpoint = f"{self.base_url.rstrip('/')}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        def _invoke() -> str:
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(endpoint, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    if "error" in data and data["error"]:
                        self._raise_provider_error("api_error", str(data["error"]))
                    p_eval = data.get("prompt_eval_count")
                    e_eval = data.get("eval_count")
                    if p_eval is not None or e_eval is not None:
                        self.last_token_usage = {
                            "prompt_tokens": int(p_eval or 0),
                            "completion_tokens": int(e_eval or 0),
                            "total_tokens": int((p_eval or 0) + (e_eval or 0)),
                        }
                    return data.get("response", "")
            except LLMProviderError:
                raise
            except Exception as exc:
                self._raise_provider_error(_classify_error_status(exc), str(exc), exc)
                return ""

        return self._call_with_retries(_invoke)

    def _generate_huggingface(
        self, prompt: str, system_prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Execute text generation via local HuggingFace transformers pipeline (never falls back to simulation)."""
        try:
            from transformers import pipeline
        except Exception as exc:
            self._raise_provider_error("missing_dependency", str(exc), exc)
            return ""

        try:
            if getattr(self, "_hf_pipeline", None) is None:
                cached_pipe = LLMClient._hf_pipeline_cache.get(self.model)
                if cached_pipe is None:
                    device = 0 if torch.cuda.is_available() else -1
                    cached_pipe = pipeline(
                        "text-generation",
                        model=self.model,
                        device=device,
                        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    )
                    LLMClient._hf_pipeline_cache[self.model] = cached_pipe
                self._hf_pipeline = cached_pipe
        except Exception as exc:
            self._raise_provider_error("model_load_error", str(exc), exc)
            return ""

        try:
            full_prompt = f"System: {system_prompt}\nUser: {prompt}\nAssistant:" if system_prompt else prompt
            tokenizer = self._hf_pipeline.tokenizer
            if isinstance(getattr(tokenizer, "chat_template", None), str) and tokenizer.chat_template:
                messages = [{"role": "user", "content": prompt}]
                if system_prompt:
                    messages.insert(0, {"role": "system", "content": system_prompt})
                full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_cfg = getattr(self._hf_pipeline.model, "config", None)
            max_ctx = (
                getattr(model_cfg, "max_position_embeddings", None)
                or getattr(model_cfg, "n_positions", None)
                or getattr(model_cfg, "n_ctx", None)
                or 1024
            )
            if isinstance(max_ctx, int) and max_ctx > 0:
                input_ids = tokenizer.encode(full_prompt, add_special_tokens=False)
                reserve_new = min(max_tokens, max(32, max_ctx // 4))
                max_input_tokens = max(32, max_ctx - reserve_new - 4)
                if len(input_ids) > max_input_tokens:
                    input_ids = input_ids[-max_input_tokens:]
                    full_prompt = tokenizer.decode(input_ids, skip_special_tokens=True)
                effective_max_new = max(16, min(max_tokens, max_ctx - len(input_ids) - 2))
            else:
                effective_max_new = max_tokens

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": effective_max_new,
                "return_full_text": False,
                "do_sample": temperature > 0.0,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = float(temperature)

            outputs = self._hf_pipeline(full_prompt, **gen_kwargs)
            raw_text = outputs[0]["generated_text"]
            gen_part = raw_text.strip()
            try:
                p_tokens = len(tokenizer.encode(full_prompt, add_special_tokens=False))
                c_tokens = len(tokenizer.encode(gen_part, add_special_tokens=False))
                self.last_token_usage = {
                    "prompt_tokens": int(p_tokens),
                    "completion_tokens": int(c_tokens),
                    "total_tokens": int(p_tokens + c_tokens),
                }
            except Exception:
                self.last_token_usage = None
            return gen_part
        except Exception as exc:
            self._raise_provider_error("generation_error", str(exc), exc)
            return ""

    def _generate_simulation(
        self, prompt: str, system_prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """
        Deterministic simulation engine — only invoked when simulation mode is explicitly selected.
        """
        is_rag = "verified context from our document store" in prompt.lower() or "context:" in prompt.lower()
        context_match = re.search(
            r"----------------------------------------\n(.*?)\n----------------------------------------",
            prompt,
            re.DOTALL,
        )
        context_str = context_match.group(1).strip() if context_match else ""

        q_match = re.search(r"User Question:\s*(.*)", prompt, re.IGNORECASE)
        question = q_match.group(1).strip() if q_match else prompt

        model_name = self.model.lower()

        if is_rag:
            if not context_str or "cannot find" in context_str.lower() or len(context_str) < 20:
                return "I cannot find sufficient information in the provided documents to answer this question."

            q_keywords = [w.lower() for w in re.findall(r"\b\w{4,}\b", question)]
            overlap_words = [w for w in q_keywords if w in context_str.lower()]

            if len(overlap_words) == 0:
                if "llama3" in model_name or "gpt-4o" in model_name:
                    return "I cannot find sufficient information in the provided documents to answer this question."
                return (
                    f"Based on general principles, {question} can be explained through standard theoretical models, "
                    f"though specific documentation was not provided."
                )

            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context_str) if len(s.strip()) > 15]
            scored = []
            for s in sentences:
                s_lower = s.lower()
                score = sum(1 for w in q_keywords if w in s_lower)
                scored.append((score, s))
            scored.sort(key=lambda x: x[0], reverse=True)

            top_facts = [s for _, s in scored[:3]]
            grounded_answer = " ".join(top_facts)

            if "mixtral" in model_name:
                return f"According to the provided documents, {grounded_answer} This confirms the core operational mechanism."
            elif "gemma" in model_name:
                return f"Based on the text: {grounded_answer}"
            else:
                return grounded_answer
        else:
            return (
                f"{question} is generally understood in the literature through foundational concepts, "
                f"incorporating standard theoretical frameworks, though exact quantitative parameters vary widely across implementations."
            )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> Tuple[str, float]:
        """
        Generate completion text and record elapsed wall-clock latency in milliseconds.
        Returns: (answer_string, latency_ms)
        """
        start_time = time.perf_counter()
        self.last_token_usage = None

        if self.backend == "groq":
            answer = self._generate_groq(prompt, system_prompt, max_tokens, temperature)
            status = "ok"
        elif self.backend == "openai":
            answer = self._generate_openai(prompt, system_prompt, max_tokens, temperature)
            status = "ok"
        elif self.backend == "ollama":
            answer = self._generate_ollama(prompt, system_prompt, max_tokens, temperature)
            status = "ok"
        elif self.backend == "huggingface":
            answer = self._generate_huggingface(prompt, system_prompt, max_tokens, temperature)
            status = "ok"
        elif self.backend in _SIMULATION_BACKENDS:
            if self.strict_real_inference:
                self._raise_provider_error(
                    "simulation_disallowed",
                    "Simulation backend cannot execute in strict real-inference mode.",
                )
            answer = self._generate_simulation(prompt, system_prompt, max_tokens, temperature)
            status = "simulation_mode"
        else:
            raise ValueError(f"Unsupported LLM backend: '{self.backend}'")

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.last_call_metadata = {
            "provider": self.backend,
            "model": self.model,
            "strict_real_inference": self.strict_real_inference,
            "is_simulation": self.backend in _SIMULATION_BACKENDS,
            "error_status": status,
            "token_usage": self.last_token_usage,
        }
        logger.info(
            "LLM inference completed | provider=%s | model=%s | status=%s | latency_ms=%.2f",
            self.backend,
            self.model,
            status,
            elapsed_ms,
        )
        return answer.strip(), round(elapsed_ms, 2)


def get_llm_client(
    backend: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    strict_real_inference: Optional[bool] = None,
) -> LLMClient:
    """Instantiate and return an LLMClient for requested provider configuration."""
    return LLMClient(
        backend=backend,
        model=model,
        api_key=api_key,
        base_url=base_url,
        strict_real_inference=strict_real_inference,
    )
