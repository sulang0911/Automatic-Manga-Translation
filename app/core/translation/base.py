"""
app/core/translation/base.py
Abstract base class, exceptions, and data contracts for LLM translation providers.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from app.core.models import TranslationBlock, BlockType


@dataclass
class TranslationContext:
    """Carries chapter-level terminology, character register, and narrative continuity."""
    glossary: Dict[str, str] = field(default_factory=dict)
    character_notes: Dict[str, str] = field(default_factory=dict)
    previous_summary: str = ""
    reading_direction: str = "rtl"  # "rtl" for manga, "ltr" for webtoons
    page_boundaries: Optional[List[int]] = None  # Block counts per page when batching multiple pages


_REASONING_MODEL_MARKERS = ("reasoner", "deepseek-r1", "-r1", ":r1", "thinking", "qwq", "o1-", "o3-", "o4-")


def estimate_compact_max_tokens(blocks: List[TranslationBlock], model: str = "") -> Optional[int]:
    """
    Computes a generous upper bound for compact JSON translation output to prevent
    runaway repetition loops without ever truncating legitimate translations.
    Returns None for reasoning/CoT models whose hidden thoughts consume max_tokens.
    """
    m = (model or "").strip().lower()
    if any(tok in m for tok in _REASONING_MODEL_MARKERS) or m in ("o1", "o3", "o4"):
        return None
    if not blocks:
        return 256
    src_chars = sum(len((b.original_text or "").strip()) for b in blocks)
    est = int(len(blocks) * 24 + src_chars * 3.5 + 128)
    return max(256, min(4096, est))


def is_local_ollama_endpoint(endpoint: str) -> bool:
    ep = (endpoint or "").strip().lower()
    return ("127.0.0.1:11434" in ep) or ("localhost:11434" in ep)


def build_local_ollama_chat_request(
    endpoint: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: Optional[int],
    extra_params: Optional[Dict[str, Any]] = None,
) -> tuple[str, Dict[str, Any]]:
    """
    Builds a native Ollama `/api/chat` payload with bounded `num_ctx` (default 4096,
    auto-scaling up to 8192 for large prompts). Saves ~1.9GB KV VRAM on models with
    65536 default context and improves decode throughput without changing model weights.
    """
    import re
    base = re.sub(r'/v\d+(?:/chat/completions)?$', '', (endpoint or "").strip().rstrip('/'))
    url = f"{base}/api/chat"
    # Keep num_ctx stable (4096) across requests so Ollama never reloads the model or
    # flushes its prefix KV cache between batches; only bump to 8192 for huge prompts (>6000 chars).
    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
    default_ctx = 4096 if prompt_chars <= 6000 else 8192
    num_ctx = int((extra_params or {}).get("num_ctx", default_ctx))
    options: Dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
    }
    return url, body


def extract_chat_response_text(data: Dict[str, Any]) -> str:
    """Extracts assistant text from either OpenAI `/v1/chat/completions` or Ollama `/api/chat`."""
    if isinstance(data, dict):
        if "choices" in data and data["choices"]:
            return str(data["choices"][0]["message"]["content"])
        if "message" in data and isinstance(data["message"], dict):
            return str(data["message"].get("content", ""))
    raise ValueError(f"无法解析模型响应内容: {str(data)[:200]}")


@dataclass
class ProviderConfig:
    provider_name: str
    api_key: str = ""
    model: str = ""
    endpoint: str = ""
    temperature: float = 0.2
    timeout_seconds: float = 120.0
    max_retries: int = 3
    initial_retry_delay: float = 1.0
    backoff_factor: float = 2.0
    custom_headers: Dict[str, str] = field(default_factory=dict)
    extra_params: Dict[str, Any] = field(default_factory=dict)
    proxy_url: str = ""  # "" = use system env, "none"/"direct" = bypass proxy, or explicit URL e.g. "http://127.0.0.1:10808"
    system_prompt: str = ""  # Empty/legacy prompt auto-normalizes to DEFAULT_SYSTEM_PROMPT


@dataclass
class DiagnosticResult:
    success: bool
    provider: str
    model: str
    latency_ms: float
    message: str
    status_code: Optional[int] = None
    error_code: Optional[str] = None
    suggested_action: Optional[str] = None


# Custom Exception Hierarchy
class TranslationError(Exception):
    """Base exception for all translation-related failures."""
    def __init__(
        self,
        message: str,
        provider: str = "",
        status_code: Optional[int] = None,
        retryable: bool = False,
        suggested_action: str = ""
    ):
        display_msg = f"{message}\n👉 建议: {suggested_action}" if suggested_action else message
        super().__init__(display_msg)
        self.raw_message = message
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.suggested_action = suggested_action


class RateLimitError(TranslationError):
    def __init__(self, message: str, provider: str = "", retry_after: Optional[float] = None):
        super().__init__(
            message,
            provider=provider,
            status_code=429,
            retryable=True,
            suggested_action="API 请求频率超限，正在自动退避重试，请稍候..."
        )
        self.retry_after = retry_after


class QuotaExhaustedError(TranslationError):
    def __init__(self, message: str, provider: str = ""):
        super().__init__(
            message,
            provider=provider,
            status_code=429,
            retryable=False,
            suggested_action="API 账户配额或余额已耗尽，请在服务商控制台充值或更换 API Key。"
        )


class AuthenticationError(TranslationError):
    def __init__(self, message: str, provider: str = ""):
        super().__init__(
            message,
            provider=provider,
            status_code=401,
            retryable=False,
            suggested_action="API Key 无效或已被注销，请在设置中重新检查密钥。"
        )


class ModelNotFoundError(TranslationError):
    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(
            message,
            provider=provider,
            status_code=404,
            retryable=False,
            suggested_action=f"模型 '{model}' 不存在或无访问权限，请检查模型名称。"
        )


class BaseTranslationProvider(ABC):
    def __init__(self, config: ProviderConfig):
        self.config = config

    def resolve_proxies(self) -> Optional[Dict[str, str]]:
        """
        Converts config.proxy_url to a proxies dict for requests.
          - proxy_url == ""            → None  (inherit system HTTP_PROXY/HTTPS_PROXY env vars)
          - proxy_url == "none"|"direct" → {}  (bypass all proxies, connect directly)
          - proxy_url == "http://..."  → {"http": url, "https": url}
        """
        url = self.config.proxy_url.strip()
        if not url:
            return None  # use system env
        if url.lower() in ("none", "direct", "no_proxy", "noproxy"):
            return {}    # bypass proxy entirely
        return {"http": url, "https": url}

    def build_text_system_prompt(
        self,
        source_lang: str,
        target_lang: str,
        context: Optional[TranslationContext] = None,
    ) -> str:
        """Composes the normalized persona prompt with concise structural and context rules."""
        from app.core.config import normalize_system_prompt
        from app.core.translation.prompt_templates import normalize_source_lang

        parts = [normalize_system_prompt(self.config.system_prompt).strip()]
        norm = normalize_source_lang(source_lang)
        rd = (context.reading_direction or "").lower() if context and context.reading_direction else ""
        if rd in ("ltr", "western_ltr") or (not rd and norm == "en"):
            order_desc = "自左向右、自上而下（欧美漫画阅读顺序）"
        elif rd in ("ttb", "webtoon_ttb", "vertical") or (not rd and norm == "ko"):
            order_desc = "自上而下（条漫阅读顺序）"
        else:
            order_desc = "自右向左、自上而下（日漫阅读顺序）"

        src_desc = "自动识别源语言（如日/韩/英/繁中等）" if norm == "auto" else f"源语言：{source_lang}"
        parts.append(
            f"【翻译任务参数】{src_desc}；目标语言：{target_lang}；气泡按{order_desc}排列。\n"
            '请严格仅输出一个紧凑纯 JSON 对象（不要包含额外说明、Markdown 或复述原文），'
            '键为输入编号字符串，值为对应译文，例如：{"1":"译文1","2":"译文2"}。\n'
            '仅当某条属于纯画面手绘拟声词（非对白、独白或旁白）时，在译文开头加 [SFX] 标记'
            '（如 {"3":"[SFX]咚！"}）；普通对白与旁白不要加任何前缀。'
        )
        if context:
            if context.glossary:
                terms = "\n".join(f"- {k} => {v}" for k, v in context.glossary.items())
                parts.append(f"【术语表】\n{terms}")
            if context.character_notes:
                notes = "\n".join(f"- {k}: {v}" for k, v in context.character_notes.items())
                parts.append(f"【角色设定】\n{notes}")
            if context.previous_summary:
                parts.append(f"【上文衔接】\n{context.previous_summary}")
        return "\n\n".join(p for p in parts if p)

    @abstractmethod
    def translate_text_blocks(
        self,
        blocks: List[TranslationBlock],
        source_lang: str,
        target_lang: str,
        context: Optional[TranslationContext] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> List[TranslationBlock]:
        """Translates an array of detected OCR text blocks."""
        pass

    @abstractmethod
    def supports_vision(self) -> bool:
        """Returns True if this provider can perform multimodal vision translation."""
        pass

    def translate_vision(
        self,
        image_bytes: bytes,
        target_lang: str,
        source_lang: str = "auto",
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> List[TranslationBlock]:
        """Multimodal image translation fallback (optional for vision models)."""
        raise NotImplementedError(f"Provider {self.config.provider_name} does not support vision translation.")

    @abstractmethod
    def test_connection(self) -> DiagnosticResult:
        """Sends a minimal diagnostic query to verify credentials, endpoint, and latency."""
        pass
