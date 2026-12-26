"""
app/core/translation/base.py
Abstract base class, exceptions, and data contracts for LLM translation providers.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Tuple
from app.core.models import TranslationBlock, collapse_ocr_repetitions, BlockType


@dataclass
class TranslationContext:
    """Carries chapter-level terminology, character register, and narrative continuity."""
    glossary: Dict[str, str] = field(default_factory=dict)
    character_notes: Dict[str, str] = field(default_factory=dict)
    previous_summary: str = ""
    reading_direction: str = "rtl"  # "rtl" for manga, "ltr" for webtoons
    page_boundaries: Optional[List[int]] = None  # Block counts per page when batching multiple pages
    recent_history: List[Tuple[str, str]] = field(default_factory=list)  # Trailing (src, dst) dialogue pairs


_REASONING_MODEL_MARKERS = ("reasoner", "deepseek-r1", "-r1", ":r1", "thinking", "qwq", "o1-", "o3-", "o4-")

LOCAL_OLLAMA_JA_MODEL = "sakura-14b-qwen3"
LOCAL_OLLAMA_EN_MODEL = "huihui_ai/qwen3-abliterated:14b"

SAKURA_SYSTEM_PROMPT = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。"
)

_OLLAMA_TAGS_CACHE: Dict[str, Any] = {"base": "", "ts": 0.0, "models": None}


def is_sakura_model(model: str) -> bool:
    return "sakura" in (model or "").strip().lower()


def is_qwen3_model(model: str) -> bool:
    return "qwen3" in (model or "").strip().lower()


def _ollama_base_url(endpoint: str) -> str:
    import re
    return re.sub(r'/v\d+(?:/chat/completions)?$|/api/chat$', '', (endpoint or "").strip().rstrip('/'))


def _get_installed_ollama_models(endpoint: str) -> Optional[set]:
    """Queries local Ollama `/api/tags` (cached 30s, 0.5s timeout); returns None if unreachable."""
    import time
    import requests
    base = _ollama_base_url(endpoint)
    if not base:
        return None
    now = time.monotonic()
    if _OLLAMA_TAGS_CACHE["base"] == base and (now - _OLLAMA_TAGS_CACHE["ts"]) < 30.0:
        return _OLLAMA_TAGS_CACHE["models"]
    try:
        resp = requests.get(f"{base}/api/tags", timeout=0.5, proxies={"http": None, "https": None})
        if resp.status_code == 200:
            data = resp.json()
            names = {str(m.get("name", "")).strip().lower() for m in data.get("models", []) if m.get("name")}
            _OLLAMA_TAGS_CACHE.update({"base": base, "ts": now, "models": names})
            return names
    except Exception:
        pass
    _OLLAMA_TAGS_CACHE.update({"base": base, "ts": now, "models": None})
    return None


def _ollama_model_installed(name: str, installed: set) -> bool:
    n = (name or "").strip().lower()
    if not n:
        return False
    return (n in installed) or (f"{n}:latest" in installed) or (n.endswith(":latest") and n[:-7] in installed)


def resolve_local_ollama_model(
    configured_model: str,
    source_lang: str,
    blocks: Optional[List[TranslationBlock]] = None,
    endpoint: str = "",
) -> str:
    """
    Routes local Ollama translation by source language:
    - Japanese ('ja' or auto-detected kana) -> sakura-14b-qwen3
    - English  ('en' or auto-detected latin) -> huihui_ai/qwen3-abliterated:14b
    Falls back cleanly to `configured_model` if local Ollama tags prove the target model is not installed.
    """
    import re
    from app.core.translation.prompt_templates import normalize_source_lang

    norm = normalize_source_lang(source_lang)
    target = configured_model

    if norm == "ja":
        target = LOCAL_OLLAMA_JA_MODEL
    elif norm == "en":
        target = LOCAL_OLLAMA_EN_MODEL
    elif norm == "auto" and blocks:
        sample = " ".join((b.original_text or "").strip() for b in blocks if b.original_text)
        kana_cnt = sum(1 for c in sample if '\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff')
        latin_words = re.findall(r'[A-Za-z]{2,}', sample)
        if kana_cnt >= 2 or (kana_cnt >= 1 and len(latin_words) < 3):
            target = LOCAL_OLLAMA_JA_MODEL
        elif len(latin_words) >= 3 and kana_cnt == 0:
            target = LOCAL_OLLAMA_EN_MODEL
    elif is_sakura_model(configured_model):
        # Sakura is specialized for Japanese->Chinese; avoid routing Korean/other languages through it
        target = LOCAL_OLLAMA_EN_MODEL

    if endpoint and target != configured_model:
        installed = _get_installed_ollama_models(endpoint)
        if installed is not None and not _ollama_model_installed(target, installed):
            if _ollama_model_installed(configured_model, installed):
                return configured_model
    return target


def build_sakura_messages(
    blocks: List[TranslationBlock],
    context: Optional[TranslationContext] = None,
) -> List[Dict[str, str]]:
    """
    Builds official SakuraLLM line-by-line prompt (with optional GPT glossary and
    compact multi-turn recent history for cross-page pronoun/tone continuity).
    """
    import re
    lines = [re.sub(r'\s+', ' ', collapse_ocr_repetitions((b.original_text or "").strip())) for b in blocks]
    src_body = "\n".join(lines)
    if context and context.glossary:
        dict_lines = [f"{k}->{v}" for k, v in context.glossary.items() if k and v]
        user_msg = (
            "根据以下术语表（可以为空）：\n"
            + "\n".join(dict_lines)
            + "\n将下面的日文文本根据对应关系和备注翻译成中文：\n"
            + src_body
        )
    else:
        user_msg = f"将下面的日文文本翻译成中文：\n{src_body}"

    messages: List[Dict[str, str]] = [{"role": "system", "content": SAKURA_SYSTEM_PROMPT}]
    if context and context.recent_history:
        hist_pairs = [
            (
                re.sub(r'\s+', ' ', collapse_ocr_repetitions((s or "").strip())),
                re.sub(r'\s+', ' ', (d or "").strip()),
            )
            for s, d in context.recent_history[-8:]
            if (s or "").strip() and (d or "").strip()
        ]
        if hist_pairs:
            prev_src = "\n".join(s for s, _ in hist_pairs)
            prev_dst = "\n".join(d for _, d in hist_pairs)
            messages.append({"role": "user", "content": f"将下面的日文文本翻译成中文：\n{prev_src}"})
            messages.append({"role": "assistant", "content": prev_dst})
    messages.append({"role": "user", "content": user_msg})
    return messages


def parse_sakura_line_response(raw_text: str) -> List[str]:
    """Extracts translated lines from SakuraLLM response after stripping reasoning tags and chat tokens."""
    import re
    cleaned = re.sub(
        r'<(?:think|thought|reasoning)>[\s\S]*?</(?:think|thought|reasoning)>',
        '',
        raw_text or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r'<\|im_end\|>|<\|im_start\|>|</s>|<\|endoftext\|>',
        '',
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return [ln.strip() for ln in cleaned.splitlines() if ln.strip()]


def _append_sakura_history(
    base_history: List[Tuple[str, str]],
    translated_blocks: List[TranslationBlock],
    limit: int = 8,
) -> List[Tuple[str, str]]:
    hist = list(base_history)
    for blk in translated_blocks:
        orig = (blk.original_text or "").strip()
        tr = (blk.translated_text or "").strip()
        if orig and tr and tr != orig:
            hist.append((orig, tr))
    return hist[-limit:]


def translate_blocks_with_sakura(
    blocks: List[TranslationBlock],
    endpoint: str,
    model: str,
    context: Optional[TranslationContext],
    request_fn: Callable[[str, Dict[str, Any]], Dict[str, Any]],
    extra_params: Optional[Dict[str, Any]] = None,
) -> List[TranslationBlock]:
    """
    Translates Japanese blocks using SakuraLLM's native line-by-line format.
    If output line count diverges from input block count, recursively splits by page
    boundaries or midpoint so translations never shift across speech bubbles.
    """
    if not blocks:
        return []

    working_ctx = TranslationContext(
        glossary=dict(context.glossary) if (context and context.glossary) else {},
        character_notes=dict(context.character_notes) if (context and context.character_notes) else {},
        previous_summary=context.previous_summary if context else "",
        reading_direction=context.reading_direction if context else "rtl",
        page_boundaries=list(context.page_boundaries) if (context and context.page_boundaries) else None,
        recent_history=list(context.recent_history) if (context and context.recent_history) else [],
    )

    messages = build_sakura_messages(blocks, working_ctx)
    max_tok = (extra_params or {}).get("max_tokens")
    if max_tok is None:
        max_tok = estimate_compact_max_tokens(blocks, model)
    url, body = build_local_ollama_chat_request(
        endpoint, model, messages, temperature=0.1, max_tokens=max_tok, extra_params=extra_params
    )
    data = request_fn(url, body)
    raw_text = extract_chat_response_text(data)
    lines = parse_sakura_line_response(raw_text)

    if len(lines) == len(blocks):
        for blk, tr in zip(blocks, lines):
            blk.translated_text = tr
        return blocks

    if len(blocks) == 1:
        blocks[0].translated_text = " ".join(lines).strip() or blocks[0].original_text
        return blocks

    # Split safely along page boundaries (if multi-page) or midpoint to guarantee 1:1 line alignment
    boundaries = working_ctx.page_boundaries
    if boundaries and len(boundaries) > 1 and sum(boundaries) == len(blocks):
        offset = 0
        page_ctx = TranslationContext(
            glossary=working_ctx.glossary,
            character_notes=working_ctx.character_notes,
            previous_summary=working_ctx.previous_summary,
            reading_direction=working_ctx.reading_direction,
            page_boundaries=None,
            recent_history=list(working_ctx.recent_history),
        )
        for cnt in boundaries:
            if cnt > 0:
                sub = blocks[offset:offset + cnt]
                translate_blocks_with_sakura(
                    sub, endpoint, model, page_ctx, request_fn, extra_params
                )
                page_ctx.recent_history = _append_sakura_history(page_ctx.recent_history, sub)
            offset += cnt
        return blocks

    mid = len(blocks) // 2
    mid_ctx = TranslationContext(
        glossary=working_ctx.glossary,
        character_notes=working_ctx.character_notes,
        previous_summary=working_ctx.previous_summary,
        reading_direction=working_ctx.reading_direction,
        page_boundaries=None,
        recent_history=list(working_ctx.recent_history),
    )
    left_blocks = blocks[:mid]
    translate_blocks_with_sakura(left_blocks, endpoint, model, mid_ctx, request_fn, extra_params)
    mid_ctx.recent_history = _append_sakura_history(mid_ctx.recent_history, left_blocks)
    translate_blocks_with_sakura(blocks[mid:], endpoint, model, mid_ctx, request_fn, extra_params)
    return blocks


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
    src_chars = sum(len(collapse_ocr_repetitions((b.original_text or "").strip())) for b in blocks)
    est = int(len(blocks) * 24 + src_chars * 3.5 + 128)
    return max(256, min(4096, est))


def is_local_ollama_endpoint(endpoint: str) -> bool:
    ep = (endpoint or "").strip().lower()
    return ("127.0.0.1:11434" in ep) or ("localhost:11434" in ep)


def get_recommended_batch_limits(
    endpoint: str,
    model: str,
    source_lang: str,
    default_pages: int = 4,
    default_blocks: int = 20,
    default_chars: int = 600,
) -> Tuple[int, int, int]:
    """
    Tunes multi-page batch window limits for local Ollama specialist models to keep
    Sakura line-alignment crisp and Qwen3-14B JSON fast without extra binary splits.
    """
    if not is_local_ollama_endpoint(endpoint):
        return default_pages, default_blocks, default_chars
    eff_model = resolve_local_ollama_model(model, source_lang, blocks=None, endpoint=endpoint)
    if is_sakura_model(eff_model):
        return min(default_pages, 2), min(default_blocks, 18), min(default_chars, 500)
    if is_qwen3_model(eff_model):
        return min(default_pages, 3), min(default_blocks, 18), min(default_chars, 550)
    return default_pages, default_blocks, default_chars


def unload_local_ollama_model(endpoint: str, model: str = "") -> bool:
    """
    Sends a lightweight `keep_alive: 0` unload request to local Ollama so VRAM is cleanly
    reclaimed before GPU-heavy inpainting/OCR stages or at batch completion.
    """
    if not is_local_ollama_endpoint(endpoint):
        return False
    base = _ollama_base_url(endpoint)
    if not base:
        return False
    try:
        import requests
        targets: List[str] = [model.strip()] if (model or "").strip() else []
        if not targets:
            try:
                ps_resp = requests.get(f"{base}/api/ps", timeout=0.8, proxies={"http": None, "https": None})
                if ps_resp.status_code == 200:
                    for item in ps_resp.json().get("models", []):
                        mname = str(item.get("name") or item.get("model") or "").strip()
                        if mname:
                            targets.append(mname)
            except Exception:
                pass
        unloaded_any = False
        for mname in targets:
            try:
                r = requests.post(
                    f"{base}/api/generate",
                    json={"model": mname, "keep_alive": 0},
                    timeout=5.0,
                    proxies={"http": None, "https": None},
                )
                if r.status_code == 200:
                    unloaded_any = True
            except Exception:
                continue
        return unloaded_any
    except Exception:
        return False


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
    auto-scaling up to 8192 for large prompts) and `"think": false` for Qwen3 models.
    Saves ~1.9GB KV VRAM on models with 65536 default context and avoids slow CoT overhead.
    """
    base = _ollama_base_url(endpoint)
    url = f"{base}/api/chat"
    # Keep num_ctx stable (4096) across requests so Ollama never reloads the model or
    # flushes its prefix KV cache between batches; only bump to 8192 for huge prompts (>6000 chars).
    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
    default_ctx = 4096 if prompt_chars <= 6000 else 8192
    ep = extra_params or {}
    num_ctx = int(ep.get("num_ctx", default_ctx))
    if is_sakura_model(model):
        options: Dict[str, Any] = {
            "temperature": float(ep.get("temperature", 0.1)),
            "top_p": float(ep.get("top_p", 0.3)),
            "top_k": int(ep.get("top_k", 40)),
            "repeat_penalty": float(ep.get("repeat_penalty", 1.05)),
            "num_ctx": num_ctx,
        }
    else:
        options = {
            "temperature": temperature,
            "num_ctx": num_ctx,
        }
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
    }
    if "think" in ep:
        body["think"] = ep["think"]
    elif is_qwen3_model(model) and "thinking" not in (model or "").lower():
        body["think"] = False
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
        from app.core.config import DEFAULT_SYSTEM_PROMPT, LOCAL_FANSUB_SYSTEM_PROMPT, normalize_system_prompt
        from app.core.translation.prompt_templates import normalize_source_lang

        norm_prompt = normalize_system_prompt(self.config.system_prompt).strip()
        eff_ep = getattr(self, "endpoint", "") or self.config.endpoint
        if is_local_ollama_endpoint(eff_ep) and norm_prompt == DEFAULT_SYSTEM_PROMPT.strip():
            norm_prompt = LOCAL_FANSUB_SYSTEM_PROMPT.strip()
        parts = [norm_prompt]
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
