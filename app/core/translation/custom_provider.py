"""
app/core/translation/custom_provider.py
Universal OpenAI-compatible Custom Provider (Ollama, vLLM, LMStudio, OneAPI, SiliconFlow).
"""
import re
import time
import requests
from typing import List, Optional, Callable
from app.core.models import TranslationBlock
from app.core.translation.base import (
    BaseTranslationProvider, ProviderConfig,
    TranslationContext, DiagnosticResult,
    estimate_compact_max_tokens,
    is_local_ollama_endpoint,
    is_sakura_model,
    resolve_local_ollama_model,
    build_local_ollama_chat_request,
    extract_chat_response_text,
    translate_blocks_with_sakura,
)
from app.core.translation.prompt_templates import PromptTemplates
from app.core.translation.retry_handler import execute_http_request_with_retry
from app.core.translation.json_parser import parse_llm_json_response, extract_translation_map, align_translations_to_blocks


class CustomOpenAIProvider(BaseTranslationProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.endpoint = self._normalize_endpoint(config.endpoint)
        self.model = config.model or "default-model"

    @staticmethod
    def _normalize_endpoint(endpoint: str) -> str:
        if not endpoint or not endpoint.strip():
            return "http://localhost:11434/v1/chat/completions"
        ep = endpoint.strip().rstrip('/')
        if ep.endswith("/chat/completions"):
            ep = ep[:-len("/chat/completions")].rstrip('/')
        if not re.search(r'/v\d+(?:alpha|beta)?(?:/openai)?$', ep):
            ep = f"{ep}/v1"
        return f"{ep}/chat/completions"

    def supports_vision(self) -> bool:
        return any(v in self.model.lower() for v in ["vl", "vision", "llava", "qvq", "gpt-4o"])

    def translate_text_blocks(
        self,
        blocks: List[TranslationBlock],
        source_lang: str,
        target_lang: str,
        context: Optional[TranslationContext] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> List[TranslationBlock]:
        if not blocks:
            return []

        is_local = is_local_ollama_endpoint(self.endpoint)
        effective_model = (
            resolve_local_ollama_model(self.model, source_lang, blocks, endpoint=self.endpoint)
            if is_local else self.model
        )

        if progress_callback:
            progress_callback(20, f"正在向自定义 API ({effective_model}) 发送翻译请求...")

        headers = {"Content-Type": "application/json"}
        if self.config.api_key and self.config.api_key.lower() not in ["none", ""]:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        if is_local and is_sakura_model(effective_model):
            def _sakura_req(req_url: str, req_body: dict) -> dict:
                r = execute_http_request_with_retry(
                    method="POST",
                    url=req_url,
                    headers=headers,
                    json_payload=req_body,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.max_retries,
                    provider_name="Custom API",
                    progress_callback=progress_callback,
                    proxies=self.resolve_proxies()
                )
                return r.json()

            blocks = translate_blocks_with_sakura(
                blocks=blocks,
                endpoint=self.endpoint,
                model=effective_model,
                context=context,
                request_fn=_sakura_req,
                extra_params=self.config.extra_params,
            )
            if progress_callback:
                progress_callback(100, f"自定义 API ({effective_model}) 成功完成 {len(blocks)} 个气泡翻译")
            return blocks

        sys_prompt = self.build_text_system_prompt(source_lang, target_lang, context)
        page_boundaries = context.page_boundaries if context else None
        user_msg = PromptTemplates.build_text_user_message(
            blocks, source_lang, target_lang, compact_keys=True, page_boundaries=page_boundaries
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg}
        ]
        max_tok = self.config.extra_params.get("max_tokens") if self.config.extra_params else None
        if max_tok is None:
            max_tok = estimate_compact_max_tokens(blocks, effective_model)

        if is_local:
            req_url, body = build_local_ollama_chat_request(
                self.endpoint, effective_model, messages, self.config.temperature, max_tok, self.config.extra_params
            )
        else:
            req_url = self.endpoint
            body = {
                "model": effective_model,
                "messages": messages,
                "temperature": self.config.temperature
            }
            if max_tok is not None:
                body["max_tokens"] = max_tok

        resp = execute_http_request_with_retry(
            method="POST",
            url=req_url,
            headers=headers,
            json_payload=body,
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
            provider_name="Custom API",
            progress_callback=progress_callback,
            proxies=self.resolve_proxies()
        )

        data = resp.json()
        raw_text = extract_chat_response_text(data)
        parsed = parse_llm_json_response(raw_text)
        blocks = align_translations_to_blocks(parsed, blocks, compact_key_mode=True)

        if progress_callback:
            progress_callback(100, f"自定义 API 成功完成 {len(blocks)} 个气泡翻译")

        return blocks

    def test_connection(self) -> DiagnosticResult:
        start_time = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.config.api_key and self.config.api_key.lower() not in ["none", ""]:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 5
        }
        try:
            px = self.resolve_proxies()
            resp = requests.post(self.endpoint, headers=headers, json=body, timeout=10.0,
                                 **({} if px is None else {"proxies": px}))
            latency = (time.perf_counter() - start_time) * 1000
            if resp.status_code == 200:
                return DiagnosticResult(
                    success=True, provider="Custom", model=self.model,
                    latency_ms=round(latency, 1), message="连接成功"
                )
            return DiagnosticResult(
                success=False, provider="Custom", model=self.model,
                latency_ms=round(latency, 1), message=f"HTTP {resp.status_code}: {resp.text}"
            )
        except Exception as e:
            return DiagnosticResult(
                success=False, provider="Custom", model=self.model, latency_ms=0,
                message=str(e), suggested_action="请检查自定义端点 URL 是否可访问（如是否包含 /v1/chat/completions）。"
            )
