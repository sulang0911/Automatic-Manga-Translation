import json
import re
import requests
from typing import List, Dict, Any, Optional
from app.core.config import DEFAULT_SYSTEM_PROMPT, LOCAL_FANSUB_SYSTEM_PROMPT, normalize_system_prompt
from app.core.models import TranslationBlock
from app.core.translation.json_parser import align_translations_to_blocks, parse_llm_json_response

class TranslationEngine:
    def __init__(self, provider: str = "openai", api_key: str = "1", model: str = "huihui_ai/qwen3-abliterated:14b",
                 custom_endpoint: str = "", target_lang: str = "简体中文",
                 source_lang: str = "自动识别", temperature: float = 0.2, system_prompt: str = ""):
        prov_norm = (provider or "openai").strip().lower()
        if "antigravity" in prov_norm:
            prov_norm = "antigravity"
        self.provider = prov_norm
        self.api_key = api_key
        self.model = model
        self.custom_endpoint = custom_endpoint
        self.target_lang = target_lang
        self.source_lang = source_lang
        self.temperature = temperature
        self.system_prompt = normalize_system_prompt(system_prompt)

    def _get_api_url_and_headers(self):
        url = ""
        headers = {
            "Content-Type": "application/json"
        }

        if self.provider == "deepseek":
            url = f"{self.custom_endpoint.rstrip('/')}/chat/completions" if self.custom_endpoint else "https://api.deepseek.com/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.provider == "openai":
            url = f"{self.custom_endpoint.rstrip('/')}/chat/completions" if self.custom_endpoint else "https://api.openai.com/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.provider in ("gemini", "antigravity"):
            if self.provider == "gemini" and ("generativelanguage.googleapis.com" in self.custom_endpoint or not self.custom_endpoint):
                url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            else:
                ep = (self.custom_endpoint or "http://127.0.0.1:8045").rstrip('/')
                if ep.endswith("/chat/completions"):
                    url = ep
                else:
                    url = f"{ep}/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
            if self.api_key:
                headers["x-goog-api-key"] = self.api_key
            if self.provider == "antigravity":
                headers["User-Agent"] = "curl/8.4.0"
        else:  # custom
            endpoint = (self.custom_endpoint or "http://127.0.0.1:11434/v1").rstrip('/')
            if not endpoint.endswith("/chat/completions"):
                url = f"{endpoint}/chat/completions"
            else:
                url = endpoint
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

        return url, headers

    def _get_proxies_for_url(self, url: str):
        # 访问本地回环地址（如本地 Ollama 127.0.0.1 / localhost）强制绕过科学上网代理
        # 访问公网服务（如 DeepSeek / OpenAI / Gemini）则正常使用系统代理
        if "127.0.0.1" in url or "localhost" in url or "0.0.0.0" in url:
            return {"http": None, "https": None}
        return None

    def translate_blocks(
        self,
        blocks: List[Dict[str, Any]],
        progress_callback=None,
        onomatopoeia_mode: str = "normal",
        skip_interjections: bool = False,
        skip_in_scene_props: bool = True,
    ) -> List[Dict[str, Any]]:
        if not blocks:
            return []

        from app.core.pipeline.utils import (
            detect_in_scene_prop_block_indices,
            is_block_ignored_interjection,
            is_block_ignored_onomatopoeia,
        )
        prop_indices = detect_in_scene_prop_block_indices(blocks) if skip_in_scene_props else set()
        active_blocks: List[Dict[str, Any]] = []
        for idx, b in enumerate(blocks):
            if idx in prop_indices or is_block_ignored_onomatopoeia(b, onomatopoeia_mode) or is_block_ignored_interjection(b, skip_interjections):
                if isinstance(b, dict):
                    b["translated_text"] = ""
                else:
                    b.translated_text = ""
            else:
                active_blocks.append(b)

        if not active_blocks:
            return blocks

        def _clear_ignored_onomatopoeia():
            for idx, b in enumerate(blocks):
                if idx in prop_indices or is_block_ignored_onomatopoeia(b, onomatopoeia_mode) or is_block_ignored_interjection(b, skip_interjections):
                    if isinstance(b, dict):
                        b["translated_text"] = ""
                    else:
                        b.translated_text = ""

        if not self.api_key and self.provider != "custom":
            # If no API key provided, generate simulated/preview translation
            if progress_callback:
                progress_callback(50, "未配置 API Key，正在使用本地演示翻译模式...")
            for b in active_blocks:
                if not b.get("translated_text"):
                    b["translated_text"] = f"【译】{b.get('original_text', '')}"
            return blocks

        if self.provider == "antigravity":
            from app.core.translation.antigravity_provider import AntigravityGeminiProvider
            from app.core.translation.base import ProviderConfig
            prov = AntigravityGeminiProvider(
                ProviderConfig(
                    provider_name="antigravity",
                    api_key=self.api_key,
                    model=self.model or "gemini-2.5-flash",
                    endpoint=self.custom_endpoint,
                    temperature=self.temperature,
                    timeout_seconds=120.0,
                )
            )
            tb_blocks = [TranslationBlock.from_dict(b) if isinstance(b, dict) else b for b in active_blocks]
            res_tb = prov.translate_text_blocks(
                tb_blocks,
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                progress_callback=progress_callback,
            )
            for orig_b, aligned_b in zip(active_blocks, res_tb):
                if isinstance(orig_b, dict):
                    orig_b["translated_text"] = aligned_b.translated_text
                    if aligned_b.type:
                        orig_b["type"] = aligned_b.type
                else:
                    orig_b.translated_text = aligned_b.translated_text
                    if aligned_b.type:
                        orig_b.type = aligned_b.type
            _clear_ignored_onomatopoeia()
            return blocks

        if progress_callback:
            progress_callback(20, f"正在向 {self.provider.upper()} ({self.model}) 发送翻译请求...")

        from app.core.pipeline import normalize_domain_slang, clean_translation_syntax
        from app.core.translation.base import (
            estimate_compact_max_tokens,
            is_local_ollama_endpoint,
            is_sakura_model,
            resolve_local_ollama_model,
            build_local_ollama_chat_request,
            extract_chat_response_text,
            translate_blocks_with_sakura,
        )

        url, headers = self._get_api_url_and_headers()
        tb_blocks = [
            TranslationBlock.from_dict(b) if isinstance(b, dict) else b
            for b in active_blocks
        ]
        is_local = is_local_ollama_endpoint(url)
        effective_model = (
            resolve_local_ollama_model(self.model, self.source_lang, tb_blocks, endpoint=url)
            if is_local else self.model
        )
        proxies = self._get_proxies_for_url(url)

        if is_local and is_sakura_model(effective_model):
            try:
                def _sakura_req(req_url: str, req_body: dict) -> dict:
                    rk = {"headers": headers, "json": req_body, "timeout": 120}
                    if proxies:
                        rk["proxies"] = proxies
                    r = requests.post(req_url, **rk)
                    if r.status_code != 200:
                        raise RuntimeError(f"API Error ({r.status_code}): {r.text}")
                    return r.json()

                aligned_tb = translate_blocks_with_sakura(
                    blocks=tb_blocks,
                    endpoint=url,
                    model=effective_model,
                    context=None,
                    request_fn=_sakura_req,
                )
                for orig_b, aligned_b in zip(active_blocks, aligned_tb):
                    clean_text = re.sub(r'<\|im_end\|>|<\|im_start\|>|</s>|<\|endoftext\|>', '', str(aligned_b.translated_text)).strip()
                    clean_text = clean_translation_syntax(clean_text, str(orig_b.get("original_text", "")))
                    if isinstance(orig_b, dict):
                        orig_b["translated_text"] = clean_text
                    else:
                        orig_b.translated_text = clean_text
                _clear_ignored_onomatopoeia()
                if progress_callback:
                    progress_callback(100, f"成功完成 {len(active_blocks)} 个对话气泡翻译")
                return blocks
            except Exception as e:
                print(f"[-] Translation request failed: {e}")
                for b in active_blocks:
                    if not b.get("translated_text"):
                        b["translated_text"] = f"[翻译错误: {e}]"
                raise e

        # Asymmetric `[key] text` input + compact JSON output (eliminates echo bloat & copy-bias)
        raw_ids = [str(b.get("id") or "").strip() for b in active_blocks]
        use_compact_seq = (
            len(set(raw_ids)) != len(raw_ids)
            or any((not rid) or len(rid) > 4 for rid in raw_ids)
        )
        keys = [str(idx + 1) if use_compact_seq else raw_ids[idx] for idx in range(len(active_blocks))]
        from app.core.models import collapse_ocr_repetitions
        lines = [
            f"[{k}] {collapse_ocr_repetitions(normalize_domain_slang(b.get('original_text', ''))).replace(chr(13), '').replace(chr(10), chr(10) + '    ')}"
            for k, b in zip(keys, active_blocks)
        ]
        first_key = keys[0] if keys else "1"
        user_message = (
            f"Target Language: {self.target_lang}\n"
            f"Source Language: {self.source_lang}\n\n"
            "Dialogue list (in narrative reading order):\n"
            f"{chr(10).join(lines)}\n\n"
            f"Translate every item faithfully into {self.target_lang} (NEVER copy source text untranslated). "
            "Return ONLY a single compact JSON object mapping each key to its translation "
            "(do NOT repeat original text; prefix pure non-verbal hand-drawn SFX with [SFX]):\n"
            f'{{"{first_key}":"..."}}'
        )

        eff_sys_prompt = (
            LOCAL_FANSUB_SYSTEM_PROMPT
            if (is_local and self.system_prompt.strip() == DEFAULT_SYSTEM_PROMPT.strip())
            else self.system_prompt
        )
        messages = [
            {"role": "system", "content": eff_sys_prompt},
            {"role": "user", "content": user_message}
        ]

        max_tok = estimate_compact_max_tokens(tb_blocks, effective_model)
        if is_local:
            url, body = build_local_ollama_chat_request(
                url, effective_model, messages, self.temperature, max_tok
            )
        else:
            body = {
                "model": effective_model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": max_tok or 2048,
                "response_format": {"type": "json_object"} if "gpt-4" in effective_model or "deepseek" in effective_model else None
            }
            # Clean None values
            body = {k: v for k, v in body.items() if v is not None}

        req_kwargs = {"headers": headers, "json": body, "timeout": 120}
        if proxies:
            req_kwargs["proxies"] = proxies
        try:
            resp = requests.post(url, **req_kwargs)
            if resp.status_code != 200:
                raise RuntimeError(f"API Error ({resp.status_code}): {resp.text}")

            result_json = resp.json()
            raw_content = extract_chat_response_text(result_json).strip()

            if progress_callback:
                progress_callback(80, "正在解析翻译结果与对齐气泡...")

            parsed_list = self._parse_json_response(raw_content)

            # Robust multi-tier alignment to blocks (compact_key_mode handles "1".."N" directly)
            aligned_tb = align_translations_to_blocks(parsed_list, tb_blocks, compact_key_mode=True)

            for orig_b, aligned_b in zip(active_blocks, aligned_tb):
                clean_text = re.sub(r'<\|im_end\|>|<\|im_start\|>|</s>|<\|endoftext\|>', '', str(aligned_b.translated_text)).strip()
                clean_text = clean_translation_syntax(clean_text, str(orig_b.get("original_text", "")))
                if isinstance(orig_b, dict):
                    orig_b["translated_text"] = clean_text
                    if aligned_b.type:
                        orig_b["type"] = aligned_b.type
                else:
                    orig_b.translated_text = clean_text
                    if aligned_b.type:
                        orig_b.type = aligned_b.type

            _clear_ignored_onomatopoeia()

            if progress_callback:
                progress_callback(100, f"成功完成 {len(active_blocks)} 个对话气泡翻译")

            return blocks

        except Exception as e:
            print(f"[-] Translation request failed: {e}")
            # Fallback so pipeline doesn't break
            for b in active_blocks:
                if not b.get("translated_text"):
                    b["translated_text"] = f"[翻译错误: {e}]"
            raise e

    def _parse_json_response(self, text: str) -> List[Dict[str, Any]]:
        # Strip markdown code fences ```json ... ```
        clean_text = text.strip()
        if "```" in clean_text:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
            if match:
                clean_text = match.group(1).strip()

        try:
            data = json.loads(clean_text)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                # Check if wrapped inside a key like 'translations', 'data', 'result'
                for k in ["translations", "data", "results", "dialogues", "items"]:
                    if k in data and isinstance(data[k], list):
                        return data[k]
                if "translated_text" in data or "translation" in data:
                    return [data]
                # Dictionary mapping id -> text or {translated_text: ...}
                mapped = []
                for k, v in data.items():
                    if isinstance(v, dict):
                        mapped.append({"id": k, **v})
                    else:
                        mapped.append({"id": k, "translated_text": "" if v is None else str(v)})
                return mapped
        except Exception:
            pass

        # Regex fallback
        results = []
        matches = re.findall(r'["\']id["\']\s*:\s*["\'](.*?)["\'][\s,]*["\']translated_text["\']\s*:\s*["\'](.*?)["\']', text)
        for m_id, m_text in matches:
            results.append({"id": m_id, "translated_text": m_text})

        return results

    def test_connection(self, text_to_translate: str = "Hello! This is a translation connectivity test.") -> str:
        """
        Tests model connectivity and translation quality with a single test phrase.
        Returns the translated string, or raises RuntimeError/ValueError on failure.
        """
        if not self.api_key and self.provider != "custom":
            raise ValueError(f"未配置 API Key！请先填入有效的 {self.provider.upper()} API Key。")

        if self.provider == "antigravity" or (self.provider == "gemini" and self.custom_endpoint):
            try:
                from app.core.translation.antigravity_provider import AntigravityGeminiProvider
                from app.core.translation.base import ProviderConfig
                prov = AntigravityGeminiProvider(
                    ProviderConfig(
                        provider_name="antigravity",
                        api_key=self.api_key,
                        model=self.model or "gemini-2.5-flash",
                        endpoint=self.custom_endpoint,
                        temperature=self.temperature,
                        timeout_seconds=120.0,
                    )
                )
                test_block = TranslationBlock(id="test_1", original_text=text_to_translate)
                res_blocks = prov.translate_text_blocks(
                    [test_block],
                    source_lang=self.source_lang,
                    target_lang=self.target_lang,
                )
                if res_blocks and res_blocks[0].translated_text:
                    return res_blocks[0].translated_text.strip()
            except Exception as anti_err:
                if self.provider == "antigravity":
                    raise RuntimeError(str(anti_err))

        url, headers = self._get_api_url_and_headers()
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"请将以下内容翻译为{self.target_lang}：\n{text_to_translate}"}
        ]
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 512,
        }

        proxies = self._get_proxies_for_url(url)
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=60, proxies=proxies)
        except requests.exceptions.RequestException as req_err:
            raise RuntimeError(f"网络连接失败或超时: {req_err}")

        if resp.status_code != 200:
            err_msg = resp.text
            try:
                err_data = resp.json()
                if "error" in err_data:
                    err_msg = err_data["error"].get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")

        try:
            result_json = resp.json()
            choices = result_json.get("choices", [])
            if choices and len(choices) > 0:
                raw_text = choices[0].get("message", {}).get("content", "").strip()
                raw_text = re.sub(r'<\|im_end\|>|<\|im_start\|>|</s>|<\|endoftext\|>', '', raw_text).strip()
                if raw_text:
                    return raw_text
            raise RuntimeError(f"响应缺少 choices 内容: {result_json}")
        except Exception as parse_err:
            if isinstance(parse_err, RuntimeError):
                raise parse_err
            raise RuntimeError(f"解析响应内容失败: {parse_err}, 原始返回: {resp.text[:200]}")
