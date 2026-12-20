"""
app/core/translation/manager.py
Translation Manager: Provider Registry, Switcher, Credential Store, and Diagnostic Ping.
"""
from typing import Dict, Type, Optional, List, Any, Callable, Union
import re
import numpy as np

from app.core.models import TranslationBlock
from app.core.translation.base import (
    BaseTranslationProvider, ProviderConfig,
    TranslationContext, DiagnosticResult, TranslationError
)
from app.core.translation.deepseek_provider import DeepSeekProvider
from app.core.translation.openai_provider import OpenAIProvider
from app.core.translation.gemini_provider import GeminiProvider
from app.core.translation.antigravity_provider import AntigravityGeminiProvider
from app.core.translation.custom_provider import CustomOpenAIProvider


class TranslationManager:
    SUPPORTS_PAGE_BATCHING = True
    _instance: Optional['TranslationManager'] = None
    _providers: Dict[str, Type[BaseTranslationProvider]] = {}

    def __init__(self):
        self._provider_instances: Dict[str, BaseTranslationProvider] = {}
        self._credentials: Dict[str, ProviderConfig] = {}
        self._active_provider_name: str = "deepseek"
        self._chapter_context: TranslationContext = TranslationContext()
        self._ensure_default_providers()

    def _ensure_default_providers(self):
        if not self._providers:
            self._providers["deepseek"] = DeepSeekProvider
            self._providers["openai"] = OpenAIProvider
            self._providers["gemini"] = GeminiProvider
            self._providers["antigravity"] = AntigravityGeminiProvider
            self._providers["antigravity_gemini"] = AntigravityGeminiProvider
            self._providers["custom"] = CustomOpenAIProvider
        elif "antigravity" not in self._providers:
            self._providers["antigravity"] = AntigravityGeminiProvider
            self._providers["antigravity_gemini"] = AntigravityGeminiProvider

    @classmethod
    def get_instance(cls) -> 'TranslationManager':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def register_provider(cls, name: str, provider_cls: Type[BaseTranslationProvider]):
        cls._providers[name.lower()] = provider_cls

    @classmethod
    def get_registered_providers(cls) -> List[str]:
        if not cls._providers:
            cls._providers["deepseek"] = DeepSeekProvider
            cls._providers["openai"] = OpenAIProvider
            cls._providers["gemini"] = GeminiProvider
            cls._providers["antigravity"] = AntigravityGeminiProvider
            cls._providers["custom"] = CustomOpenAIProvider
        elif "antigravity" not in cls._providers:
            cls._providers["antigravity"] = AntigravityGeminiProvider
        return list(cls._providers.keys())

    @staticmethod
    def _normalize_provider_name(name: str) -> str:
        name_key = (name or "deepseek").strip().lower()
        if "antigravity" in name_key:
            return "antigravity"
        return name_key

    def set_active_provider(self, name: str, config: Optional[ProviderConfig] = None):
        self._ensure_default_providers()
        name_key = self._normalize_provider_name(name)
        if name_key not in self._providers:
            raise ValueError(f"Provider '{name}' is not registered. Available: {self.get_registered_providers()}")

        self._active_provider_name = name_key
        if config is not None:
            config.provider_name = name_key
            self._credentials[name_key] = config
            self._provider_instances.pop(name_key, None)

    def get_active_provider(self) -> BaseTranslationProvider:
        self._ensure_default_providers()
        name = self._active_provider_name
        if name not in self._provider_instances:
            provider_cls = self._providers[name]
            config = self._credentials.get(name, ProviderConfig(provider_name=name))
            self._provider_instances[name] = provider_cls(config)
        return self._provider_instances[name]

    def update_credentials(self, provider_name: str, **kwargs):
        name_key = self._normalize_provider_name(provider_name)
        current_cfg = self._credentials.get(name_key, ProviderConfig(provider_name=name_key))
        for k, v in kwargs.items():
            if hasattr(current_cfg, k):
                setattr(current_cfg, k, v)
        self._credentials[name_key] = current_cfg
        self._provider_instances.pop(name_key, None)

    def get_credentials(self, provider_name: str) -> Optional[ProviderConfig]:
        return self._credentials.get(self._normalize_provider_name(provider_name))

    def test_connection(
        self,
        provider_name: Optional[str] = None,
        config: Optional[ProviderConfig] = None
    ) -> DiagnosticResult:
        """Executes diagnostic ping to test provider connectivity, model status, and latency."""
        self._ensure_default_providers()
        name = self._normalize_provider_name(provider_name or self._active_provider_name)
        if name not in self._providers:
            return DiagnosticResult(
                success=False, provider=name, model="", latency_ms=0,
                message=f"未注册的服务提供商: {name}", suggested_action="请选择支持的服务提供商"
            )

        provider_cls = self._providers[name]
        cfg = config or self._credentials.get(name, ProviderConfig(provider_name=name))
        provider_inst = provider_cls(cfg)
        return provider_inst.test_connection()

    def translate(
        self,
        blocks: List[Union[TranslationBlock, Dict[str, Any]]],
        image: Optional[np.ndarray] = None,
        mode: str = "text",
        source_lang: str = "自动识别",
        target_lang: str = "简体中文",
        progress_callback: Optional[Callable[[int, str], None]] = None,
        onomatopoeia_mode: str = "normal",
    ) -> List[Any]:
        """Unified translation entry point with format conversion and fallback handling."""
        provider = self.get_active_provider()

        # Handle empty blocks
        if not blocks and mode != "vision":
            return []

        # Convert input items to TranslationBlock instances for uniform internal handling
        is_dict_input = isinstance(blocks[0], dict) if blocks else False
        tb_blocks: List[TranslationBlock] = []
        for b in blocks:
            if isinstance(b, TranslationBlock):
                tb_blocks.append(b)
            elif isinstance(b, dict):
                tb_blocks.append(TranslationBlock.from_dict(b))

        # Determine reading order mode based on context or source_lang
        reading_mode = "manga_rtl"
        if self._chapter_context and self._chapter_context.reading_direction:
            rd = self._chapter_context.reading_direction.lower()
            if rd in ("ltr", "western_ltr"):
                reading_mode = "western_ltr"
            elif rd in ("ttb", "webtoon_ttb", "vertical"):
                reading_mode = "webtoon_ttb"
            elif rd in ("rtl", "manga_rtl"):
                reading_mode = "manga_rtl"
        elif source_lang:
            from app.core.translation.prompt_templates import normalize_source_lang
            norm_lang = normalize_source_lang(source_lang)
            if norm_lang == "en":
                reading_mode = "western_ltr"
            elif norm_lang == "ko":
                reading_mode = "webtoon_ttb"

        # Ensure sequential reading order to guarantee dialogue continuity for LLM
        has_reading_order = any(b.reading_order > 0 for b in tb_blocks)
        if has_reading_order:
            x_mult = 1 if reading_mode == "western_ltr" else -1
            tb_blocks.sort(key=lambda b: (b.reading_order if b.reading_order > 0 else 9999, x_mult * b.xmin, b.ymin))
        elif len(tb_blocks) > 1 and mode != "vision":
            try:
                from app.core.ocr.reading_order import sort_reading_order
                tb_blocks = sort_reading_order(tb_blocks, mode=reading_mode)
            except Exception:
                pass

        # Separate blocks with actual text (and non-ignored onomatopoeia) from skipped blocks
        from app.core.pipeline.utils import is_block_ignored_onomatopoeia
        active_blocks: List[TranslationBlock] = []
        for b in tb_blocks:
            if not (b.original_text and b.original_text.strip()) or is_block_ignored_onomatopoeia(b, onomatopoeia_mode):
                b.translated_text = ""
            else:
                active_blocks.append(b)

        def _finalize_blocks(result_blocks: List[TranslationBlock]) -> List[Any]:
            for rb in result_blocks:
                if is_block_ignored_onomatopoeia(rb, onomatopoeia_mode):
                    rb.translated_text = ""
            return [b.to_dict() for b in result_blocks] if is_dict_input else result_blocks

        if not active_blocks and mode != "vision":
            return _finalize_blocks(tb_blocks)

        # Local demonstration mode when API key is empty on non-local remote providers
        ep_lower = (getattr(provider.config, "endpoint", "") or "").lower()
        is_local_or_custom = (
            getattr(provider.config, "provider_name", "") in ("custom", "antigravity")
            or "127.0.0.1" in ep_lower
            or "localhost" in ep_lower
        )
        if not provider.config.api_key and not is_local_or_custom:
            if progress_callback:
                progress_callback(50, "未检测到 API Key，正在运行本地演示翻译模式...")
            for b in active_blocks:
                if not b.translated_text:
                    b.translated_text = f"【译】{b.original_text}"
            return _finalize_blocks(tb_blocks)

        # Vision mode fallback if requested and supported
        if mode == "vision" and provider.supports_vision() and image is not None:
            import cv2
            _, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            translated_tb = provider.translate_vision(
                buf.tobytes(), target_lang=target_lang, source_lang=source_lang,
                progress_callback=progress_callback
            )
            return _finalize_blocks(translated_tb)

        # Standard text translation mode (with automatic chunking for large page sets)
        CHUNK_SIZE = 25
        if len(active_blocks) > CHUNK_SIZE:
            total_active = len(active_blocks)
            for i in range(0, total_active, CHUNK_SIZE):
                chunk = active_blocks[i:i + CHUNK_SIZE]
                chunk_start_pct = int(20 + 75 * (i / total_active))
                chunk_end_pct = int(20 + 75 * (min(i + CHUNK_SIZE, total_active) / total_active))

                def make_chunk_cb(c_start: int, c_end: int, c_from: int, c_to: int):
                    def cb(pct: int, msg: str):
                        if progress_callback:
                            scaled = int(c_start + (c_end - c_start) * (pct / 100.0))
                            progress_callback(
                                min(98, max(1, scaled)),
                                f"[{c_from}-{c_to}/{total_active}] {msg}"
                            )
                    return cb

                chunk_cb = make_chunk_cb(chunk_start_pct, chunk_end_pct, i + 1, min(i + CHUNK_SIZE, total_active))

                # Build context for this chunk carrying narrative continuity from preceding chunks
                chunk_context = TranslationContext(
                    glossary=self._chapter_context.glossary,
                    character_notes=self._chapter_context.character_notes,
                    previous_summary=self._chapter_context.previous_summary,
                    reading_direction=self._chapter_context.reading_direction
                )
                if i > 0:
                    prev_dialogues = "\n".join(
                        f"- [{b.id}] 原文: {b.original_text} => 译文: {b.translated_text}"
                        for b in active_blocks[max(0, i - 3):i]
                        if b.translated_text
                    )
                    if prev_dialogues:
                        prefix = (chunk_context.previous_summary + "\n") if chunk_context.previous_summary else ""
                        chunk_context.previous_summary = f"{prefix}Previous dialogue context:\n{prev_dialogues}"

                provider.translate_text_blocks(
                    chunk,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    context=chunk_context,
                    progress_callback=chunk_cb
                )
            if progress_callback:
                progress_callback(100, f"所有 {len(active_blocks)} 个文本气泡翻译完成")
        else:
            provider.translate_text_blocks(
                active_blocks,
                source_lang=source_lang,
                target_lang=target_lang,
                context=self._chapter_context,
                progress_callback=progress_callback
            )
            self._repair_untranslated_blocks(
                provider, active_blocks, source_lang, target_lang, self._chapter_context
            )

        return _finalize_blocks(tb_blocks)

    @staticmethod
    def _needs_verbatim_repair(block: TranslationBlock, target_lang: str) -> bool:
        """Detects blocks dropped or left untranslated in source script after a multi-block call."""
        orig = (block.original_text or "").strip()
        if not orig:
            return False
        tr = (block.translated_text or "").strip()
        if not tr:
            return True
        if tr != orig:
            return False
        tgt = (target_lang or "").lower()
        target_is_zh = any(k in tgt for k in ("中", "zh", "ch"))
        if not target_is_zh:
            return False
        has_kana = any('\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff' for c in orig)
        has_hangul = any('\uac00' <= c <= '\ud7af' for c in orig)
        latin_words = re.findall(r'[A-Za-z]{2,}', orig)
        return has_kana or has_hangul or len(latin_words) >= 2

    def _repair_untranslated_blocks(
        self,
        provider: BaseTranslationProvider,
        blocks: List[TranslationBlock],
        source_lang: str,
        target_lang: str,
        context: Optional[TranslationContext],
    ) -> None:
        """Runs a single targeted retry ONLY for blocks omitted/left verbatim in a multi-block batch."""
        if len(blocks) <= 1:
            return
        missed = [b for b in blocks if self._needs_verbatim_repair(b, target_lang)]
        if not missed or len(missed) == len(blocks):
            return
        repair_ctx = TranslationContext(
            glossary=context.glossary if context else {},
            character_notes=context.character_notes if context else {},
            previous_summary=context.previous_summary if context else "",
            reading_direction=context.reading_direction if context else "rtl",
            page_boundaries=None,
        )
        saved_texts = [b.translated_text for b in missed]
        for b in missed:
            b.translated_text = ""
        try:
            provider.translate_text_blocks(
                missed,
                source_lang=source_lang,
                target_lang=target_lang,
                context=repair_ctx,
                progress_callback=None,
            )
        except Exception:
            for b, prev in zip(missed, saved_texts):
                if not b.translated_text:
                    b.translated_text = prev

    def translate_pages(
        self,
        pages_blocks: List[List[Union[TranslationBlock, Dict[str, Any]]]],
        source_lang: str = "自动识别",
        target_lang: str = "简体中文",
        onomatopoeia_mode: str = "normal",
        max_blocks_per_batch: int = 20,
        max_pages_per_batch: int = 4,
        max_chars_per_batch: int = 600,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> List[List[Any]]:
        """
        Translates multiple consecutive pages while batching adjacent pages into shared LLM
        requests up to (max_pages_per_batch, max_blocks_per_batch, max_chars_per_batch) to reduce
        round-trips and prefill overhead while preserving page boundaries and dialogue continuity.
        """
        if not pages_blocks:
            return []
        if len(pages_blocks) == 1:
            return [
                self.translate(
                    blocks=pages_blocks[0],
                    mode="text",
                    source_lang=source_lang,
                    target_lang=target_lang,
                    progress_callback=progress_callback,
                    onomatopoeia_mode=onomatopoeia_mode,
                )
            ]

        provider = self.get_active_provider()
        from app.core.pipeline.utils import is_block_ignored_onomatopoeia
        from app.core.translation.prompt_templates import normalize_source_lang

        reading_mode = "manga_rtl"
        if self._chapter_context and self._chapter_context.reading_direction:
            rd = self._chapter_context.reading_direction.lower()
            if rd in ("ltr", "western_ltr"):
                reading_mode = "western_ltr"
            elif rd in ("ttb", "webtoon_ttb", "vertical"):
                reading_mode = "webtoon_ttb"
            elif rd in ("rtl", "manga_rtl"):
                reading_mode = "manga_rtl"
        elif source_lang:
            norm_lang = normalize_source_lang(source_lang)
            if norm_lang == "en":
                reading_mode = "western_ltr"
            elif norm_lang == "ko":
                reading_mode = "webtoon_ttb"

        page_records: List[Dict[str, Any]] = []
        for raw_blocks in pages_blocks:
            is_dict_input = bool(raw_blocks) and isinstance(raw_blocks[0], dict)
            tb_blocks: List[TranslationBlock] = [
                b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
                for b in (raw_blocks or [])
            ]
            has_reading_order = any(b.reading_order > 0 for b in tb_blocks)
            if has_reading_order:
                x_mult = 1 if reading_mode == "western_ltr" else -1
                tb_blocks.sort(key=lambda b: (b.reading_order if b.reading_order > 0 else 9999, x_mult * b.xmin, b.ymin))
            elif len(tb_blocks) > 1:
                try:
                    from app.core.ocr.reading_order import sort_reading_order
                    tb_blocks = sort_reading_order(tb_blocks, mode=reading_mode)
                except Exception:
                    pass

            active_blocks: List[TranslationBlock] = []
            for b in tb_blocks:
                if not (b.original_text and b.original_text.strip()) or is_block_ignored_onomatopoeia(b, onomatopoeia_mode):
                    b.translated_text = ""
                else:
                    active_blocks.append(b)

            active_chars = sum(len((b.original_text or "").strip()) for b in active_blocks)
            page_records.append({
                "is_dict": is_dict_input,
                "tb_blocks": tb_blocks,
                "active": active_blocks,
                "chars": active_chars,
            })

        # Local demonstration mode when API key is empty on non-local remote providers
        ep_lower = (getattr(provider.config, "endpoint", "") or "").lower()
        is_local_or_custom = (
            getattr(provider.config, "provider_name", "") in ("custom", "antigravity")
            or "127.0.0.1" in ep_lower
            or "localhost" in ep_lower
        )
        if not provider.config.api_key and not is_local_or_custom:
            for rec in page_records:
                for b in rec["active"]:
                    if not b.translated_text:
                        b.translated_text = f"【译】{b.original_text}"
        else:
            # Partition pages into consecutive multi-page groups within block/page/char budget
            groups: List[List[int]] = []
            cur_group: List[int] = []
            cur_blocks = 0
            cur_chars = 0
            for idx, rec in enumerate(page_records):
                n_blk = len(rec["active"])
                if n_blk == 0:
                    continue
                n_chr = rec["chars"]
                if (
                    cur_group
                    and (
                        len(cur_group) >= max_pages_per_batch
                        or cur_blocks + n_blk > max_blocks_per_batch
                        or cur_chars + n_chr > max_chars_per_batch
                    )
                ):
                    groups.append(cur_group)
                    cur_group = []
                    cur_blocks = 0
                    cur_chars = 0
                cur_group.append(idx)
                cur_blocks += n_blk
                cur_chars += n_chr
                if n_blk >= max_blocks_per_batch:
                    groups.append(cur_group)
                    cur_group = []
                    cur_blocks = 0
                    cur_chars = 0
            if cur_group:
                groups.append(cur_group)

            total_groups = max(1, len(groups))
            for g_idx, group in enumerate(groups):
                if len(group) == 1 and len(page_records[group[0]]["active"]) > 25:
                    # Oversized single page: delegate to standard chunking in translate()
                    rec = page_records[group[0]]
                    res = self.translate(
                        blocks=rec["tb_blocks"],
                        mode="text",
                        source_lang=source_lang,
                        target_lang=target_lang,
                        progress_callback=progress_callback,
                        onomatopoeia_mode=onomatopoeia_mode,
                    )
                    rec["tb_blocks"] = res
                    continue

                merged_active: List[TranslationBlock] = []
                boundaries: List[int] = []
                for p_idx in group:
                    act = page_records[p_idx]["active"]
                    merged_active.extend(act)
                    boundaries.append(len(act))

                batch_ctx = TranslationContext(
                    glossary=self._chapter_context.glossary,
                    character_notes=self._chapter_context.character_notes,
                    previous_summary=self._chapter_context.previous_summary,
                    reading_direction=self._chapter_context.reading_direction,
                    page_boundaries=boundaries if len(boundaries) > 1 else None,
                )
                try:
                    provider.translate_text_blocks(
                        merged_active,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        context=batch_ctx,
                        progress_callback=progress_callback if total_groups == 1 else None,
                    )
                    self._repair_untranslated_blocks(
                        provider, merged_active, source_lang, target_lang, batch_ctx
                    )
                except Exception:
                    if len(group) == 1:
                        raise
                    # Safe fallback: isolate per-page if a multi-page request fails
                    for p_idx in group:
                        p_active = page_records[p_idx]["active"]
                        provider.translate_text_blocks(
                            p_active,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            context=self._chapter_context,
                            progress_callback=None,
                        )
                        self._repair_untranslated_blocks(
                            provider, p_active, source_lang, target_lang, self._chapter_context
                        )

                if progress_callback and total_groups > 1:
                    pct = int(100 * (g_idx + 1) / total_groups)
                    progress_callback(pct, f"已完成多页批处理翻译 ({g_idx + 1}/{total_groups})")

        outputs: List[List[Any]] = []
        for rec in page_records:
            tb_blocks = rec["tb_blocks"]
            for rb in tb_blocks:
                if is_block_ignored_onomatopoeia(rb, onomatopoeia_mode):
                    rb.translated_text = ""
            outputs.append([b.to_dict() for b in tb_blocks] if rec["is_dict"] else tb_blocks)
        return outputs

    # Chapter Glossary & Terminology Continuity
    def set_glossary(self, glossary: Dict[str, str]):
        self._chapter_context.glossary = glossary

    def add_glossary_term(self, term: str, translation: str):
        self._chapter_context.glossary[term] = translation

    def clear_context(self):
        self._chapter_context = TranslationContext()
