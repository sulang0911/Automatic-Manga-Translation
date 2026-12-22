"""
app/core/pipeline/batch_worker.py
Batch processing QThread worker executing sequential chapter translation.
Maintains shared engine instances, granular batch signals, automatic file export,
and aggressive inter-stage RAM/VRAM reclamation for 8GB RAM + GTX 1080 Ti systems.
"""
import os
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from typing import List, Dict, Any, Optional, Tuple

from desktop.core.ocr_engine import OCREngine
from desktop.core.inpaint_engine import InpaintEngine
from app.core.typography.engine import TypographyEngine
from app.core.inpaint.color_analyzer import refresh_blocks_text_colors
from app.core.translation import TranslationManager, ProviderConfig
from app.core.models import TranslationBlock
from app.core.cache.cache_manager import get_cache_manager, safe_cv2_imread, safe_cv2_imwrite
from app.core.pipeline.exporter import MangaExporter
from app.core.hardware import cleanup_gpu_memory, configure_low_resource_runtime, lower_worker_priority
import gc


class BatchWorker(QThread):
    sig_batch_progress = pyqtSignal(int, int, str, int, str)  # current, total, filename, pct, msg
    sig_item_completed = pyqtSignal(str, dict)  # image_id, result
    sig_batch_finished = pyqtSignal(int, int)  # success_count, fail_count
    sig_item_failed = pyqtSignal(str, str)  # image_id, error_msg

    def __init__(
        self,
        queue_items: List[Dict[str, Any]],
        config: Dict[str, Any],
        export_dir: str = "",
        root_dir: Optional[str] = None,
        force_retranslate: bool = False,
        retranslate_from_cache: bool = False,
        clear_cache_dirs: bool = True,
        parent=None
    ):
        super().__init__(parent)
        self.queue_items = queue_items
        self.config = config
        self.export_dir = export_dir
        self.root_dir = root_dir
        self.force_retranslate = force_retranslate
        self.retranslate_from_cache = retranslate_from_cache
        self.clear_cache_dirs = clear_cache_dirs
        self._is_cancelled = False
        self._is_paused = False

        if not self.root_dir and self.queue_items:
            valid_roots = list(dict.fromkeys(it.get("root_dir") for it in self.queue_items if it.get("root_dir")))
            if len(valid_roots) == 1:
                self.root_dir = valid_roots[0]
            else:
                valid_paths = [it["path"] for it in self.queue_items if it.get("path")]
                if len(valid_paths) > 1:
                    try:
                        common = os.path.commonpath([os.path.normpath(os.path.abspath(p)) for p in valid_paths])
                        if os.path.isdir(common):
                            self.root_dir = common
                        else:
                            self.root_dir = os.path.dirname(common)
                    except Exception:
                        self.root_dir = None

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def cancel(self):
        """Signals cooperative cancellation."""
        self._is_cancelled = True

    def resolve_export_path(self, item: Dict[str, Any]) -> Optional[str]:
        """Resolves target export destination path preserving relative subfolder structure."""
        if not self.export_dir:
            return None
        img_path = item.get("path", "")
        if not img_path:
            return None
        return MangaExporter.compute_export_path(
            image_path=img_path,
            export_dir=self.export_dir,
            rel_path=item.get("rel_path"),
            root_dir=self.root_dir or item.get("root_dir"),
            compressed=MangaExporter.is_export_compressed(self.config),
        )

    def _export_cached_item(
        self,
        item: Dict[str, Any],
        export_path: str,
        cache_mgr,
        typo_eng: TypographyEngine,
    ) -> int:
        """Exports a single cached page (rendering on-the-fly if needed) and returns block count."""
        import shutil

        img_path = item.get("path", "")
        cache_mgr.flush_path(img_path)
        compressed = MangaExporter.is_export_compressed(self.config)
        target_ext, _ = MangaExporter.resolve_export_format(export_path, compressed=compressed)
        cached_rendered = cache_mgr.resolve_cache_image_path(img_path, "rendered")

        if (
            cached_rendered
            and os.path.splitext(cached_rendered)[1].lower() == target_ext
            and os.path.normcase(os.path.realpath(cached_rendered))
            != os.path.normcase(os.path.realpath(export_path))
        ):
            os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
            shutil.copy2(cached_rendered, export_path)
            meta = cache_mgr.load_page_cache(img_path, load_images=False)
            return len(meta.get("blocks", []))

        has_rendered_disk = cached_rendered is not None
        full_c = cache_mgr.load_page_cache(
            img_path,
            load_images=True,
            load_erased=not has_rendered_disk,
            load_rendered=has_rendered_disk,
        )
        rendered_to_export = full_c.get("rendered_img")
        if rendered_to_export is None:
            base_bg = full_c.get("erased_img")
            if base_bg is None:
                base_bg = cache_mgr.load_page_cache(img_path, load_images=True, load_erased=True, load_rendered=False).get("erased_img")
            has_erased_bg = base_bg is not None
            if base_bg is None:
                base_bg = safe_cv2_imread(img_path)
            if base_bg is not None:
                from app.core.pipeline.utils import (
                    extract_max_ocr_font_size_pct,
                    extract_onomatopoeia_mode,
                    extract_skip_interjections,
                    heal_mislabeled_onomatopoeia_blocks,
                    is_block_ignored_onomatopoeia,
                    partition_render_blocks,
                    prepare_render_base,
                )
                c_blocks = full_c.get("blocks", [])
                eff_cfg = item.get("style") or full_c.get("page_style") or self.config
                onoma_mode = extract_onomatopoeia_mode(eff_cfg)
                skip_interj = extract_skip_interjections(eff_cfg)
                max_font_pct = extract_max_ocr_font_size_pct(self.config)
                bh_bg, bw_bg = base_bg.shape[:2]
                render_blocks, ignored_blocks = partition_render_blocks(
                    c_blocks, onoma_mode, max_font_size_pct=max_font_pct, img_w=bw_bg, img_h=bh_bg,
                    skip_interjections=skip_interj,
                )
                orig_for_restore = safe_cv2_imread(img_path) if (ignored_blocks and has_erased_bg) else None
                render_base = prepare_render_base(base_bg, orig_for_restore, render_blocks, ignored_blocks)
                rendered_to_export = typo_eng.render_translations(render_base, render_blocks, eff_cfg)
                auto_save = self.config.get("auto_save_cache", True) if isinstance(self.config, dict) else getattr(self.config, "auto_save_cache", True)
                if rendered_to_export is not None and auto_save:
                    cache_mgr.save_page_cache(img_path, rendered_img=rendered_to_export)
            del base_bg

        if rendered_to_export is not None:
            compressed = MangaExporter.is_export_compressed(self.config)
            ok = MangaExporter.export_hierarchical_image(
                rendered_to_export,
                export_path,
                source_path=img_path,
                compressed=compressed,
            )
            if ok is False:
                raise RuntimeError(f"导出图像失败: {export_path}")
        blocks_cnt = len(full_c.get("blocks", []))
        del rendered_to_export, full_c
        return blocks_cnt

    def run(self):
        lower_worker_priority()
        configure_low_resource_runtime()

        total = len(self.queue_items)
        if total == 0:
            self.sig_batch_finished.emit(0, 0)
            return

        # Lazy shared engines: only instantiate heavy OCR/Inpaint/LLM engines on first cache miss
        ocr_cfg = self.config.get("ocr", {}) if isinstance(self.config.get("ocr"), dict) else {}
        from app.core.pipeline.utils import normalize_source_lang, is_auto_source_lang, source_lang_to_ocr_lang
        effective_source = self.config.get("source_lang") or ocr_cfg.get("lang") or self.config.get("ocr_lang")
        ocr_lang = source_lang_to_ocr_lang(effective_source)
        is_manual = not is_auto_source_lang(effective_source)

        inp_cfg = self.config.get("inpaint", {}) if isinstance(self.config.get("inpaint"), dict) else {}
        llm_cfg = self.config.get("llm", {}) if isinstance(self.config.get("llm"), dict) else {}
        provider_name = llm_cfg.get("provider", self.config.get("provider", "openai"))
        api_key = llm_cfg.get("api_key", self.config.get("api_key", ""))
        model = llm_cfg.get("model", self.config.get("model", "gpt-4o-mini"))
        endpoint = llm_cfg.get("endpoint", self.config.get("custom_endpoint", ""))
        temperature = float(llm_cfg.get("temperature", self.config.get("temperature", 0.3)))
        timeout = float(llm_cfg.get("timeout_seconds", self.config.get("timeout_seconds", 60.0)))
        max_retries = int(llm_cfg.get("max_retries", self.config.get("max_retries", 3)))
        proxy_url = llm_cfg.get("proxy_url", self.config.get("proxy_url", ""))
        system_prompt = llm_cfg.get("system_prompt", self.config.get("system_prompt", ""))

        source_lang = self.config.get("source_lang", "自动识别")
        target_lang = self.config.get("target_lang", "简体中文")
        typo_eng = TypographyEngine()
        auto_save = self.config.get("auto_save_cache", True) if isinstance(self.config, dict) else getattr(self.config, "auto_save_cache", True)

        _engines: Dict[str, Any] = {"ocr": None, "inpaint": None, "trans": None}

        def _get_ocr_eng():
            if _engines["ocr"] is None:
                from app.core.pipeline.utils import build_ocr_engine_kwargs
                _engines["ocr"] = OCREngine(**build_ocr_engine_kwargs(
                    self.config, lang=ocr_lang, is_manual=is_manual, source_lang=effective_source
                ))
            return _engines["ocr"]

        def _get_inpaint_eng():
            if _engines["inpaint"] is None:
                _engines["inpaint"] = InpaintEngine(
                    mode=inp_cfg.get("engine", self.config.get("inpaint_engine", "auto"))
                )
            return _engines["inpaint"]

        def _get_trans_mgr():
            if _engines["trans"] is None:
                mgr = TranslationManager.get_instance()
                mgr.set_active_provider(
                    provider_name,
                    ProviderConfig(
                        provider_name=provider_name,
                        api_key=api_key,
                        model=model,
                        endpoint=endpoint,
                        temperature=temperature,
                        timeout_seconds=timeout,
                        max_retries=max_retries,
                        proxy_url=proxy_url,
                        system_prompt=system_prompt,
                    ),
                )
                _engines["trans"] = mgr
            return _engines["trans"]

        success_count = 0
        fail_count = 0

        cache_mgr = get_cache_manager()
        cfg_cache_fmt = self.config.get("cache_format") if isinstance(self.config, dict) else getattr(self.config, "cache_format", None)
        if cfg_cache_fmt:
            cache_mgr.set_cache_format(cfg_cache_fmt)

        # When force_retranslate is True, clear software-generated cache before reprocessing
        if self.force_retranslate and self.queue_items:
            self.sig_batch_progress.emit(1, total, "", 0, "正在清理原有缓存...")
            if self.clear_cache_dirs:
                cache_mgr.clear_caches_for_items(self.queue_items)
            else:
                for it in self.queue_items:
                    p = it.get("path") if isinstance(it, dict) else str(it)
                    if p:
                        cache_mgr.clear_cache(p)

        import time
        handled_indices = set()

        # Parallel fast-path for pure cache-hit exports (keeps bounded RAM & avoids ML startup)
        if self.export_dir and not self.force_retranslate and not self.retranslate_from_cache:
            cache_export_tasks = []
            for idx, item in enumerate(self.queue_items):
                img_path = item.get("path", "")
                export_path = self.resolve_export_path(item)
                is_done_status = str(item.get("status", "")).lower() in ("completed", "done")
                is_cache_done = is_done_status or cache_mgr.is_fully_translated(img_path)
                if is_cache_done and export_path and not os.path.exists(export_path):
                    cache_export_tasks.append((idx, item, export_path))

            if len(cache_export_tasks) >= 2:
                import concurrent.futures
                max_workers = min(6, max(2, os.cpu_count() or 2))
                task_iter = iter(cache_export_tasks)
                pending_futs: Dict[Any, Tuple[int, Dict[str, Any], str]] = {}
                completed_export_n = 0

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="AMT-CacheExport"
                ) as pool:
                    def _fill_pool():
                        while len(pending_futs) < max_workers and not self._is_cancelled and not self._is_paused:
                            nxt = next(task_iter, None)
                            if nxt is None:
                                break
                            fut = pool.submit(self._export_cached_item, nxt[1], nxt[2], cache_mgr, typo_eng)
                            pending_futs[fut] = nxt

                    _fill_pool()
                    while pending_futs:
                        while self._is_paused and not self._is_cancelled:
                            time.sleep(0.1)
                        if self._is_cancelled:
                            break
                        done_futs, _ = concurrent.futures.wait(
                            pending_futs.keys(),
                            timeout=0.25,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        for fut in done_futs:
                            idx_t, item_t, export_p_t = pending_futs.pop(fut)
                            handled_indices.add(idx_t)
                            img_id_t = item_t.get("id", str(idx_t))
                            fname_t = os.path.basename(item_t.get("path", ""))
                            completed_export_n += 1
                            try:
                                blocks_cnt = fut.result()
                                self.sig_batch_progress.emit(
                                    completed_export_n, total, fname_t, 100, "已导出(缓存)"
                                )
                                self.sig_item_completed.emit(img_id_t, {
                                    "has_cache": True,
                                    "blocks_count": blocks_cnt,
                                    "export_path": export_p_t,
                                })
                                success_count += 1
                            except Exception as exc:
                                print(f"[-] Batch cache export failed: {fname_t}: {exc}")
                                self.sig_item_failed.emit(img_id_t, str(exc))
                                fail_count += 1
                        _fill_pool()

        from app.core.translation.base import (
            get_recommended_batch_limits,
            is_local_ollama_endpoint,
            unload_local_ollama_model,
        )
        raw_batch_pages = max(1, int(llm_cfg.get("batch_pages", self.config.get("translate_batch_pages", 4))))
        raw_batch_blocks = max(1, int(llm_cfg.get("batch_max_blocks", self.config.get("translate_batch_max_blocks", 20))))
        raw_batch_chars = max(100, int(llm_cfg.get("batch_max_chars", self.config.get("translate_batch_max_chars", 600))))
        llm_endpoint = str(llm_cfg.get("endpoint") or self.config.get("custom_endpoint") or "")
        llm_model = str(llm_cfg.get("model") or self.config.get("model") or "")
        batch_pages, batch_max_blocks, batch_max_chars = get_recommended_batch_limits(
            llm_endpoint, llm_model, source_lang, raw_batch_pages, raw_batch_blocks, raw_batch_chars
        )
        is_local_ollama = is_local_ollama_endpoint(llm_endpoint)
        auto_glossary_enabled = bool(self.config.get("auto_glossary", True))
        auto_glossary_done = False

        def _maybe_unload_local_ollama(force: bool = False) -> None:
            if not is_local_ollama:
                return
            if not force:
                try:
                    import torch
                    if torch.cuda.is_available():
                        free_bytes, _ = torch.cuda.mem_get_info()
                        if free_bytes >= int(2.6 * 1024 * 1024 * 1024):
                            return
                except Exception:
                    return
            unload_local_ollama_model(llm_endpoint)

        from app.core.pipeline.utils import (
            extract_max_ocr_font_size_pct,
            extract_onomatopoeia_mode,
            extract_skip_interjections,
            heal_mislabeled_onomatopoeia_blocks,
            is_block_ignored_interjection,
            is_block_ignored_onomatopoeia,
            is_block_oversized_font,
            partition_render_blocks,
            prepare_render_base,
        )
        max_font_pct = extract_max_ocr_font_size_pct(self.config)

        def _is_fast_cache_done(item_d: Dict[str, Any]) -> bool:
            if self.force_retranslate or self.retranslate_from_cache:
                return False
            img_p = item_d.get("path", "")
            is_done_st = str(item_d.get("status", "")).lower() in ("completed", "done")
            return is_done_st or cache_mgr.is_fully_translated(img_p)

        def _active_stats(blks: List[Any], mode: str, skip_interj: bool = True) -> Tuple[int, int]:
            cnt = 0
            chars = 0
            for b in (blks or []):
                txt = (getattr(b, "original_text", "") if hasattr(b, "original_text") else b.get("original_text", "")) or ""
                txt = txt.strip()
                if txt and not is_block_ignored_onomatopoeia(b, mode) and not is_block_ignored_interjection(b, skip_interj):
                    cnt += 1
                    chars += len(txt)
            return cnt, chars

        def _prepare_page_for_translation(idx_p: int, item_p: Dict[str, Any]) -> Dict[str, Any]:
            img_id_p = item_p.get("id", str(idx_p))
            img_path_p = item_p.get("path", "")
            filename_p = os.path.basename(img_path_p)
            export_path_p = self.resolve_export_path(item_p)

            self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 10, "正在读取图像...")
            orig_img = safe_cv2_imread(img_path_p)
            if orig_img is None:
                raise RuntimeError("无法解码图像文件")

            cache_st = {"blocks": False, "erased": False, "rendered": False} if self.force_retranslate else cache_mgr.has_cache(img_path_p)

            reuse_ocr = False
            cached_style = None
            cached_blks = []
            if cache_st["blocks"]:
                cached_page_data = cache_mgr.load_page_cache(img_path_p, load_images=False)
                cached_blks = cached_page_data["blocks"]
                cached_style = cached_page_data.get("page_style")
                if self.retranslate_from_cache or is_auto_source_lang(effective_source):
                    reuse_ocr = True
                else:
                    norm_src = normalize_source_lang(effective_source)
                    sample_text = " ".join(
                        str(b.get("original_text", "")) if isinstance(b, dict) else str(getattr(b, "original_text", ""))
                        for b in cached_blks[:5]
                    )
                    has_kana = any('\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff' for c in sample_text)
                    has_hangul = any('\uac00' <= c <= '\ud7af' or '\u1100' <= c <= '\u11ff' for c in sample_text)
                    if norm_src == "en" and (has_kana or has_hangul):
                        reuse_ocr = False
                    elif norm_src == "ko" and has_kana and not has_hangul:
                        reuse_ocr = False
                    elif norm_src == "ja" and has_hangul and not has_kana:
                        reuse_ocr = False
                    else:
                        reuse_ocr = True

            eff_cfg = item_p.get("style") or cached_style or self.config
            onoma_m = extract_onomatopoeia_mode(eff_cfg)
            skip_interj = extract_skip_interjections(eff_cfg)
            prev_ign = [
                is_block_ignored_onomatopoeia(b, onoma_m) or is_block_ignored_interjection(b, skip_interj)
                for b in cached_blks
            ] if reuse_ocr and cached_blks else []

            if reuse_ocr:
                self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 25, "正在读取已识别文本缓存...")
                blks = heal_mislabeled_onomatopoeia_blocks(cached_blks)
                if max_font_pct > 0.0 and orig_img is not None:
                    h_o, w_o = orig_img.shape[:2]
                    blks = [b for b in blks if not is_block_oversized_font(b, max_font_pct, img_w=w_o, img_h=h_o)]
                refresh_blocks_text_colors(orig_img, blks)
            else:
                self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 30, "正在识别文字...")
                blks = _get_ocr_eng().detect_and_recognize(orig_img)
                if auto_save:
                    cache_mgr.save_page_cache(img_path_p, blocks=blks)
                cleanup_gpu_memory(trim_ram=False)

            if self.force_retranslate or self.retranslate_from_cache:
                for b in blks:
                    if isinstance(b, dict):
                        b["translated_text"] = ""
                    elif hasattr(b, "translated_text"):
                        b.translated_text = ""
                heal_mislabeled_onomatopoeia_blocks(blks)
                needs_tr = any(
                    bool((getattr(b, "original_text", "") if hasattr(b, "original_text") else b.get("original_text", "")).strip())
                    and not is_block_ignored_onomatopoeia(b, onoma_m)
                    and not is_block_ignored_interjection(b, skip_interj)
                    for b in blks
                ) if blks else False
            else:
                needs_tr = any(
                    bool((getattr(b, "original_text", "") if hasattr(b, "original_text") else b.get("original_text", "")).strip())
                    and not (getattr(b, "translated_text", "") if hasattr(b, "translated_text") else b.get("translated_text", ""))
                    and not is_block_ignored_onomatopoeia(b, onoma_m)
                    and not is_block_ignored_interjection(b, skip_interj)
                    for b in blks
                ) if blks else False

            act_cnt, act_chars = _active_stats(blks, onoma_m, skip_interj) if needs_tr else (0, 0)
            return {
                "idx": idx_p,
                "item": item_p,
                "img_id": img_id_p,
                "img_path": img_path_p,
                "filename": filename_p,
                "export_path": export_path_p,
                "orig_img": orig_img,
                "cache_status": cache_st,
                "eff_render_cfg": eff_cfg,
                "onoma_mode": onoma_m,
                "skip_interj": skip_interj,
                "prev_ignored": prev_ign,
                "blocks": blks,
                "needs_translation": needs_tr,
                "active_count": act_cnt,
                "active_chars": act_chars,
                "failed": False,
            }

        def _finish_page_render_export(entry: Dict[str, Any]):
            nonlocal success_count, fail_count
            idx_p = entry["idx"]
            img_id_p = entry["img_id"]
            img_path_p = entry["img_path"]
            filename_p = entry["filename"]
            export_path_p = entry["export_path"]
            orig_img = entry.pop("orig_img", None)
            erased_img = None
            translated_img = None

            try:
                blks = entry["blocks"]
                onoma_m = entry["onoma_mode"]
                skip_interj = entry.get("skip_interj", True)
                prev_ign = entry["prev_ignored"]
                cache_st = entry["cache_status"]
                eff_cfg = entry["eff_render_cfg"]

                newly_activated = bool(prev_ign) and len(prev_ign) == len(blks) and any(
                    was_ign and not (is_block_ignored_onomatopoeia(b, onoma_m) or is_block_ignored_interjection(b, skip_interj))
                    for was_ign, b in zip(prev_ign, blks)
                )

                erased_already_saved = False
                if cache_st["erased"] and not newly_activated:
                    self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 70, "正在载入已消除底图缓存...")
                    erased_already_saved = True
                    erased_img = cache_mgr.load_page_cache(img_path_p, load_images=True, load_rendered=False)["erased_img"]
                else:
                    if orig_img is None:
                        orig_img = safe_cv2_imread(img_path_p)
                        if orig_img is None:
                            raise RuntimeError("无法解码图像文件")
                    self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 75, "正在消除背景...")
                    erased_img = _get_inpaint_eng().inpaint(
                        orig_img, blks,
                        bubble_dilation=self.config.get("bubble_dilation", 3),
                        onomatopoeia_dilation=self.config.get("onomatopoeia_dilation", 6),
                        feather_radius=self.config.get("feather_radius", 4),
                        onomatopoeia_mode=onoma_m,
                        max_font_size_pct=extract_max_ocr_font_size_pct(self.config),
                        skip_interjections=skip_interj,
                    )
                    if auto_save:
                        cache_mgr.save_page_cache(img_path_p, erased_img=erased_img, blocks=blks)
                    erased_already_saved = True

                cleanup_gpu_memory(trim_ram=False)

                self.sig_batch_progress.emit(
                    idx_p + 1, total, filename_p, 90,
                    "正在生成排版并写入缓存..." if not export_path_p else "正在生成排版并导出..."
                )
                base_bg = erased_img if erased_img is not None else orig_img
                if base_bg is None:
                    base_bg = safe_cv2_imread(img_path_p)
                bh_bg, bw_bg = base_bg.shape[:2] if base_bg is not None else (0, 0)
                render_blocks, ignored_blocks = partition_render_blocks(
                    blks, onoma_m,
                    max_font_size_pct=extract_max_ocr_font_size_pct(self.config),
                    img_w=bw_bg, img_h=bh_bg,
                    skip_interjections=skip_interj,
                )
                if ignored_blocks and orig_img is None:
                    orig_img = safe_cv2_imread(img_path_p)
                render_base = prepare_render_base(base_bg, orig_img, render_blocks, ignored_blocks)
                if erased_img is not None:
                    orig_img = None
                translated_img = typo_eng.render_translations(render_base, render_blocks, eff_cfg)
                del base_bg, render_base

                if export_path_p and translated_img is not None:
                    compressed = MangaExporter.is_export_compressed(self.config)
                    ok = MangaExporter.export_hierarchical_image(
                        translated_img,
                        export_path_p,
                        source_path=img_path_p,
                        compressed=compressed
                    )
                    if ok is False:
                        raise RuntimeError(f"导出图像失败: {export_path_p}")

                if auto_save:
                    cache_mgr.save_page_cache(
                        img_path_p,
                        erased_img=None if erased_already_saved else erased_img,
                        blocks=blks,
                        rendered_img=translated_img
                    )

                self.sig_batch_progress.emit(idx_p + 1, total, filename_p, 100, "完成并已存盘")
                self.sig_item_completed.emit(img_id_p, {
                    "has_cache": True,
                    "blocks_count": len(blks),
                    "export_path": export_path_p
                })
                success_count += 1
            except Exception as e:
                print(f"[-] Batch item failed: {filename_p}: {e}")
                self.sig_item_failed.emit(img_id_p, str(e))
                fail_count += 1
            finally:
                orig_img = None
                erased_img = None
                translated_img = None
                try:
                    cleanup_gpu_memory(trim_ram=True)
                except Exception:
                    pass
                QThread.msleep(15)

        cursor = 0
        while cursor < total:
            if cursor in handled_indices:
                cursor += 1
                continue

            while self._is_paused and not self._is_cancelled:
                time.sleep(0.1)
            if self._is_cancelled:
                break

            item = self.queue_items[cursor]
            img_id = item.get("id", str(cursor))
            img_path = item.get("path", "")
            filename = os.path.basename(img_path)

            # 1. Fast skip / single-item cache export for already completed pages
            if _is_fast_cache_done(item):
                try:
                    export_path = self.resolve_export_path(item)
                    need_export_file = bool(export_path and not os.path.exists(export_path))
                    if not need_export_file:
                        self.sig_batch_progress.emit(cursor + 1, total, filename, 100, "已跳过(已完成)")
                        self.sig_item_completed.emit(img_id, {
                            "has_cache": True,
                            "skipped": True,
                            "blocks_count": len(item.get("blocks") or []),
                            "export_path": export_path
                        })
                        success_count += 1
                    else:
                        self.sig_batch_progress.emit(cursor + 1, total, filename, 90, "正在从缓存导出页面...")
                        blocks_cnt = self._export_cached_item(item, export_path, cache_mgr, typo_eng)
                        cleanup_gpu_memory(trim_ram=False)
                        self.sig_batch_progress.emit(cursor + 1, total, filename, 100, "已导出(缓存)")
                        self.sig_item_completed.emit(img_id, {
                            "has_cache": True,
                            "blocks_count": blocks_cnt,
                            "export_path": export_path
                        })
                        success_count += 1
                except Exception as e:
                    print(f"[-] Batch item failed: {filename}: {e}")
                    self.sig_item_failed.emit(img_id, str(e))
                    fail_count += 1
                cursor += 1
                continue

            # 2. Phase A: Collect a bounded window of consecutive pending pages (1..batch_pages)
            # Peak RAM holds at most 1 decoded image: release earlier page's orig_img before loading next.
            window: List[Dict[str, Any]] = []
            win_trans_pages = 0
            win_trans_blocks = 0
            win_trans_chars = 0

            while cursor < total and len(window) < batch_pages:
                if cursor in handled_indices:
                    cursor += 1
                    continue
                if self._is_cancelled or (self._is_paused and window):
                    break
                while self._is_paused and not self._is_cancelled:
                    time.sleep(0.1)
                if self._is_cancelled:
                    break

                cur_item = self.queue_items[cursor]
                if window and _is_fast_cache_done(cur_item):
                    break

                # Release previous window entry's image before decoding the next page (strict 1-image RAM cap)
                if window and window[-1].get("orig_img") is not None:
                    window[-1]["orig_img"] = None

                cur_idx = cursor
                cursor += 1
                try:
                    entry = _prepare_page_for_translation(cur_idx, cur_item)
                except Exception as e:
                    cur_fname = os.path.basename(cur_item.get("path", ""))
                    print(f"[-] Batch item failed: {cur_fname}: {e}")
                    self.sig_item_failed.emit(cur_item.get("id", str(cur_idx)), str(e))
                    fail_count += 1
                    cleanup_gpu_memory(trim_ram=True)
                    continue

                window.append(entry)
                if entry["needs_translation"]:
                    win_trans_pages += 1
                    win_trans_blocks += entry["active_count"]
                    win_trans_chars += entry["active_chars"]
                    if win_trans_blocks >= batch_max_blocks or win_trans_chars >= batch_max_chars:
                        break
                    # If single-page batching requested, stop immediately
                    if batch_pages <= 1:
                        break

            if not window:
                continue

            # 3. Phase B: Multi-page batched LLM translation (falls back cleanly to per-page when needed)
            trans_entries = [e for e in window if e["needs_translation"]]
            if trans_entries and not self._is_cancelled:
                mgr = _get_trans_mgr()
                if auto_glossary_enabled and not auto_glossary_done and total >= 3:
                    auto_glossary_done = True
                    try:
                        scan_pages = [e["blocks"] for e in trans_entries if e.get("blocks")]
                        # Also pull any already-cached OCR blocks across the chapter for fuller name frequency
                        for q_item in self.queue_items:
                            qp = q_item.get("path", "")
                            if qp and qp not in {e["img_path"] for e in trans_entries}:
                                c_blks = cache_mgr.load_page_cache(qp, load_images=False).get("blocks")
                                if c_blks:
                                    scan_pages.append(c_blks)
                        if len(scan_pages) >= 2 and hasattr(mgr, "extract_auto_glossary"):
                            mgr.extract_auto_glossary(
                                scan_pages, source_lang=source_lang, target_lang=target_lang
                            )
                    except Exception:
                        pass
                can_batch_pages = (
                    batch_pages > 1
                    and len(trans_entries) > 1
                    and bool(getattr(type(mgr), "SUPPORTS_PAGE_BATCHING", False))
                )
                if can_batch_pages:
                    # Group contiguous pages sharing the same onomatopoeia & interjection skip mode
                    mode_groups: List[List[Dict[str, Any]]] = []
                    for ent in trans_entries:
                        if (
                            not mode_groups
                            or mode_groups[-1][0]["onoma_mode"] != ent["onoma_mode"]
                            or mode_groups[-1][0]["skip_interj"] != ent["skip_interj"]
                        ):
                            mode_groups.append([ent])
                        else:
                            mode_groups[-1].append(ent)

                    for sub in mode_groups:
                        if self._is_cancelled:
                            break
                        if len(sub) > 1:
                            first_e = sub[0]
                            self.sig_batch_progress.emit(
                                first_e["idx"] + 1, total, first_e["filename"], 50,
                                f"正在多页合并翻译 ({len(sub)} 页)..."
                            )
                            try:
                                res_pages = mgr.translate_pages(
                                    pages_blocks=[e["blocks"] for e in sub],
                                    source_lang=source_lang,
                                    target_lang=target_lang,
                                    onomatopoeia_mode=first_e["onoma_mode"],
                                    max_blocks_per_batch=batch_max_blocks,
                                    max_pages_per_batch=batch_pages,
                                    max_chars_per_batch=batch_max_chars,
                                    skip_interjections=first_e["skip_interj"],
                                )
                                for ent, translated_blks in zip(sub, res_pages):
                                    ent["blocks"] = translated_blks
                                    if auto_save:
                                        cache_mgr.save_page_cache(ent["img_path"], blocks=translated_blks)
                                continue
                            except Exception as batch_err:
                                print(f"[-] Multi-page batch translation failed, isolating per-page: {batch_err}")
                        # Single entry or per-page isolation fallback
                        for ent in sub:
                            if self._is_cancelled:
                                break
                            self.sig_batch_progress.emit(ent["idx"] + 1, total, ent["filename"], 50, "正在大模型翻译...")
                            try:
                                ent["blocks"] = mgr.translate(
                                    blocks=ent["blocks"],
                                    mode="text",
                                    source_lang=source_lang,
                                    target_lang=target_lang,
                                    onomatopoeia_mode=ent["onoma_mode"],
                                    skip_interjections=ent["skip_interj"],
                                )
                                if auto_save:
                                    cache_mgr.save_page_cache(ent["img_path"], blocks=ent["blocks"])
                            except Exception as e:
                                print(f"[-] Batch item failed: {ent['filename']}: {e}")
                                self.sig_item_failed.emit(ent["img_id"], str(e))
                                fail_count += 1
                                ent["failed"] = True
                                ent["orig_img"] = None
                else:
                    for ent in trans_entries:
                        if self._is_cancelled:
                            break
                        self.sig_batch_progress.emit(ent["idx"] + 1, total, ent["filename"], 50, "正在大模型翻译...")
                        try:
                            ent["blocks"] = mgr.translate(
                                blocks=ent["blocks"],
                                mode="text",
                                source_lang=source_lang,
                                target_lang=target_lang,
                                onomatopoeia_mode=ent["onoma_mode"],
                                skip_interjections=ent["skip_interj"],
                            )
                            if auto_save:
                                cache_mgr.save_page_cache(ent["img_path"], blocks=ent["blocks"])
                        except Exception as e:
                            print(f"[-] Batch item failed: {ent['filename']}: {e}")
                            self.sig_item_failed.emit(ent["img_id"], str(e))
                            fail_count += 1
                            ent["failed"] = True
                            ent["orig_img"] = None

            # 4. Phase C: Per-page Inpaint, Render, Export & Memory Reclamation
            if is_local_ollama and any(
                not e.get("failed") and not e["cache_status"].get("erased") for e in window
            ):
                _maybe_unload_local_ollama(force=False)
            for ent in window:
                if self._is_cancelled:
                    ent["orig_img"] = None
                    break
                while self._is_paused and not self._is_cancelled:
                    time.sleep(0.1)
                if self._is_cancelled:
                    ent["orig_img"] = None
                    break
                if ent.get("failed"):
                    continue
                _finish_page_render_export(ent)

        _maybe_unload_local_ollama(force=True)
        try:
            cleanup_gpu_memory(trim_ram=True)
        except Exception:
            pass
        self.sig_batch_finished.emit(success_count, fail_count)
