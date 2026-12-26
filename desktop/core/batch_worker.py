import os
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from typing import List, Dict, Any, Optional

from .ocr_engine import OCREngine
from .inpaint_engine import InpaintEngine
from .translation_engine import TranslationEngine
from .typography_engine import TypographyEngine
from app.core.pipeline.exporter import MangaExporter
from app.core.hardware import cleanup_gpu_memory, lower_worker_priority

class BatchWorker(QThread):
    sig_batch_progress = pyqtSignal(int, int, str, int, str) # current, total, filename, pct, msg
    sig_item_completed = pyqtSignal(str, dict) # image_id, result
    sig_batch_finished = pyqtSignal(int, int) # success_count, fail_count
    sig_item_failed = pyqtSignal(str, str) # image_id, error_msg

    def __init__(
        self,
        queue_items: List[Dict[str, Any]],
        config: Dict[str, Any],
        export_dir: str = "",
        root_dir: Optional[str] = None,
        force_retranslate: bool = False,
        parent=None
    ):
        super().__init__(parent)
        self.queue_items = queue_items
        self.config = config
        self.export_dir = export_dir
        self.root_dir = root_dir
        self.force_retranslate = force_retranslate
        self._is_cancelled = False

        if not self.root_dir and self.queue_items:
            valid_roots = list(dict.fromkeys(it.get("root_dir") for it in self.queue_items if it.get("root_dir")))
            if len(valid_roots) == 1:
                self.root_dir = valid_roots[0]
            elif len(valid_roots) > 1:
                try:
                    self.root_dir = os.path.commonpath(valid_roots)
                except Exception:
                    self.root_dir = None

    def cancel(self):
        self._is_cancelled = True

    def resolve_export_path(self, item: Dict[str, Any]) -> Optional[str]:
        """Resolves target export destination path preserving relative subfolder structure."""
        if not self.export_dir:
            return None
        img_path = item.get("path", "")
        if not img_path:
            return None
        filename = os.path.basename(img_path)
        compressed = MangaExporter.is_export_compressed(self.config)
        if item.get("rel_path") or item.get("root_dir") or self.root_dir:
            try:
                return MangaExporter.compute_export_path(
                    image_path=img_path,
                    export_dir=self.export_dir,
                    rel_path=item.get("rel_path"),
                    root_dir=item.get("root_dir") or self.root_dir,
                    compressed=compressed,
                )
            except Exception:
                pass
        name_without_ext = os.path.splitext(filename)[0]
        ext = ".webp" if compressed else ".png"
        return os.path.join(self.export_dir, f"{name_without_ext}_translated{ext}")

    def run(self):
        lower_worker_priority()

        total = len(self.queue_items)
        success_count = 0
        fail_count = 0

        # Shared engines for batch reuse
        from app.core.pipeline.utils import source_lang_to_ocr_lang, is_auto_source_lang
        effective_source = self.config.get("source_lang") or self.config.get("ocr_lang", "japan")
        ocr_lang = source_lang_to_ocr_lang(effective_source)
        is_manual = not is_auto_source_lang(effective_source)
        ocr_eng = OCREngine(
            engine_type=self.config.get("ocr_engine", "paddle"),
            use_gpu=self.config.get("use_gpu", True),
            lang=ocr_lang,
            enable_ensemble_detection=self.config.get("ocr_ensemble_detection", False),
            enable_ensemble_recognition=self.config.get("ocr_ensemble_recognition", False),
            is_manual=is_manual,
            source_lang=effective_source
        )
        inpaint_eng = InpaintEngine(mode=self.config.get("inpaint_engine", "auto"))
        trans_eng = TranslationEngine(
            provider=self.config.get("provider", "deepseek"),
            api_key=self.config.get("api_key", ""),
            model=self.config.get("model", "deepseek-chat"),
            custom_endpoint=self.config.get("custom_endpoint", ""),
            target_lang=self.config.get("target_lang", "简体中文"),
            source_lang=self.config.get("source_lang", "自动识别"),
            temperature=self.config.get("temperature", 0.3),
            system_prompt=self.config.get("system_prompt", "")
        )
        typo_eng = TypographyEngine()

        for idx, item in enumerate(self.queue_items):
            if self._is_cancelled:
                break

            img_id = item["id"]
            img_path = item["path"]
            filename = os.path.basename(img_path)
            original_img = None
            erased_img = None
            translated_img = None

            try:
                self.sig_batch_progress.emit(idx + 1, total, filename, 10, "正在读取图像...")

                stream = open(img_path, "rb")
                bytes_data = bytearray(stream.read())
                stream.close()
                nparr = np.asarray(bytes_data, dtype=np.uint8)
                original_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                del bytes_data, nparr

                if original_img is None:
                    raise RuntimeError("无法解码图像文件")

                from app.core.pipeline.utils import (
                    extract_onomatopoeia_mode,
                    extract_skip_interjections,
                    partition_render_blocks,
                    prepare_render_base,
                )
                onoma_mode = extract_onomatopoeia_mode(self.config)
                skip_interj = extract_skip_interjections(self.config)

                # OCR
                self.sig_batch_progress.emit(idx + 1, total, filename, 30, "正在识别文字...")
                blocks = ocr_eng.detect_and_recognize(original_img)
                ocr_text_mask = getattr(ocr_eng, "last_text_mask", None)
                cleanup_gpu_memory(trim_ram=False)

                # Translate before Inpaint so LLM-classified onomatopoeia stays un-erased when ignored
                self.sig_batch_progress.emit(idx + 1, total, filename, 55, "正在大模型翻译...")
                blocks = trans_eng.translate_blocks(
                    blocks, onomatopoeia_mode=onoma_mode, skip_interjections=skip_interj
                )

                # Inpaint
                self.sig_batch_progress.emit(idx + 1, total, filename, 75, "正在消除背景...")
                erased_img = inpaint_eng.inpaint(
                    original_img, blocks,
                    bubble_dilation=self.config.get("bubble_dilation", 3),
                    onomatopoeia_dilation=self.config.get("onomatopoeia_dilation", 6),
                    feather_radius=self.config.get("feather_radius", 4),
                    onomatopoeia_mode=onoma_mode,
                    skip_interjections=skip_interj,
                    text_mask=ocr_text_mask,
                )
                cleanup_gpu_memory(trim_ram=True)

                # Render
                self.sig_batch_progress.emit(idx + 1, total, filename, 90, "正在生成排版...")
                base_bg = erased_img if erased_img is not None else original_img
                render_blocks, ignored_blocks = partition_render_blocks(
                    blocks, onoma_mode, skip_interjections=skip_interj
                )
                render_base = prepare_render_base(base_bg, original_img, render_blocks, ignored_blocks)
                translated_img = typo_eng.render_translations(render_base, render_blocks, self.config)
                original_img = None
                del base_bg, render_base

                # Auto save if export_dir specified
                export_path = self.resolve_export_path(item)
                if export_path:
                    compressed = MangaExporter.is_export_compressed(self.config)
                    MangaExporter.export_hierarchical_image(
                        translated_img,
                        export_path,
                        source_path=img_path,
                        compressed=compressed
                    )

                self.sig_batch_progress.emit(idx + 1, total, filename, 100, "完成")
                self.sig_item_completed.emit(img_id, {
                    "blocks": blocks,
                    "export_path": export_path
                })
                success_count += 1

            except Exception as e:
                print(f"[-] Batch item failed: {filename}: {e}")
                self.sig_item_failed.emit(img_id, str(e))
                fail_count += 1
            finally:
                original_img = None
                erased_img = None
                translated_img = None
                try:
                    cleanup_gpu_memory(trim_ram=True)
                except Exception:
                    pass
                QThread.msleep(15)

        try:
            cleanup_gpu_memory(trim_ram=True)
        except Exception:
            pass
        self.sig_batch_finished.emit(success_count, fail_count)
