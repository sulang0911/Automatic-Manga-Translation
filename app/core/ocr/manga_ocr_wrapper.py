"""
app/core/ocr/manga_ocr_wrapper.py
High-precision Japanese manga OCR recognizer backed by muscgab/manga-ocr-base-CPT-flex.
Handles automatic ModelScope download/caching, per-page GPU batching, slanted crop upright
rotation, dense multi-line horizontal splitting, and strict fail-fast loading (no fallback
to legacy kha-white/manga-ocr-base).
"""
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Union, List, Tuple
import numpy as np
from PIL import Image
try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)

DEFAULT_CPT_FLEX_MODEL_ID = "muscgab/manga-ocr-base-CPT-flex"
DEFAULT_CPT_FLEX_CACHE_DIR = Path.home() / ".cache" / "manga-ocr" / "manga-ocr-base-CPT-flex"
_REQUIRED_CPT_FILES = ("model.safetensors", "config.json", "nar_vocabulary_6817.json")

# Global singleton instance
_GLOBAL_MANGA_OCR_INSTANCE = None


def get_manga_ocr(force_cpu: bool = False):
    """
    Returns a shared MangaOCRRecognizer instance.
    """
    global _GLOBAL_MANGA_OCR_INSTANCE
    if _GLOBAL_MANGA_OCR_INSTANCE is None:
        _GLOBAL_MANGA_OCR_INSTANCE = MangaOCRRecognizer(force_cpu=force_cpu)
    return _GLOBAL_MANGA_OCR_INSTANCE


class MangaOCRRecognizer:
    """
    Wrapper around muscgab/manga-ocr-base-CPT-flex (via manga-ocr-cpt) with:
    - Automatic ModelScope download and local caching
    - Single-pass per-page GPU batch inference via recognize_crops()
    - Automatic upright rotation for slanted dialogue crops
    - Strict fail-fast behavior (raises directly if CPT-flex or weights are unavailable)
    """

    supports_batch_crops: bool = True

    def __init__(
        self,
        force_cpu: bool = False,
        pretrained_path: str = DEFAULT_CPT_FLEX_MODEL_ID,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        self.force_cpu = force_cpu
        self.pretrained_path = pretrained_path or DEFAULT_CPT_FLEX_MODEL_ID
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._mocr = None
        self._supports_batch = False
        self._load_error = None

    @classmethod
    def is_available(cls) -> bool:
        """Checks whether manga_ocr_cpt library is installed and importable."""
        try:
            import manga_ocr_cpt  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def _has_required_files(cls, directory: Path) -> bool:
        return directory.is_dir() and all((directory / fname).is_file() for fname in _REQUIRED_CPT_FILES)

    def _resolve_model_dir(self) -> Path:
        """
        Resolves the local CPT-flex model directory, automatically downloading from
        ModelScope into the local cache if missing. Raises RuntimeError on failure.
        """
        raw_path = str(self.pretrained_path).strip()
        local_candidate = Path(raw_path)
        if local_candidate.exists():
            if self._has_required_files(local_candidate):
                return local_candidate
            raise RuntimeError(
                f"本地 manga-ocr-base-CPT-flex 目录缺少必要文件 {_REQUIRED_CPT_FILES}: {local_candidate}"
            )

        if self.cache_dir is not None:
            target_dir = self.cache_dir
        elif raw_path in (DEFAULT_CPT_FLEX_MODEL_ID, "flex"):
            target_dir = DEFAULT_CPT_FLEX_CACHE_DIR
        else:
            target_dir = Path.home() / ".cache" / "manga-ocr" / Path(raw_path).name

        if self._has_required_files(target_dir):
            return target_dir

        repo_id = DEFAULT_CPT_FLEX_MODEL_ID if raw_path == "flex" else raw_path
        try:
            from modelscope import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                f"缺少 modelscope，无法从 ModelScope 自动下载 {repo_id}；"
                f"请先安装 modelscope，或手动将权重放置到 {target_dir}"
            ) from exc

        logger.info(f"Downloading '{repo_id}' from ModelScope to '{target_dir}'...")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(repo_id, local_dir=str(target_dir))
        except Exception as exc:
            raise RuntimeError(
                f"从 ModelScope 自动下载 {repo_id} 失败: {exc}"
            ) from exc

        if not self._has_required_files(target_dir):
            raise RuntimeError(
                f"ModelScope 下载 {repo_id} 后目录仍缺少必要文件 {_REQUIRED_CPT_FILES}: {target_dir}"
            )
        return target_dir

    def _ensure_loaded(self):
        if self._mocr is not None:
            return
        if self._load_error is not None:
            raise RuntimeError(f"Manga-OCR (CPT-flex) previously failed to load: {self._load_error}")

        try:
            try:
                from manga_ocr_cpt import MangaOcrCPT
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 manga-ocr-cpt，无法加载默认日文 OCR (manga-ocr-base-CPT-flex)。"
                    "请执行: pip install --no-deps git+https://github.com/muscgab/manga-ocr-CPT"
                ) from exc

            model_dir = self._resolve_model_dir()
            device = "cpu" if self.force_cpu else None
            logger.info(
                f"Loading Manga-OCR CPT-flex from '{model_dir}' (force_cpu={self.force_cpu})..."
            )
            self._mocr = MangaOcrCPT(str(model_dir), device=device)
            self._supports_batch = True
            logger.info("Manga-OCR CPT-flex loaded successfully.")
        except Exception as e:
            self._load_error = str(e)
            logger.error(f"Failed to initialize Manga-OCR CPT-flex: {e}", exc_info=True)
            raise

    @staticmethod
    def _prepare_pil_crop(crop: Union[np.ndarray, Image.Image], angle: float = 0.0) -> Optional[Image.Image]:
        """Converts BGR numpy array / PIL image to RGB PIL Image and levels slanted crops."""
        if crop is None:
            return None

        if isinstance(crop, np.ndarray):
            if crop.size == 0:
                return None
            if crop.ndim == 2:
                pil_img = Image.fromarray(crop).convert("RGB")
            elif crop.ndim == 3:
                if crop.shape[2] == 3:
                    rgb = np.ascontiguousarray(crop[:, :, ::-1])
                    pil_img = Image.fromarray(rgb)
                elif crop.shape[2] == 4:
                    rgba = np.ascontiguousarray(crop[:, :, [2, 1, 0, 3]])
                    pil_img = Image.fromarray(rgba).convert("RGB")
                else:
                    pil_img = Image.fromarray(crop).convert("RGB")
            else:
                return None
        elif isinstance(crop, Image.Image):
            pil_img = crop.convert("RGB")
        else:
            return None

        if pil_img.width < 4 or pil_img.height < 4:
            return None

        # Rotate upright if slanted (OpenCV positive CW-downward angle needs CCW +angle to level)
        if abs(angle) >= 15.0:
            pil_img = pil_img.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255)
            )
        return pil_img

    def _run_model_batch(self, images: List[Image.Image]) -> List[str]:
        if not images:
            return []
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            if self._supports_batch:
                raw_outputs = self._mocr(images)
                if isinstance(raw_outputs, str):
                    raw_outputs = [raw_outputs]
                return [self._clean_text(t) for t in raw_outputs]
            return [self._clean_text(self._mocr(img)) for img in images]

    def recognize_crop(self, crop: Union[np.ndarray, Image.Image], angle: float = 0.0) -> str:
        """
        Recognizes Japanese text within an image crop.

        Args:
            crop: BGR/RGB numpy array or PIL Image.
            angle: Text orientation angle in degrees. If |angle| >= 15.0, rotates the crop
                   upright before recognition to ensure the ViT encoder sees canonical text.

        Returns:
            Recognized Japanese text string.
        """
        pil_img = self._prepare_pil_crop(crop, angle=angle)
        if pil_img is None:
            return ""

        self._ensure_loaded()
        try:
            line_crops = self._split_dense_horizontal_lines(pil_img)
            if line_crops:
                parts = self._run_model_batch(line_crops)
                return "\n".join(p for p in parts if p)
            return self._run_model_batch([pil_img])[0]
        except Exception as e:
            logger.warning(f"Manga-OCR crop inference error: {e}")
            return ""
        finally:
            del pil_img

    @staticmethod
    def _split_dense_horizontal_lines(pil_img: Image.Image) -> Optional[List[Image.Image]]:
        """
        Splits dense multi-line horizontal Japanese blocks (e.g. 4+ line afterwords or colophons)
        into individual padded line crops via horizontal ink projection before Manga-OCR inference.
        Returns None for normal bubbles (vertical, <=3 lines, or non-uniform textured backgrounds).
        """
        w, h = pil_img.size
        if w < 220 or h < 90 or w < h * 1.15:
            return None
        try:
            gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
            bg_val = float(np.percentile(gray, 85))
            if bg_val < 185.0:
                return None
            # Dark ink mask relative to bright background
            ink = gray < min(180.0, bg_val - 45.0)
            row_ink = ink.mean(axis=1)
            active = row_ink >= 0.008

            bands: List[Tuple[int, int]] = []
            in_band = False
            start = 0
            for y, flag in enumerate(active):
                if flag and not in_band:
                    start = y
                    in_band = True
                elif not flag and in_band:
                    if y - start >= 6:
                        bands.append((start, y))
                    in_band = False
            if in_band and (h - start) >= 6:
                bands.append((start, h))

            # Merge tiny vertical gaps (<= 3px) belonging to split kana/dakuten strokes
            merged: List[Tuple[int, int]] = []
            for y0, y1 in bands:
                if merged and (y0 - merged[-1][1]) <= 3:
                    merged[-1] = (merged[-1][0], y1)
                else:
                    merged.append((y0, y1))

            # Filter out tiny 1-line noise specks
            valid = [(y0, y1) for y0, y1 in merged if (y1 - y0) >= 8 and (y1 - y0) <= int(h * 0.35)]
            if len(valid) < 4:
                return None

            # Verify line heights look reasonably consistent (printed paragraph lines, not random artwork)
            heights = [y1 - y0 for y0, y1 in valid]
            med_h = float(np.median(heights))
            if med_h < 8.0 or max(heights) > med_h * 3.2:
                return None

            pad_y = max(4, int(round(med_h * 0.25)))
            pad_x = max(8, int(round(med_h * 0.40)))
            out_crops: List[Image.Image] = []
            for y0, y1 in valid:
                cy0 = max(0, y0 - pad_y)
                cy1 = min(h, y1 + pad_y)
                sub = pil_img.crop((0, cy0, w, cy1))
                # Pad with bright background so Manga-OCR sees clean line margins
                padded = Image.new("RGB", (sub.width + 2 * pad_x, sub.height + 2 * pad_y), (255, 255, 255))
                padded.paste(sub, (pad_x, pad_y))
                out_crops.append(padded)
            return out_crops
        except Exception:
            return None

    def recognize_crops(self, crops_with_angles: List[Tuple[Union[np.ndarray, Image.Image], float]]) -> List[str]:
        """
        Batch-recognizes all crops of a manga page in a single CPT-flex forward pass.
        """
        if not crops_with_angles:
            return []

        results = [""] * len(crops_with_angles)
        batch_imgs: List[Image.Image] = []
        slot_ranges: List[Tuple[int, int, int]] = []

        for idx, (crop, angle) in enumerate(crops_with_angles):
            pil_img = self._prepare_pil_crop(crop, angle=angle)
            if pil_img is None:
                continue
            line_crops = self._split_dense_horizontal_lines(pil_img)
            start = len(batch_imgs)
            if line_crops:
                batch_imgs.extend(line_crops)
            else:
                batch_imgs.append(pil_img)
            slot_ranges.append((idx, start, len(batch_imgs)))

        if not batch_imgs:
            return results

        self._ensure_loaded()
        try:
            batch_texts = self._run_model_batch(batch_imgs)
            for idx, start, end in slot_ranges:
                if end - start == 1:
                    results[idx] = batch_texts[start]
                else:
                    results[idx] = "\n".join(p for p in batch_texts[start:end] if p)
            return results
        except Exception as e:
            logger.warning(f"Manga-OCR batch inference error, retrying per crop: {e}")
            for idx, start, end in slot_ranges:
                try:
                    parts = [self._run_model_batch([img])[0] for img in batch_imgs[start:end]]
                    results[idx] = parts[0] if len(parts) == 1 else "\n".join(p for p in parts if p)
                except Exception as item_err:
                    logger.warning(f"Manga-OCR single crop retry error: {item_err}")
            return results
        finally:
            batch_imgs.clear()

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Cleans recognized text while preserving intended CJK characters and punctuation,
        and collapses ViT/seq2seq decoder runaway repetitions.
        """
        if not text:
            return ""
        from app.core.models import collapse_ocr_repetitions, clean_ocr_furigana_echoes
        # Remove unwanted leading/trailing whitespace
        s = text.strip()
        # Clean double spaces often injected in OCR tokenization
        while "  " in s:
            s = s.replace("  ", " ")
        return clean_ocr_furigana_echoes(collapse_ocr_repetitions(s))
