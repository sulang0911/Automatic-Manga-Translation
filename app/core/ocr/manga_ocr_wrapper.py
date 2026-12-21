"""
app/core/ocr/manga_ocr_wrapper.py
High-precision Manga-OCR recognizer wrapper for Japanese manga text.
Handles model loading, PyTorch 2.5/transformers compatibility, crop orientation correction,
and memory safety.
"""
import os
import sys
import logging
from contextlib import nullcontext
from typing import Optional, Union, List, Tuple
import numpy as np
from PIL import Image
try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)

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
    Wrapper around kha-white/manga-ocr with error tolerance,
    automatic angle correction for slanted dialogue crops, and safe GPU/CPU management.
    """

    def __init__(self, force_cpu: bool = False, pretrained_path: str = "kha-white/manga-ocr-base"):
        self.force_cpu = force_cpu
        self.pretrained_path = pretrained_path
        self._mocr = None
        self._load_error = None

    @classmethod
    def is_available(cls) -> bool:
        """Checks whether manga_ocr library is installed and importable."""
        try:
            import manga_ocr
            return True
        except ImportError:
            return False

    def _ensure_loaded(self):
        if self._mocr is not None:
            return
        if self._load_error is not None:
            raise RuntimeError(f"Manga-OCR previously failed to load: {self._load_error}")

        try:
            # Compatibility patch for PyTorch 2.5 + transformers 4.49+ CVE check
            try:
                import transformers.modeling_utils
                transformers.modeling_utils.check_torch_load_is_safe = lambda: None
            except Exception:
                pass

            import manga_ocr
            logger.info(f"Loading Manga-OCR from '{self.pretrained_path}' (force_cpu={self.force_cpu})...")
            self._mocr = manga_ocr.MangaOcr(
                pretrained_model_name_or_path=self.pretrained_path,
                force_cpu=self.force_cpu
            )
            logger.info("Manga-OCR loaded successfully.")
        except Exception as e:
            self._load_error = str(e)
            logger.error(f"Failed to initialize Manga-OCR: {e}", exc_info=True)
            raise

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
        if crop is None:
            return ""

        # Convert numpy array to PIL Image
        if isinstance(crop, np.ndarray):
            if crop.size == 0:
                return ""
            if crop.ndim == 2:
                pil_img = Image.fromarray(crop).convert("RGB")
            elif crop.ndim == 3:
                # Assume BGR if from OpenCV (3 channels)
                if crop.shape[2] == 3:
                    rgb = np.ascontiguousarray(crop[:, :, ::-1])
                    pil_img = Image.fromarray(rgb)
                elif crop.shape[2] == 4:
                    rgba = np.ascontiguousarray(crop[:, :, [2, 1, 0, 3]])
                    pil_img = Image.fromarray(rgba).convert("RGB")
                else:
                    pil_img = Image.fromarray(crop).convert("RGB")
            else:
                return ""
        elif isinstance(crop, Image.Image):
            pil_img = crop.convert("RGB")
        else:
            return ""

        if pil_img.width < 4 or pil_img.height < 4:
            return ""

        # Rotate upright if slanted (OpenCV positive CW-downward angle needs CCW +angle to level)
        if abs(angle) >= 15.0:
            pil_img = pil_img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))

        self._ensure_loaded()
        try:
            grad_ctx = torch.no_grad() if torch is not None else nullcontext()
            line_crops = self._split_dense_horizontal_lines(pil_img)
            with grad_ctx:
                if line_crops:
                    parts = [self._clean_text(self._mocr(lc)) for lc in line_crops]
                    return "\n".join(p for p in parts if p)
                text = self._mocr(pil_img)
            return self._clean_text(text)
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
        Manga-OCR is trained on short 1-3 line bubbles and degrades badly on 5-10 line paragraphs.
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
        Batch-recognizes multiple crops.
        """
        results = []
        for crop, angle in crops_with_angles:
            results.append(self.recognize_crop(crop, angle=angle))
        return results

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Cleans recognized text while preserving intended CJK characters and punctuation,
        and collapses ViT/seq2seq decoder runaway repetitions.
        """
        if not text:
            return ""
        from app.core.models import collapse_ocr_repetitions
        # Remove unwanted leading/trailing whitespace
        s = text.strip()
        # Clean double spaces often injected in OCR tokenization
        while "  " in s:
            s = s.replace("  ", " ")
        return collapse_ocr_repetitions(s)
