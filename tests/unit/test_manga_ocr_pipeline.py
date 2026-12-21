"""
tests/unit/test_manga_ocr_pipeline.py
Unit tests for Scheme 1: Decoupled Manga-OCR recognition pipeline.
"""
import pytest
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch

from app.core.ocr.manga_ocr_wrapper import MangaOCRRecognizer, get_manga_ocr
from app.core.ocr.paddle_engine import PaddleOCREngine
from desktop.core.ocr_engine import OCREngine


class TestMangaOCRRecognizer:
    def test_availability(self):
        # Should return boolean without raising
        avail = MangaOCRRecognizer.is_available()
        assert isinstance(avail, bool)

    def test_empty_crop_handling(self):
        recognizer = MangaOCRRecognizer(force_cpu=True)
        assert recognizer.recognize_crop(None) == ""
        assert recognizer.recognize_crop(np.zeros((0, 0, 3), dtype=np.uint8)) == ""
        assert recognizer.recognize_crop(np.zeros((2, 2, 3), dtype=np.uint8)) == ""  # < 4px

    def test_clean_text(self):
        assert MangaOCRRecognizer._clean_text("  こんにちは   世界  ") == "こんにちは 世界"
        assert MangaOCRRecognizer._clean_text("") == ""
        # Collapses seq2seq runaway repetitions while preserving expressive manga text & numbers
        assert MangaOCRRecognizer._clean_text("いや" + "あ" * 300) == "いやあああ"
        assert MangaOCRRecognizer._clean_text("あ" + "ー" * 300) == "あーーー"
        assert MangaOCRRecognizer._clean_text("．" * 200) == "……"
        assert MangaOCRRecognizer._clean_text("えへ" * 100) == "えへえへ"
        assert MangaOCRRecognizer._clean_text("はぁっ" * 30) == "はぁっはぁっ"
        assert MangaOCRRecognizer._clean_text("いやあああ") == "いやあああ"
        assert MangaOCRRecognizer._clean_text("ドキドキ") == "ドキドキ"
        assert MangaOCRRecognizer._clean_text("賞金1000000円！") == "賞金1000000円！"

    def test_rotation_correction_on_slanted_crop(self):
        recognizer = MangaOCRRecognizer(force_cpu=True)
        mock_mocr = MagicMock(return_value="テスト")
        recognizer._mocr = mock_mocr

        # 50x50 white crop
        crop = np.full((50, 50, 3), 255, dtype=np.uint8)

        # Call with angle = -25.0 degrees
        res = recognizer.recognize_crop(crop, angle=-25.0)
        assert res == "テスト"
        assert mock_mocr.called
        passed_img = mock_mocr.call_args[0][0]
        assert isinstance(passed_img, Image.Image)
        # Rotated image with expand=True should be larger than 50x50
        assert passed_img.width > 50 or passed_img.height > 50

    def test_recognize_crops_batch(self):
        recognizer = MangaOCRRecognizer(force_cpu=True)
        recognizer._mocr = MagicMock(side_effect=["セリフ一", "セリフ二"])

        crop1 = np.full((30, 30, 3), 255, dtype=np.uint8)
        crop2 = np.full((30, 30, 3), 255, dtype=np.uint8)
        crops = [(crop1, 0.0), (crop2, 18.0)]

        results = recognizer.recognize_crops(crops)
        assert results == ["セリフ一", "セリフ二"]

    def test_dense_horizontal_multiline_crop_splits_into_lines(self):
        # Create a 400x200 white image with 5 distinct dark horizontal text bands (simulating afterword)
        arr = np.full((200, 400), 255, dtype=np.uint8)
        for idx in range(5):
            y0 = 15 + idx * 35
            arr[y0:y0 + 18, 30:360] = 20
        pil_para = Image.fromarray(arr).convert("RGB")
        bands = MangaOCRRecognizer._split_dense_horizontal_lines(pil_para)
        assert bands is not None and len(bands) == 5

        recognizer = MangaOCRRecognizer(force_cpu=True)
        recognizer._mocr = MagicMock(side_effect=[f"行{i}" for i in range(1, 6)])
        assert recognizer.recognize_crop(pil_para) == "行1\n行2\n行3\n行4\n行5"

        # Normal 2-line bubble must NOT be split
        arr2 = np.full((200, 120), 255, dtype=np.uint8)
        arr2[20:40, 20:100] = 20
        arr2[60:80, 20:100] = 20
        assert MangaOCRRecognizer._split_dense_horizontal_lines(Image.fromarray(arr2).convert("RGB")) is None

    def test_ocr_noise_filter_and_en_cjk_sanitization(self):
        from app.core.pipeline.utils import sanitize_en_ocr_text, classify_spurious_ocr_noise

        assert sanitize_en_ocr_text("AHH,:1T 上海市市理局") == "AHH,:1T"
        assert sanitize_en_ocr_text("FEEL YOUNG AGAIN.百事局") == "FEEL YOUNG AGAIN."
        assert sanitize_en_ocr_text("こんにちは世界") == "こんにちは世界"  # pure CJK untouched

        # Margin page number & microscopic speckle dropped
        assert classify_spurious_ocr_noise("71", 48.0, 92.0, 51.0, 95.0) == "drop"
        assert classify_spurious_ocr_noise("・", 10.0, 10.0, 11.0, 11.0) == "drop"

        # Oversized textured artwork/SFX box classified as onomatopoeia
        textured = np.zeros((100, 100, 3), dtype=np.uint8)
        textured[:, ::2] = 200
        assert classify_spurious_ocr_noise("・ハイ", 20.0, 30.0, 70.0, 60.0, crop=textured) == "onomatopoeia"

        # Uniform white bubble stays normal dialogue
        white = np.full((100, 100, 3), 255, dtype=np.uint8)
        assert classify_spurious_ocr_noise("はい！", 20.0, 30.0, 45.0, 55.0, crop=white) is None


class TestDecoupledOCREngine:
    def test_init_manga_ocr_engine(self):
        eng = OCREngine(engine_type="manga_ocr", use_gpu=False, lang="japan")
        assert eng.engine_type == "manga_ocr"
        assert eng.lang == "japan"
        assert not eng.use_gpu

    def test_decoupled_flow_japanese(self):
        eng = OCREngine(engine_type="paddle_manga", use_gpu=False, lang="japan")

        # Mock Paddle detector to return 1 box with placeholder text
        mock_paddle = MagicMock()
        mock_paddle.ocr.return_value = [[
            [[[10, 10], [100, 10], [100, 40], [10, 40]], ("raw_ocr_txt", 0.5)]
        ]]
        eng._paddle_ocr = mock_paddle

        # Mock MangaOCR to return high precision Japanese text
        mock_manga_recognizer = MagicMock()
        mock_manga_recognizer.recognize_crop.return_value = "高精度な日本語"
        eng._manga_ocr = mock_manga_recognizer

        dummy_img = np.full((200, 200, 3), 255, dtype=np.uint8)
        results = eng.detect_and_recognize(dummy_img)

        assert len(results) == 1
        assert results[0]["original_text"] == "高精度な日本語"
        assert results[0]["confidence"] >= 0.95
        assert mock_manga_recognizer.recognize_crop.called

    def test_decoupled_fallback_non_japanese(self):
        # When language is English, Manga-OCR should NOT overwrite native detector's text
        eng = OCREngine(engine_type="paddle_manga", use_gpu=False, lang="en")

        mock_paddle = MagicMock()
        mock_paddle.ocr.return_value = [[
            [[[10, 10], [100, 10], [100, 40], [10, 40]], ("English Text", 0.88)]
        ]]
        eng._paddle_ocr = mock_paddle

        mock_manga_recognizer = MagicMock()
        eng._manga_ocr = mock_manga_recognizer

        dummy_img = np.full((200, 200, 3), 255, dtype=np.uint8)
        results = eng.detect_and_recognize(dummy_img)

        assert len(results) == 1
        assert results[0]["original_text"] == "English Text"
        # Manga-OCR should NOT be called for English
        assert not mock_manga_recognizer.recognize_crop.called


class TestPaddleOCREngineWithMangaOCR:
    def test_paddle_manga_ocr_flag(self):
        eng = PaddleOCREngine(lang="japan", force_cpu=True, use_manga_ocr=True)
        assert eng.use_manga_ocr is True
        assert eng.force_cpu is True
