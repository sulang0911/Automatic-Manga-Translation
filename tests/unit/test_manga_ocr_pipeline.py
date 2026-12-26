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


class TestOversizedFontSkip:
    def test_estimate_and_skip_oversized_title_while_keeping_dialogue(self):
        from app.core.config import AppConfig
        from app.core.pipeline.utils import (
            build_ocr_engine_kwargs,
            estimate_block_font_size_pct,
            is_block_oversized_font,
            partition_render_blocks,
        )
        from desktop.core.inpaint_engine import InpaintEngine

        # Normal dialogue bubble (~2.8% of page width) must be kept
        normal_blk = {
            "xmin": 10.0, "ymin": 10.0, "xmax": 16.0, "ymax": 28.0,
            "original_text": "こんにちは、元気ですか？", "translated_text": "你好，还好吗？",
            "line_count": 2, "direction": "vertical", "type": "bubble",
        }
        assert estimate_block_font_size_pct(
            10.0, 10.0, 16.0, 28.0, text=normal_blk["original_text"], line_count=2, direction="vertical", img_w=1500, img_h=2100
        ) < 4.0
        assert not is_block_oversized_font(normal_blk, 8.0, img_w=1500, img_h=2100)

        # Dense horizontal paragraph (even if line_count=1 undercounted) must NOT be skipped
        para_blk = {
            "xmin": 5.0, "ymin": 15.0, "xmax": 60.0, "ymax": 27.0,
            "original_text": "厳格な家庭で育っており多くの娯楽が制限されているスマホは所持しているがフィルターが掛かっている",
            "line_count": 1, "direction": "horizontal", "type": "bubble",
        }
        assert not is_block_oversized_font(para_blk, 8.0, img_w=1500, img_h=2100)

        # Giant chapter cover title / huge display lettering (~14% of page width) MUST be skipped
        giant_title = {
            "xmin": 10.0, "ymin": 10.0, "xmax": 26.0, "ymax": 88.0,
            "original_text": "とＨさせてくれた話", "translated_text": "",
            "line_count": 1, "direction": "vertical", "type": "bubble",
        }
        assert estimate_block_font_size_pct(
            10.0, 10.0, 26.0, 88.0, text=giant_title["original_text"], line_count=1, direction="vertical", img_w=1500, img_h=2100
        ) >= 12.0
        assert is_block_oversized_font(giant_title, 8.0, img_w=1500, img_h=2100)

        # Disabling threshold (0.0) or setting force_erase=True overrides skip
        assert not is_block_oversized_font(giant_title, 0.0, img_w=1500, img_h=2100)
        assert not is_block_oversized_font({**giant_title, "force_erase": True}, 8.0, img_w=1500, img_h=2100)

        # partition_render_blocks separates oversized blocks into ignored list
        active, ignored = partition_render_blocks([normal_blk, giant_title], "normal", max_font_size_pct=8.0, img_w=1500, img_h=2100)
        assert active == [normal_blk]
        assert ignored == [giant_title]

        # Config roundtrip + build_ocr_engine_kwargs propagation
        cfg = AppConfig().to_dict()
        assert cfg["ocr"]["max_font_size_pct"] == 8.0
        kwargs = build_ocr_engine_kwargs(cfg, lang="japan", is_manual=True, source_lang="japan")
        assert kwargs["max_font_size_pct"] == 8.0

        # InpaintEngine must leave original pixels 100% untouched for skipped oversized blocks
        canvas = np.full((1000, 700, 3), 240, dtype=np.uint8)
        canvas[150:450, 100:260] = (10, 20, 200)  # simulated giant red title art
        inp = InpaintEngine(mode="opencv")
        erased = inp.inpaint(canvas, [giant_title], max_font_size_pct=8.0)
        assert np.array_equal(erased, canvas)

        # Full OCREngine.detect_and_recognize integration via AppConfig defaults skips giant title & keeps dialogue
        eng = OCREngine(**build_ocr_engine_kwargs(cfg, lang="japan", is_manual=True, source_lang="japan"))
        eng.use_gpu = False
        eng.enable_ensemble_detection = False
        eng.enable_ensemble_recognition = False
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([
            {
                "xmin": 100, "ymin": 100, "xmax": 180, "ymax": 320,
                "text": "", "conf": 0.95, "angle": 0.0, "line_count": 2,
                "polygon": [[100, 100], [180, 100], [180, 320], [100, 320]],
                "lines": [
                    [[102, 102], [138, 102], [138, 318], [102, 318]],
                    [[142, 102], [178, 102], [178, 318], [142, 318]],
                ],
            },
            {
                "xmin": 300, "ymin": 100, "xmax": 520, "ymax": 900,
                "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
                "polygon": [[300, 100], [520, 100], [520, 900], [300, 900]],
                "lines": [[[305, 105], [515, 105], [515, 895], [305, 895]]],
            },
        ], None)
        eng._ctd_detector = mock_ctd
        mock_mocr = MagicMock()
        mock_mocr.recognize_crop.side_effect = ["おはよう、元気？", "大タイトル"]
        eng._manga_ocr = mock_mocr

        page = np.full((1400, 1000, 3), 255, dtype=np.uint8)
        out_blocks = eng.detect_and_recognize(page)
        assert len(out_blocks) == 1
        assert out_blocks[0]["original_text"] == "おはよう、元気？"
        assert 2.0 <= out_blocks[0]["font_size_pct"] < 5.0


class TestMangaOCRCptFlexIntegration:
    def test_defaults_and_modelscope_cache_and_download(self, tmp_path):
        import sys
        import types
        from app.core.ocr.manga_ocr_wrapper import DEFAULT_CPT_FLEX_MODEL_ID, _REQUIRED_CPT_FILES

        rec = MangaOCRRecognizer(force_cpu=True, cache_dir=tmp_path / "cpt_cache")
        assert rec.pretrained_path == DEFAULT_CPT_FLEX_MODEL_ID
        assert rec.supports_batch_crops is True

        # 1) Cache miss -> automatically downloads from ModelScope into cache_dir
        dl_calls = []

        def fake_snapshot_download(repo_id, local_dir=None):
            dl_calls.append((repo_id, local_dir))
            p = tmp_path / "cpt_cache"
            p.mkdir(parents=True, exist_ok=True)
            for fname in _REQUIRED_CPT_FILES:
                (p / fname).write_bytes(b"ok")
            return str(p)

        fake_ms = types.ModuleType("modelscope")
        fake_ms.snapshot_download = fake_snapshot_download
        with patch.dict(sys.modules, {"modelscope": fake_ms}):
            resolved = rec._resolve_model_dir()
        assert resolved == tmp_path / "cpt_cache"
        assert dl_calls == [(DEFAULT_CPT_FLEX_MODEL_ID, str(tmp_path / "cpt_cache"))]

        # 2) Cache hit -> zero network/ModelScope calls
        dl_calls.clear()
        with patch.dict(sys.modules, {"modelscope": fake_ms}):
            resolved2 = rec._resolve_model_dir()
        assert resolved2 == tmp_path / "cpt_cache"
        assert dl_calls == []

    def test_fail_fast_no_legacy_fallback_when_missing_package_or_weights(self, tmp_path):
        import sys
        import types

        # Missing manga_ocr_cpt package -> must raise RuntimeError directly (never fallback to kha-white)
        rec = MangaOCRRecognizer(force_cpu=True, cache_dir=tmp_path / "empty")
        with patch.dict(sys.modules, {"manga_ocr_cpt": None}):
            with pytest.raises(RuntimeError, match="manga-ocr-cpt"):
                rec._ensure_loaded()

        # Missing modelscope when cache is empty -> must raise RuntimeError directly
        rec2 = MangaOCRRecognizer(force_cpu=True, cache_dir=tmp_path / "empty2")
        fake_cpt = types.ModuleType("manga_ocr_cpt")
        fake_cpt.MangaOcrCPT = MagicMock()
        with patch.dict(sys.modules, {"manga_ocr_cpt": fake_cpt, "modelscope": None}):
            with pytest.raises(RuntimeError, match="modelscope"):
                rec2._ensure_loaded()
        assert not fake_cpt.MangaOcrCPT.called

        # ModelScope download failure -> must raise RuntimeError directly
        rec3 = MangaOCRRecognizer(force_cpu=True, cache_dir=tmp_path / "empty3")
        fake_ms_fail = types.ModuleType("modelscope")
        fake_ms_fail.snapshot_download = MagicMock(side_effect=OSError("network down"))
        with patch.dict(sys.modules, {"manga_ocr_cpt": fake_cpt, "modelscope": fake_ms_fail}):
            with pytest.raises(RuntimeError, match="ModelScope"):
                rec3._ensure_loaded()

    def test_single_pass_per_page_batching_in_wrapper_and_ocr_engine(self, tmp_path):
        import sys
        import types
        from app.core.ocr.manga_ocr_wrapper import _REQUIRED_CPT_FILES

        # Prepare valid fake cache dir so _ensure_loaded succeeds with mocked MangaOcrCPT
        cache_dir = tmp_path / "cpt_ready"
        cache_dir.mkdir()
        for fname in _REQUIRED_CPT_FILES:
            (cache_dir / fname).write_bytes(b"ok")

        batch_calls = []

        class FakeCptModel:
            def __init__(self, model_dir, device=None):
                self.model_dir = model_dir
                self.device = device

            def __call__(self, images):
                assert isinstance(images, list)
                batch_calls.append(len(images))
                return [f"セリフ{i}" for i in range(1, len(images) + 1)]

        fake_cpt = types.ModuleType("manga_ocr_cpt")
        fake_cpt.MangaOcrCPT = FakeCptModel

        rec = MangaOCRRecognizer(force_cpu=True, cache_dir=cache_dir)
        c1 = np.full((40, 40, 3), 255, dtype=np.uint8)
        tiny = np.full((2, 2, 3), 255, dtype=np.uint8)
        c2 = np.full((50, 40, 3), 255, dtype=np.uint8)

        with patch.dict(sys.modules, {"manga_ocr_cpt": fake_cpt}):
            outs = rec.recognize_crops([(c1, 0.0), (tiny, 0.0), (c2, 20.0)])

        assert outs == ["セリフ1", "", "セリフ2"]
        assert batch_calls == [2]  # Single batched call for the entire page!

        # End-to-end OCREngine CTD Japanese path must invoke recognize_crops once per page
        batch_calls.clear()
        eng = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([
            {"xmin": 20, "ymin": 20, "xmax": 100, "ymax": 120, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[20, 20], [100, 20], [100, 120], [20, 120]], "lines": []},
            {"xmin": 280, "ymin": 260, "xmax": 360, "ymax": 360, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[280, 260], [360, 260], [360, 360], [280, 360]], "lines": []},
        ], None)
        eng._ctd_detector = mock_ctd
        eng._manga_ocr = rec

        page = np.full((400, 400, 3), 255, dtype=np.uint8)
        blocks = eng.detect_and_recognize(page)
        assert len(blocks) == 2
        assert {b["original_text"] for b in blocks} == {"セリフ1", "セリフ2"}
        assert batch_calls == [2]  # One single batched CPT-flex forward pass for both bubbles!

    def test_vertical_duplicate_merge_and_symbol_double_phrase_dedup(self):
        from app.core.models import dedup_exact_double_phrase
        from app.core.ocr.base import merge_adjacent_boxes

        # Trailing heart/punctuation asymmetry still collapses cleanly and keeps the richer suffix
        assert (
            dedup_exact_double_phrase("おかず欲しいからちんぽ貸して♥おかず欲しいからちんぽ貸して")
            == "おかず欲しいからちんぽ貸して♥"
        )
        assert (
            dedup_exact_double_phrase("おかず欲しいからちんぽ貸して おかず欲しいからちんぽ貸して♥")
            == "おかず欲しいからちんぽ貸して♥"
        )
        assert dedup_exact_double_phrase("そんなに！？そんなに！？\nにひひ") == "そんなに！？そんなに！？\nにひひ"

        # Two near-identical overlapping vertical bubble detections merge without doubling text
        merged = merge_adjacent_boxes(
            [
                {"xmin": 58, "ymin": 555, "xmax": 162, "ymax": 710, "text": "おかず欲しいからちんぽ貸して♥", "conf": 1.0, "line_count": 3},
                {"xmin": 60, "ymin": 557, "xmax": 156, "ymax": 712, "text": "おかず欲しいからちんぽ貸して", "conf": 1.0, "line_count": 3},
            ],
            img_w=1150,
            img_h=1680,
        )
        assert len(merged) == 1
        assert merged[0]["text"] == "おかず欲しいからちんぽ貸して♥"

    def test_ultra_flat_banner_hallucination_guard_and_mixed_english_banner(self):
        from desktop.core.ocr_engine import ensemble_recognize_text

        # Mixed CJK + heavy English copyright banner: prefer clean high-conf secondary over garbled Latin tail
        res_t, res_c = ensemble_recognize_text(
            "月面重力加速度をrrindictiraryerororojera2032.8000mcAIalialincAlaliateare",
            0.95,
            "月面重力速度Copyright (C) Lunar gravity acceleration 2025.12. SAKUYA TsUITACHI All Rights Reserved",
            0.99,
            target_lang="japan",
        )
        assert "Copyright (C)" in res_t and res_c == 0.99

        # Normal Japanese banner with a single loanword stays with CPT-flex primary
        res_jp, _ = ensemble_recognize_text(
            "なんやかんやあって、エッチしちゃったVTuber達",
            0.95,
            "なんやかんやあって、エッチしちゃったVTuber達",
            0.92,
            target_lang="japan",
        )
        assert res_jp == "なんやかんやあって、エッチしちゃったVTuber達"

        # Ultra-flat wide decorative strip (ar>=8, h<=36, w>=200) with empty secondary OCR is discarded,
        # whereas a real wide Japanese strip confirmed by secondary OCR is preserved.
        eng = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([
            # Decorative non-text strip -> CPT-flex hallucinates, secondary OCR sees nothing
            {"xmin": 100, "ymin": 100, "xmax": 520, "ymax": 118, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[100, 100], [520, 100], [520, 118], [100, 118]], "lines": []},
            # Genuine wide Japanese colophon warning -> secondary OCR confirms text
            {"xmin": 100, "ymin": 300, "xmax": 390, "ymax": 322, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[100, 300], [390, 300], [390, 322], [100, 322]], "lines": []},
        ], None)
        eng._ctd_detector = mock_ctd
        mock_mocr = MagicMock()
        mock_mocr.supports_batch_crops = True
        mock_mocr.recognize_crops.return_value = [
            "タクシー運転手さん一番うまい店に連れてって!",
            "※18歳未満の方への販売を禁じます。",
        ]
        eng._manga_ocr = mock_mocr

        def fake_recognize_region(_img, norm_lang="en", box=None, angle=0.0):
            if box["ymin"] < 200:
                return "", 0.0
            return "18歳未満の方への販売を禁じます", 0.95

        eng._recognize_region = fake_recognize_region
        page = np.full((600, 700, 3), 255, dtype=np.uint8)
        blocks = eng.detect_and_recognize(page)
        assert [b["original_text"] for b in blocks] == ["※18歳未満の方への販売を禁じます。"]

    def test_clean_ocr_furigana_echoes_and_preservations(self):
        from app.core.models import clean_ocr_furigana_echoes, collapse_ocr_repetitions

        # Unambiguous ruby+kanji echoes stripped cleanly
        assert clean_ocr_furigana_echoes("おく膣奥好きっ") == "膣奥好きっ"
        assert clean_ocr_furigana_echoes("もっとおく膣奥") == "もっと膣奥"
        assert clean_ocr_furigana_echoes("なか膣内でピクピクしてる♥") == "膣内でピクピクしてる♥"
        assert clean_ocr_furigana_echoes("ちつおく膣奥") == "膣奥"
        assert clean_ocr_furigana_echoes("ちつない膣内") == "膣内"
        assert clean_ocr_furigana_echoes("ちつ膣") == "膣"
        assert clean_ocr_furigana_echoes("おく奥") == "奥"
        assert clean_ocr_furigana_echoes("！おく奥") == "！奥"
        assert clean_ocr_furigana_echoes("せいえき精液") == "精液"
        assert clean_ocr_furigana_echoes("しきゅう子宮") == "子宮"
        assert clean_ocr_furigana_echoes("にょうどう尿道") == "尿道"

        # Valid Japanese words and grammar strictly preserved
        for valid in (
            "入れておく奥",
            "とおく奥",
            "おなか",
            "もっと奥",
            "おっぱいの奥",
            "ちょっと待って",
            "賞金1000000円！",
        ):
            assert clean_ocr_furigana_echoes(valid) == valid
            assert collapse_ocr_repetitions(valid) == valid
            assert MangaOCRRecognizer._clean_text(valid) == valid

        assert MangaOCRRecognizer._clean_text("  おく膣奥好きっ  ") == "膣奥好きっ"
        assert collapse_ocr_repetitions("なか膣内でピクピクしてる♥") == "膣内でピクピクしてる♥"

    def test_null_prior_line_stripping_and_mixed_box_preservation(self):
        eng = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([
            # Pure null-prior hallucination on square screentone crop (even with ensemble=False)
            {"xmin": 20, "ymin": 20, "xmax": 140, "ymax": 140, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[20, 20], [140, 20], [140, 140], [20, 140]], "lines": []},
            # Secondary null prior
            {"xmin": 160, "ymin": 20, "xmax": 280, "ymax": 140, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[160, 20], [280, 20], [280, 140], [160, 140]], "lines": []},
            # Mixed box: null prior line + valid English/SFX text
            {"xmin": 20, "ymin": 180, "xmax": 260, "ymax": 260, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 2,
             "polygon": [[20, 180], [260, 180], [260, 260], [20, 260]], "lines": []},
        ], None)
        eng._ctd_detector = mock_ctd

        mock_mocr = MagicMock()
        mock_mocr.supports_batch_crops = True
        mock_mocr.recognize_crops.return_value = [
            "タクシー運転手さん一番うまい店に連れてって!",
            "私のフォントを使うことを許可します",
            "タクシー運転手さん一番うまい店に連れてって!\nGRAVITYASSISTOT6*",
        ]
        eng._manga_ocr = mock_mocr

        mock_ppocr = MagicMock()
        def fake_rec_box(_img, box=None):
            if box["ymin"] >= 180:
                return "GRAVITYASSISTOT6*", 0.92
            if box["xmin"] >= 160:
                return "7", 0.80
            return "", 0.0
        mock_ppocr.recognize_box.side_effect = fake_rec_box
        eng._transformer_recognizers["ppocr_v6"] = mock_ppocr

        page = np.full((300, 320, 3), 160, dtype=np.uint8)
        blocks = eng.detect_and_recognize(page)
        assert [b["original_text"] for b in blocks] == ["GRAVITYASSISTOT6*"]

    def test_cjk_transformer_gated_hallucination_guard_vs_easyocr(self):
        # 1) When CJK-capable ppocr_v6 returns <=2 stray chars on >=10-char screentone hallucination -> discard
        eng_v6 = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([
            {"xmin": 20, "ymin": 20, "xmax": 140, "ymax": 140, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[20, 20], [140, 20], [140, 140], [20, 140]], "lines": []},
        ], None)
        eng_v6._ctd_detector = mock_ctd
        mock_mocr = MagicMock()
        mock_mocr.supports_batch_crops = True
        mock_mocr.recognize_crops.return_value = ["くるくるくるくるくるくる"]
        eng_v6._manga_ocr = mock_mocr

        mock_ppocr = MagicMock()
        mock_ppocr.recognize_box.return_value = ("7", 0.82)
        eng_v6._transformer_recognizers["ppocr_v6"] = mock_ppocr

        screentone = np.full((200, 200, 3), 140, dtype=np.uint8)
        assert eng_v6.detect_and_recognize(screentone) == []

        # 2) When EasyOCR(['en']) / mock EasyOCR / non-CJK svtrv2 returns "" on a real >=10-char Japanese bubble -> preserve!
        eng_easy = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=True,
        )
        mock_ctd2 = MagicMock()
        mock_ctd2.detect.return_value = ([
            {"xmin": 20, "ymin": 20, "xmax": 140, "ymax": 140, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[20, 20], [140, 20], [140, 140], [20, 140]], "lines": []},
        ], None)
        eng_easy._ctd_detector = mock_ctd2
        mock_mocr2 = MagicMock()
        mock_mocr2.supports_batch_crops = True
        mock_mocr2.recognize_crops.return_value = ["これは正常な日本語のセリフです"]
        eng_easy._manga_ocr = mock_mocr2

        mock_easy = MagicMock()
        mock_easy.readtext.return_value = []
        eng_easy._easyocr_reader = mock_easy

        blocks_easy = eng_easy.detect_and_recognize(screentone)
        assert [b["original_text"] for b in blocks_easy] == ["これは正常な日本語のセリフです"]

        # 3) When svtrv2 (non-CJK transformer) returns "" -> also preserve!
        eng_svtr = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=True,
            en_recognizer="svtrv2",
        )
        mock_ctd3 = MagicMock()
        mock_ctd3.detect.return_value = ([
            {"xmin": 20, "ymin": 20, "xmax": 140, "ymax": 140, "text": "", "conf": 0.95, "angle": 0.0, "line_count": 1,
             "polygon": [[20, 20], [140, 20], [140, 140], [20, 140]], "lines": []},
        ], None)
        eng_svtr._ctd_detector = mock_ctd3
        eng_svtr._manga_ocr = mock_mocr2
        mock_svtr = MagicMock()
        mock_svtr.recognize_box.return_value = ("", 0.0)
        eng_svtr._transformer_recognizers["svtrv2"] = mock_svtr

        blocks_svtr = eng_svtr.detect_and_recognize(screentone)
        assert [b["original_text"] for b in blocks_svtr] == ["これは正常な日本語のセリフです"]

    def test_slanted_multiline_extraction_and_high_conf_cjk_override(self):
        from desktop.core.ocr_engine import ensemble_recognize_text

        # High-confidence multi-char CJK override when CPT-flex collapses to 1-char fragment
        for tgt_lang in ("japan", "auto"):
            res_t, res_c = ensemble_recognize_text(
                "艦",
                0.95,
                "〜声は出さないけど身体は正直だね、ずぶ濡れだよ無口な彼女の性感帯",
                0.99,
                target_lang=tgt_lang,
            )
            assert res_t == "〜声は出さないけど身体は正直だね、ずぶ濡れだよ無口な彼女の性感帯"
            assert res_c == 0.99

        slanted_box = {
            "xmin": 40, "ymin": 40, "xmax": 300, "ymax": 220,
            "text": "", "conf": 0.95, "angle": -33.0, "line_count": 2,
            "polygon": [[40, 120], [260, 40], [300, 140], [80, 220]],
            "lines": [
                [[45, 115], [250, 45], [262, 75], [57, 145]],
                [[70, 165], [275, 95], [287, 125], [82, 195]],
            ],
        }
        page = np.full((300, 340, 3), 255, dtype=np.uint8)

        # 1) supports_batch_crops=True flattens extracted upright strips into single recognize_crops batch
        eng_batch = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd = MagicMock()
        mock_ctd.detect.return_value = ([dict(slanted_box)], None)
        eng_batch._ctd_detector = mock_ctd
        mock_mocr_batch = MagicMock()
        mock_mocr_batch.supports_batch_crops = True
        mock_mocr_batch.recognize_crops.return_value = ["あなたの夫、寝取ってます。", "深夜のエステでぬるぬる挿入"]
        eng_batch._manga_ocr = mock_mocr_batch

        blocks_batch = eng_batch.detect_and_recognize(page)
        assert len(blocks_batch) == 1
        assert blocks_batch[0]["original_text"] == "あなたの夫、寝取ってます。 深夜のエステでぬるぬる挿入"
        assert mock_mocr_batch.recognize_crops.call_count == 1
        passed_crops = mock_mocr_batch.recognize_crops.call_args[0][0]
        assert len(passed_crops) == 2
        assert all(ang == 0.0 for _, ang in passed_crops)

        # 2) supports_batch_crops=False fallback calls recognize_crop(strip, angle=0.0) per strip
        eng_seq = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        eng_seq._ctd_detector = mock_ctd
        mock_mocr_seq = MagicMock(spec=["recognize_crop"])
        mock_mocr_seq.recognize_crop.side_effect = ["一行目です。", "二行目です。"]
        eng_seq._manga_ocr = mock_mocr_seq

        blocks_seq = eng_seq.detect_and_recognize(page)
        assert len(blocks_seq) == 1
        assert blocks_seq[0]["original_text"] == "一行目です。 二行目です。"
        assert mock_mocr_seq.recognize_crop.call_count == 2
        assert all(call.kwargs.get("angle") == 0.0 for call in mock_mocr_seq.recognize_crop.call_args_list)

    def test_suspicious_long_does_not_overwrite_manual_ja_and_short_secondary_kept(self):
        # 1) Small-ish (>=10-char) manual Japanese bubble must NOT be overwritten by secondary OCR when use_dual_engine=False
        eng_ja = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd1 = MagicMock()
        mock_ctd1.detect.return_value = ([
            {"xmin": 30, "ymin": 40, "xmax": 180, "ymax": 120, "text": "", "conf": 0.98, "angle": 0.0,
             "line_count": 3, "polygon": [[30, 40], [180, 40], [180, 120], [30, 120]], "lines": []},
        ], None)
        eng_ja._ctd_detector = mock_ctd1
        mock_mocr1 = MagicMock()
        mock_mocr1.recognize_crop.return_value = "待って、行かないで！"
        eng_ja._manga_ocr = mock_mocr1
        mock_ppocr1 = MagicMock()
        mock_ppocr1.recognize_box.return_value = ("Wait, don't go! It is dangerous.", 0.95)
        eng_ja._transformer_recognizers["ppocr_v6"] = mock_ppocr1

        white_page = np.full((300, 300, 3), 255, dtype=np.uint8)
        blocks1 = eng_ja.detect_and_recognize(white_page)
        assert [b["original_text"] for b in blocks1] == ["待って、行かないで！"]

        # 2) When CPT-flex returns "" (no null prior) and secondary returns short 1-2 char token ("OK") -> preserve "OK"
        eng_short = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd2 = MagicMock()
        mock_ctd2.detect.return_value = ([
            {"xmin": 30, "ymin": 40, "xmax": 110, "ymax": 100, "text": "", "conf": 0.95, "angle": 0.0,
             "line_count": 1, "polygon": [[30, 40], [110, 40], [110, 100], [30, 100]], "lines": []},
        ], None)
        eng_short._ctd_detector = mock_ctd2
        mock_mocr2 = MagicMock()
        mock_mocr2.supports_batch_crops = True
        mock_mocr2.recognize_crops.return_value = [""]
        eng_short._manga_ocr = mock_mocr2
        mock_ppocr2 = MagicMock()
        mock_ppocr2.recognize_box.return_value = ("OK", 0.90)
        eng_short._transformer_recognizers["ppocr_v6"] = mock_ppocr2

        blocks2 = eng_short.detect_and_recognize(white_page)
        assert [b["original_text"] for b in blocks2] == ["OK"]

        # 3) Mixed null-prior + stray 1-char kana fragment ("ぐ") clears fragment so secondary "ABC" (>=3 chars, >=0.50) wins
        eng_frag = OCREngine(
            engine_type="ctd", use_gpu=False, lang="japan", is_manual=True,
            enable_ensemble_detection=False, enable_ensemble_recognition=False,
        )
        mock_ctd3 = MagicMock()
        mock_ctd3.detect.return_value = ([
            {"xmin": 30, "ymin": 40, "xmax": 180, "ymax": 120, "text": "", "conf": 0.95, "angle": 0.0,
             "line_count": 2, "polygon": [[30, 40], [180, 40], [180, 120], [30, 120]], "lines": []},
        ], None)
        eng_frag._ctd_detector = mock_ctd3
        mock_mocr3 = MagicMock()
        mock_mocr3.supports_batch_crops = True
        mock_mocr3.recognize_crops.return_value = ["タクシー運転手さん一番うまい店に連れてって!\nぐ"]
        eng_frag._manga_ocr = mock_mocr3
        mock_ppocr3 = MagicMock()
        mock_ppocr3.recognize_box.return_value = ("ABC", 0.60)
        eng_frag._transformer_recognizers["ppocr_v6"] = mock_ppocr3

        blocks3 = eng_frag.detect_and_recognize(white_page)
        assert [b["original_text"] for b in blocks3] == ["ABC"]



