"""
tests/unit/test_translation_perf_optimizations.py
Tests for compact JSON translation protocol, dynamic max_tokens ceiling,
missing-block targeted repair, multi-page batching, and BatchWorker windowed translation.
"""
import json
import os
import shutil
import tempfile
from typing import List, Optional, Callable
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from app.core.models import TranslationBlock
from app.core.translation.base import (
    BaseTranslationProvider,
    ProviderConfig,
    TranslationContext,
    estimate_compact_max_tokens,
)
from app.core.translation.prompt_templates import PromptTemplates
from app.core.translation.json_parser import (
    parse_llm_json_response,
    align_translations_to_blocks,
    extract_translation_map,
)
from app.core.translation.manager import TranslationManager
from app.core.cache.cache_manager import get_cache_manager, safe_cv2_imwrite
from app.core.pipeline.batch_worker import BatchWorker


def test_compact_user_message_omits_coordinates_and_renders_page_boundaries():
    blocks = [
        TranslationBlock(id="9094c156", original_text="う…", xmin=10.5, ymin=20.3, xmax=30.1, ymax=40.2),
        TranslationBlock(id="d6891b91", original_text="どうして…", xmin=50.0, ymin=12.0, xmax=70.0, ymax=35.0),
        TranslationBlock(id="a5954e03", original_text="やめて！", xmin=15.0, ymin=60.0, xmax=45.0, ymax=80.0),
    ]
    msg = PromptTemplates.build_text_user_message(
        blocks, "japan", "简体中文", compact_keys=True, page_boundaries=[2, 1]
    )
    assert "xmin" not in msg
    assert "9094c156" not in msg
    assert "Pages: Page 1 (1-2), Page 2 (3)" in msg
    assert "[1] う…" in msg
    assert "[2] どうして…" in msg
    assert "[3] やめて！" in msg


def test_parse_merges_multiple_adjacent_json_objects():
    raw = '{"1":"第一句","2":"第二句"}\n{"3":"第三句","4":"第四句"}'
    parsed = parse_llm_json_response(raw)
    assert parsed == {"1": "第一句", "2": "第二句", "3": "第三句", "4": "第四句"}

    raw_with_headers = '[Page 1]\n{"1":"甲"}\n[Page 2]\n{"2":"乙"}'
    assert parse_llm_json_response(raw_with_headers) == {"1": "甲", "2": "乙"}


def test_compact_alignment_immune_to_reading_order_gaps_and_multipage_collisions():
    # Two pages combined: both pages have reading_order starting at 1, plus a gap (1, 4)
    blocks = [
        TranslationBlock(id="aa11bb22", original_text="一頁目1", reading_order=1),
        TranslationBlock(id="cc33dd44", original_text="一頁目4", reading_order=4),
        TranslationBlock(id="ee55ff66", original_text="二頁目1", reading_order=1),
        TranslationBlock(id="77889900", original_text="ドンッ", reading_order=2),
    ]
    raw = '{"1":"第一页第一句","2":"第一页第四句","3":"第二页第一句","4":"[SFX]咚！"}'
    parsed = parse_llm_json_response(raw)
    aligned = align_translations_to_blocks(parsed, blocks, compact_key_mode=True)

    assert aligned[0].translated_text == "第一页第一句"
    assert aligned[0].type == "bubble"
    assert aligned[1].translated_text == "第一页第四句"
    assert aligned[2].translated_text == "第二页第一句"
    assert aligned[3].translated_text == "咚！"
    assert aligned[3].type == "onomatopoeia"


def test_sfx_prefix_guard_rejects_dialogue_prose_and_extract_map_strips_prefix():
    raw = '{"1":"[SFX]咚咚！","2":"[SFX]你到底在说什么啊，快给我住手！"}'
    parsed = parse_llm_json_response(raw)

    tmap = extract_translation_map(parsed)
    assert tmap["1"]["translated_text"] == "咚咚！"
    assert tmap["1"]["type"] == "onomatopoeia"

    blocks = [
        TranslationBlock(id="s1", original_text="ドンドン"),
        TranslationBlock(id="d1", original_text="お前いったい何を言っているんだ、今すぐやめろ！"),
    ]
    aligned = align_translations_to_blocks(parsed, blocks, compact_key_mode=True)
    assert aligned[0].type == "onomatopoeia"
    assert aligned[0].translated_text == "咚咚！"
    # Dialogue prose must stay 'bubble' even if model mistakenly prefixed [SFX]
    assert aligned[1].type == "bubble"
    assert aligned[1].translated_text == "你到底在说什么啊，快给我住手！"


def test_compact_wrapped_dict_and_colon_salvage():
    wrapped = '{"translations":{"1":"早安","2":"晚安"}}'
    blocks = [
        TranslationBlock(id="u1", original_text="おはよう"),
        TranslationBlock(id="u2", original_text="おやすみ"),
    ]
    aligned = align_translations_to_blocks(parse_llm_json_response(wrapped), blocks, compact_key_mode=True)
    assert [b.translated_text for b in aligned] == ["早安", "晚安"]

    colon_plain = "1: 你好\n2: 再见"
    blocks2 = [
        TranslationBlock(id="u3", original_text="こんにちは"),
        TranslationBlock(id="u4", original_text="さようなら"),
    ]
    aligned2 = align_translations_to_blocks(parse_llm_json_response(colon_plain), blocks2, compact_key_mode=True)
    assert [b.translated_text for b in aligned2] == ["你好", "再见"]


def test_estimate_compact_max_tokens_bounds_and_reasoning_bypass():
    short_blks = [TranslationBlock(id="1", original_text="う…")]
    assert estimate_compact_max_tokens(short_blks, "qwen3.8:9b") == 256

    med_blks = [TranslationBlock(id=str(i), original_text="これはテストの台詞です。") for i in range(15)]
    est = estimate_compact_max_tokens(med_blks, "qwen3.8:9b")
    assert 500 <= est <= 4096

    # Reasoning models must not be clamped by compact max_tokens
    assert estimate_compact_max_tokens(med_blks, "deepseek-reasoner") is None
    assert estimate_compact_max_tokens(med_blks, "deepseek-r1:14b") is None
    assert estimate_compact_max_tokens(med_blks, "o3-mini") is None


def test_local_ollama_chat_request_bounds_num_ctx_and_extracts_response():
    from app.core.translation.base import (
        is_local_ollama_endpoint,
        build_local_ollama_chat_request,
        extract_chat_response_text,
    )

    assert is_local_ollama_endpoint("http://127.0.0.1:11434/v1") is True
    assert is_local_ollama_endpoint("http://localhost:11434/v1/chat/completions") is True
    assert is_local_ollama_endpoint("https://api.openai.com/v1") is False

    url, body = build_local_ollama_chat_request(
        "http://127.0.0.1:11434/v1/chat/completions",
        "eriktonon/qwen3.8-uncensored:9b",
        [{"role": "user", "content": "[1] おはよう"}],
        temperature=0.3,
        max_tokens=256,
    )
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["num_ctx"] == 4096
    assert body["options"]["num_predict"] == 256
    assert extract_chat_response_text({"message": {"content": '{"1":"早安"}'}}) == '{"1":"早安"}'
    assert extract_chat_response_text({"choices": [{"message": {"content": '{"1":"早安"}'}}]}) == '{"1":"早安"}'

    # Non-Qwen3 models should not have forced think=False; explicit override respected
    _, llama_body = build_local_ollama_chat_request(
        "http://127.0.0.1:11434/v1", "llama3:8b", [{"role": "user", "content": "hi"}], 0.3, 128
    )
    assert "think" not in llama_body
    _, override_body = build_local_ollama_chat_request(
        "http://127.0.0.1:11434/v1",
        "huihui_ai/qwen3-abliterated:14b",
        [{"role": "user", "content": "hi"}],
        0.3,
        128,
        extra_params={"think": True},
    )
    assert override_body["think"] is True


def test_local_ollama_ja_en_model_routing_and_fallback(monkeypatch):
    from app.core.translation import base as tbase

    # Simulate both target models installed locally
    monkeypatch.setattr(
        tbase,
        "_get_installed_ollama_models",
        lambda _ep: {"sakura-14b-qwen3:latest", "huihui_ai/qwen3-abliterated:14b"},
    )
    ja_blks = [TranslationBlock(id="1", original_text="こんにちは、あやかちゃん！")]
    en_blks = [TranslationBlock(id="1", original_text="WHAT THE HELL DO YOU MEAN?!")]

    assert tbase.resolve_local_ollama_model("any-model", "japan", ja_blks, "http://127.0.0.1:11434/v1") == "sakura-14b-qwen3"
    assert tbase.resolve_local_ollama_model("any-model", "en", en_blks, "http://127.0.0.1:11434/v1") == "huihui_ai/qwen3-abliterated:14b"
    assert tbase.resolve_local_ollama_model("any-model", "auto", ja_blks, "http://127.0.0.1:11434/v1") == "sakura-14b-qwen3"
    assert tbase.resolve_local_ollama_model("any-model", "auto", en_blks, "http://127.0.0.1:11434/v1") == "huihui_ai/qwen3-abliterated:14b"

    # If target model is not installed locally, fall back gracefully to configured installed model
    monkeypatch.setattr(tbase, "_get_installed_ollama_models", lambda _ep: {"qwen2.5:7b"})
    assert tbase.resolve_local_ollama_model("qwen2.5:7b", "japan", ja_blks, "http://127.0.0.1:11434/v1") == "qwen2.5:7b"


def test_local_ollama_provider_routes_ja_to_sakura_and_en_to_qwen3_fansub(monkeypatch):
    from types import SimpleNamespace
    from app.core.config import LOCAL_FANSUB_SYSTEM_PROMPT
    from app.core.translation import base as tbase
    from app.core.translation import openai_provider as oai_mod

    monkeypatch.setattr(
        tbase,
        "_get_installed_ollama_models",
        lambda _ep: {"sakura-14b-qwen3:latest", "huihui_ai/qwen3-abliterated:14b"},
    )

    captured = []

    def fake_http(**kwargs):
        payload = kwargs["json_payload"]
        captured.append((kwargs["url"], payload))
        if payload["model"] == "sakura-14b-qwen3":
            # First call with 2 blocks simulates a 1-line merge -> triggers binary split recovery!
            user_txt = payload["messages"][1]["content"]
            src_lines = [ln for ln in user_txt.split("：\n", 1)[1].splitlines() if ln.strip()]
            if len(src_lines) == 2:
                return SimpleNamespace(json=lambda: {"message": {"content": "合并成了一行"}})
            return SimpleNamespace(json=lambda: {"message": {"content": f"樱译:{src_lines[0]}"}})
        return SimpleNamespace(json=lambda: {"message": {"content": '{"1":"你搞什么鬼！？"}'}})

    monkeypatch.setattr(oai_mod, "execute_http_request_with_retry", fake_http)

    prov = oai_mod.OpenAIProvider(
        ProviderConfig(
            provider_name="openai",
            api_key="ollama",
            model="eriktonon/qwen3.8-uncensored:9b",
            endpoint="http://127.0.0.1:11434/v1",
        )
    )

    # 1. Japanese blocks -> sakura-14b-qwen3 + Sakura line protocol + think=False + mismatch binary split
    ja_out = prov.translate_text_blocks(
        [
            TranslationBlock(id="j1", original_text="おはよう"),
            TranslationBlock(id="j2", original_text="ありがとう"),
        ],
        source_lang="japan",
        target_lang="简体中文",
    )
    assert [b.translated_text for b in ja_out] == ["樱译:おはよう", "樱译:ありがとう"]
    assert captured[0][0] == "http://127.0.0.1:11434/api/chat"
    assert captured[0][1]["model"] == "sakura-14b-qwen3"
    assert captured[0][1]["think"] is False
    assert "轻小说翻译模型" in captured[0][1]["messages"][0]["content"]

    # 2. English blocks -> huihui_ai/qwen3-abliterated:14b + LOCAL_FANSUB_SYSTEM_PROMPT + think=False
    captured.clear()
    en_out = prov.translate_text_blocks(
        [TranslationBlock(id="e1", original_text="What are you doing!?")],
        source_lang="en",
        target_lang="简体中文",
    )
    assert en_out[0].translated_text == "你搞什么鬼！？"
    assert len(captured) == 1
    assert captured[0][1]["model"] == "huihui_ai/qwen3-abliterated:14b"
    assert captured[0][1]["think"] is False
    assert LOCAL_FANSUB_SYSTEM_PROMPT in captured[0][1]["messages"][0]["content"]


def test_translate_pages_batches_consecutive_pages_and_repairs_dropped_block():
    calls: List[dict] = []

    class MockBatchProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(
            self,
            blocks: List[TranslationBlock],
            source_lang: str,
            target_lang: str,
            context: Optional[TranslationContext] = None,
            progress_callback: Optional[Callable[[int, str], None]] = None,
        ) -> List[TranslationBlock]:
            calls.append({
                "count": len(blocks),
                "boundaries": list(context.page_boundaries) if context and context.page_boundaries else None,
                "originals": [b.original_text for b in blocks],
            })
            # On the first multi-page call, intentionally drop block index 2 (simulate LLM omission)
            if len(calls) == 1:
                for i, b in enumerate(blocks):
                    b.translated_text = b.original_text if i == 2 else f"译:{b.original_text}"
            else:
                for b in blocks:
                    b.translated_text = f"补译:{b.original_text}"
            return blocks

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_multipage", MockBatchProvider)
    mgr.set_active_provider("mock_multipage", ProviderConfig(provider_name="mock_multipage", api_key="sk-ok"))

    pages = [
        [{"id": "p1_1", "original_text": "おはよう", "translated_text": ""},
         {"id": "p1_2", "original_text": "元気？", "translated_text": ""}],
        [{"id": "p2_1", "original_text": "ありがとう", "translated_text": ""}],
        [{"id": "p3_1", "original_text": "さようなら", "translated_text": ""}],
    ]
    res = mgr.translate_pages(pages, source_lang="japan", target_lang="简体中文", max_pages_per_batch=4, max_blocks_per_batch=20)

    # Call 1: single batched call covering all 3 pages (boundaries [2, 1, 1])
    # Call 2: targeted repair for ONLY the single dropped Japanese block ("ありがとう")
    assert len(calls) == 2
    assert calls[0]["count"] == 4
    assert calls[0]["boundaries"] == [2, 1, 1]
    assert calls[1]["count"] == 1
    assert calls[1]["originals"] == ["ありがとう"]

    assert res[0][0]["translated_text"] == "译:おはよう"
    assert res[0][1]["translated_text"] == "译:元気？"
    assert res[1][0]["translated_text"] == "补译:ありがとう"
    assert res[2][0]["translated_text"] == "译:さようなら"


def test_translate_pages_falls_back_per_page_on_batch_error():
    seen_counts: List[int] = []

    class FlakyBatchProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang, target_lang, context=None, progress_callback=None):
            seen_counts.append(len(blocks))
            if len(blocks) > 2:
                raise RuntimeError("simulated multi-page timeout")
            for b in blocks:
                b.translated_text = f"OK:{b.original_text}"
            return blocks

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_flaky_batch", FlakyBatchProvider)
    mgr.set_active_provider("mock_flaky_batch", ProviderConfig(provider_name="mock_flaky_batch", api_key="sk-ok"))

    pages = [
        [TranslationBlock(id="a1", original_text="こんにちは"), TranslationBlock(id="a2", original_text="世界")],
        [TranslationBlock(id="b1", original_text="さようなら")],
    ]
    res = mgr.translate_pages(pages, source_lang="japan", target_lang="简体中文")
    # First tried combined 3-block call -> failed -> isolated into 2-block page 1 + 1-block page 2
    assert seen_counts == [3, 2, 1]
    assert res[0][0].translated_text == "OK:こんにちは"
    assert res[1][0].translated_text == "OK:さようなら"


@patch("app.core.pipeline.batch_worker.OCREngine")
@patch("app.core.pipeline.batch_worker.InpaintEngine")
@patch("app.core.pipeline.batch_worker.TypographyEngine")
def test_batch_worker_windows_multiple_pages_into_single_llm_call(
    mock_typo_cls, mock_inpaint_cls, mock_ocr_cls
):
    tmp_dir = tempfile.mkdtemp(prefix="amt_multipage_batch_")
    try:
        page_paths = []
        for i in range(1, 5):
            p = os.path.join(tmp_dir, f"page_{i:03d}.png")
            safe_cv2_imwrite(p, np.zeros((80, 80, 3), dtype=np.uint8), ext=".png")
            page_paths.append(p)
        export_dir = os.path.join(tmp_dir, "export")
        os.makedirs(export_dir, exist_ok=True)

        ocr_counter = {"n": 0}
        mock_ocr = MagicMock()
        def _fake_ocr(_img):
            ocr_counter["n"] += 1
            n = ocr_counter["n"]
            return [
                {"id": f"p{n}_a", "original_text": f"こんにちは{n}", "translated_text": "", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40},
                {"id": f"p{n}_b", "original_text": f"ありがとう{n}", "translated_text": "", "xmin": 50, "ymin": 10, "xmax": 80, "ymax": 40},
            ]
        mock_ocr.detect_and_recognize.side_effect = _fake_ocr
        mock_ocr_cls.return_value = mock_ocr

        mock_inpaint = MagicMock()
        mock_inpaint.inpaint.return_value = np.zeros((80, 80, 3), dtype=np.uint8)
        mock_inpaint_cls.return_value = mock_inpaint

        mock_typo = MagicMock()
        mock_typo.render_translations.return_value = np.ones((80, 80, 3), dtype=np.uint8) * 180
        mock_typo_cls.return_value = mock_typo

        llm_calls: List[int] = []

        class CountingProvider(BaseTranslationProvider):
            def supports_vision(self):
                return False

            def translate_text_blocks(self, blocks, source_lang, target_lang, context=None, progress_callback=None):
                llm_calls.append(len(blocks))
                for b in blocks:
                    b.translated_text = f"译文_{b.id}"
                return blocks

            def test_connection(self):
                return None

        real_mgr = TranslationManager()
        TranslationManager.register_provider("mock_window_prov", CountingProvider)

        items = [{"id": f"it_{i}", "path": p} for i, p in enumerate(page_paths)]
        cfg = {
            "ocr_engine": "easyocr",
            "provider": "mock_window_prov",
            "api_key": "sk-test",
            "source_lang": "japan",
            "target_lang": "简体中文",
            "translate_batch_pages": 4,
            "translate_batch_max_blocks": 20,
        }

        completed = []
        with patch("app.core.pipeline.batch_worker.TranslationManager.get_instance", return_value=real_mgr):
            worker = BatchWorker(items, cfg, export_dir=export_dir)
            worker.sig_item_completed.connect(lambda iid, res: completed.append((iid, res)))
            worker.run()

        # All 4 pages (8 blocks total) must have been translated in ONE batched LLM call!
        assert llm_calls == [8]
        assert len(completed) == 4
        cache_mgr = get_cache_manager()
        for idx, p in enumerate(page_paths, 1):
            c = cache_mgr.load_page_cache(p, load_images=False)
            assert len(c["blocks"]) == 2
            by_id = {b.id: b.translated_text for b in c["blocks"]}
            assert by_id[f"p{idx}_a"] == f"译文_p{idx}_a"
            assert by_id[f"p{idx}_b"] == f"译文_p{idx}_b"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_translation_prompts_and_max_tokens_collapse_runaway_ocr_repetitions():
    from app.core.translation.base import build_sakura_messages, estimate_compact_max_tokens

    runaway_blocks = [
        TranslationBlock(id="1", original_text="いや" + "あ" * 300),
        TranslationBlock(id="2", original_text="あ" + "ー" * 300),
        TranslationBlock(id="3", original_text="．" * 200),
        TranslationBlock(id="4", original_text="えへ" * 120),
    ]

    user_msg = PromptTemplates.build_text_user_message(
        runaway_blocks, source_lang="japan", target_lang="简体中文", compact_keys=True
    )
    assert "[1] いやあああ" in user_msg
    assert "[2] あーーー" in user_msg
    assert "[3] ……" in user_msg
    assert "[4] えへえへ" in user_msg
    assert "あ" * 10 not in user_msg

    sakura_msgs = build_sakura_messages(runaway_blocks)
    assert "いやあああ\nあーーー\n……\nえへえへ" in sakura_msgs[1]["content"]

    # Collapsed token budget must stay tight (not blown up to 4096 by 1000+ repeated chars)
    max_tok = estimate_compact_max_tokens(runaway_blocks, model="sakura-14b-qwen3")
    assert max_tok is not None and max_tok < 400
