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
            user_txt = payload["messages"][-1]["content"]
            src_lines = [ln for ln in user_txt.rsplit("：\n", 1)[1].splitlines() if ln.strip()]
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


def test_cross_page_rolling_context_and_sakura_multiturn_history():
    from app.core.translation.base import build_sakura_messages

    seen_contexts: List[TranslationContext] = []

    class HistorySpyProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            seen_contexts.append(context)
            for b in blocks:
                b.translated_text = f"中译:{b.original_text}"
            return blocks

        def translate_vision(self, image_bytes, target_lang="简体中文", source_lang=None, progress_callback=None):
            return []

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_hist_prov", HistorySpyProvider)
    mgr.set_active_provider("mock_hist_prov", ProviderConfig(provider_name="mock_hist_prov", api_key="k"))

    pages = [
        [TranslationBlock(id="p1", original_text="おはよう")],
        [TranslationBlock(id="p2", original_text="ありがとう")],
    ]
    mgr.translate_pages(pages, source_lang="japan", target_lang="简体中文", max_pages_per_batch=1)
    assert len(seen_contexts) == 2
    assert not seen_contexts[0].recent_history
    assert seen_contexts[1].recent_history == [("おはよう", "中译:おはよう")]
    assert "おはよう => 中译:おはよう" in seen_contexts[1].previous_summary

    # Sakura message builder must emit a prior user/assistant turn when recent_history is present
    sakura_msgs = build_sakura_messages([TranslationBlock(id="x", original_text="じゃあね")], seen_contexts[1])
    assert len(sakura_msgs) == 4
    assert sakura_msgs[1]["role"] == "user" and "おはよう" in sakura_msgs[1]["content"]
    assert sakura_msgs[2]["role"] == "assistant" and sakura_msgs[2]["content"] == "中译:おはよう"
    assert sakura_msgs[3]["role"] == "user" and "じゃあね" in sakura_msgs[3]["content"]


def test_quality_leak_repair_and_postprocessing_cleanup():
    from app.core.pipeline.utils import clean_translation_syntax

    # 1. Mixed EN-in-ZH leak, residual kana leak, think tag, circled compat junk must trigger repair
    assert TranslationManager._needs_verbatim_repair(
        TranslationBlock(id="1", original_text="YOUR PUSSY FEELS AMAZING", translated_text="你的 pussy 感觉好棒"),
        "简体中文",
    )
    assert TranslationManager._needs_verbatim_repair(
        TranslationBlock(id="2", original_text="おまえの番だ", translated_text="轮到你了ション"),
        "简体中文",
    )
    assert TranslationManager._needs_verbatim_repair(
        TranslationBlock(id="3", original_text="い", translated_text="㊀"),
        "简体中文",
    )
    # Glossary term in English/kana must NOT trigger false repair
    assert not TranslationManager._needs_verbatim_repair(
        TranslationBlock(id="4", original_text="SOWING begins now", translated_text="SOWING现在开始了"),
        "简体中文",
        glossary={"SOWING": "SOWING"},
    )

    # 2. clean_translation_syntax strips spurious quotes, circled compat junk, and Traditional Chinese
    assert clean_translation_syntax("“這真是個好遊戲！”", "What a great game!", target_lang="简体中文") == "这真是个好游戏！"
    assert clean_translation_syntax("<think>hmm</think>㊀你好", "こんにちは", target_lang="简体中文") == "你好"
    # Preserves quotes when source actually had quotes
    assert clean_translation_syntax("“你好”", '"Hello"', target_lang="简体中文") == "“你好”"


def test_auto_glossary_extracts_recurring_names_without_overwriting_user_terms():
    class GlossaryMockProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            mapping = {"愛梨": "爱梨", "冴木": "冴木", "Hisui": "翡翠", "Ruri": "琉璃"}
            for b in blocks:
                b.translated_text = mapping.get(b.original_text, b.original_text)
            return blocks

        def translate_vision(self, image_bytes, target_lang="简体中文", source_lang=None, progress_callback=None):
            return []

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_gl_prov", GlossaryMockProvider)
    mgr.set_active_provider("mock_gl_prov", ProviderConfig(provider_name="mock_gl_prov", api_key="k"))
    mgr.set_glossary({"冴木": "用户自定义冴木"})

    pages = [
        [
            TranslationBlock(id="1", original_text="愛梨ちゃんこっち来て"),
            TranslationBlock(id="2", original_text="冴木くんありがとう"),
            TranslationBlock(id="3", original_text="Welcome, Hisui-san and Ruri-chan!"),
        ],
        [
            TranslationBlock(id="4", original_text="愛梨ちゃん可愛いね"),
            TranslationBlock(id="5", original_text="冴木くん待って"),
            TranslationBlock(id="6", original_text="Thank you, Hisui-san, and you too Ruri-chan."),
        ],
    ]
    learned = mgr.extract_auto_glossary(pages, source_lang="auto", target_lang="简体中文")
    assert learned.get("愛梨") == "爱梨"
    assert learned.get("Hisui") == "翡翠"
    assert learned.get("Ruri") == "琉璃"
    # User-provided glossary entry must never be overwritten
    assert mgr._chapter_context.glossary["冴木"] == "用户自定义冴木"


def test_auto_glossary_respects_script_boundaries_and_prolonged_katakana():
    seen_candidates: List[str] = []

    class CandidateCaptureProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            mapping = {"アーニャ": "阿尼亚", "ソフィア": "索菲娅", "ひなた": "日向"}
            for b in blocks:
                seen_candidates.append(b.original_text)
                b.translated_text = mapping.get(b.original_text, b.original_text)
            return blocks

        def translate_vision(self, image_bytes, target_lang="简体中文", source_lang=None, progress_callback=None):
            return []

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_gl_boundary", CandidateCaptureProvider)
    mgr.set_active_provider("mock_gl_boundary", ProviderConfig(provider_name="mock_gl_boundary", api_key="k"))

    pages = [
        [
            TranslationBlock(id="1", original_text="ありがとお母さん、本当のお父さんじゃないとお母さんも困るよ"),
            TranslationBlock(id="2", original_text="もう帰るけど赤ちゃんみたい、ヤバいよ変態さん、たくさんあるね"),
            TranslationBlock(id="3", original_text="そ、ソフィアちゃん！アーニャちゃんも、ひなたちゃんも来て！"),
        ],
        [
            TranslationBlock(id="4", original_text="ありがとお母さん！本当のお父さんにんにサンタさん、しもべさん"),
            TranslationBlock(id="5", original_text="もう帰るけど赤ちゃん、ヤバいよ変態さん、たくさん食べた"),
            TranslationBlock(id="6", original_text="ひなたちゃん、ソフィアちゃんとアーニャちゃん"),
        ],
    ]
    learned = mgr.extract_auto_glossary(pages, source_lang="japan", target_lang="简体中文")
    assert set(seen_candidates) == {"ソフィア", "アーニャ", "ひなた"}
    assert learned == {"ソフィア": "索菲娅", "アーニャ": "阿尼亚", "ひなた": "日向"}


def test_local_ollama_recommended_batch_limits_and_unload(monkeypatch):
    from app.core.translation import base as tbase

    monkeypatch.setattr(
        tbase,
        "_get_installed_ollama_models",
        lambda _ep: {"sakura-14b-qwen3:latest", "huihui_ai/qwen3-abliterated:14b"},
    )
    assert tbase.get_recommended_batch_limits("http://127.0.0.1:11434/v1", "any", "japan", 4, 20, 600) == (2, 18, 500)
    assert tbase.get_recommended_batch_limits("http://127.0.0.1:11434/v1", "any", "en", 4, 20, 600) == (3, 18, 550)
    assert tbase.get_recommended_batch_limits("https://api.openai.com/v1", "gpt-4o", "japan", 4, 20, 600) == (4, 20, 600)

    posted = []
    import requests as req_mod
    from types import SimpleNamespace
    monkeypatch.setattr(req_mod, "get", lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "sakura-14b-qwen3:latest"}]}))
    def fake_post(url, json=None, **kw):
        posted.append((url, json))
        return SimpleNamespace(status_code=200)
    monkeypatch.setattr(req_mod, "post", fake_post)

    assert tbase.unload_local_ollama_model("http://127.0.0.1:11434/v1") is True
    assert posted == [("http://127.0.0.1:11434/api/generate", {"model": "sakura-14b-qwen3:latest", "keep_alive": 0})]


def test_expanded_rolling_history_and_honorific_free_self_reference_glossary():
    from app.core.config import LOCAL_FANSUB_SYSTEM_PROMPT
    from app.core.translation.base import build_sakura_messages

    assert "ハメ撮り" in LOCAL_FANSUB_SYSTEM_PROMPT
    assert "跨气泡" in LOCAL_FANSUB_SYSTEM_PROMPT

    mgr = TranslationManager()
    sample_blocks = [
        TranslationBlock(id=f"b{i}", original_text=f"台詞{i}", translated_text=f"台词{i}")
        for i in range(12)
    ]
    mgr._record_recent_history(sample_blocks)
    assert len(mgr._chapter_context.recent_history) == 10
    summary = mgr._build_rolling_summary("", mgr._chapter_context.recent_history)
    assert "台詞2 => 台词2" in summary and "台詞11 => 台词11" in summary

    sakura_msgs = build_sakura_messages(
        [TranslationBlock(id="cur", original_text="こんにちは")],
        mgr._chapter_context,
    )
    assert len(sakura_msgs[1]["content"].splitlines()) == 9  # header + 8 history lines

    captured: List[str] = []

    class SelfRefProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            mapping = {"いいむ": "莉莉姆", "ミカサ": "三笠"}
            for b in blocks:
                captured.append(b.original_text)
                b.translated_text = mapping.get(b.original_text, b.original_text)
            return blocks

        def translate_vision(self, image_bytes, target_lang="简体中文", source_lang=None, progress_callback=None):
            return []

        def test_connection(self):
            return None

    TranslationManager.register_provider("mock_self_ref", SelfRefProvider)
    mgr.set_active_provider("mock_self_ref", ProviderConfig(provider_name="mock_self_ref", api_key="k"))
    pages = [
        [TranslationBlock(id="1", original_text="もう、いいむ以外見ちゃだめ。ミカサの番だよ。それなのにエッチはダメ")],
        [TranslationBlock(id="2", original_text="いいむ以外でおちんちん勃起せないで！ミカサが来た。それなのにオナニーは")],
        [TranslationBlock(id="3", original_text="いいむが大きくしてあげる。ミカサは強い。それなのにエッチした")],
    ]
    learned = mgr.extract_auto_glossary(pages, source_lang="japan", target_lang="简体中文")
    # Honorific-free katakana names (ミカサ) are captured, while bare hiragana (いいむ) and loanwords are excluded
    assert set(captured) == {"ミカサ"}
    assert learned == {"ミカサ": "三笠"}


def test_auto_glossary_filters_occupations_while_preserving_surnames_like_ide_and_miyashino():
    captured: List[str] = []

    class OccupationFilterProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            mapping = {"井手": "井手", "桜井": "樱井", "宮篠": "宫筱"}
            for b in blocks:
                captured.append(b.original_text)
                b.translated_text = mapping.get(b.original_text, b.original_text)
            return blocks

        def test_connection(self):
            return None

    mgr = TranslationManager()
    TranslationManager.register_provider("mock_occ_filter", OccupationFilterProvider)
    mgr.set_active_provider("mock_occ_filter", ProviderConfig(provider_name="mock_occ_filter", api_key="k"))

    pages = [
        [
            TranslationBlock(id="1", original_text="タクシー運転手さん一番うまい店に連れてって！"),
            TranslationBlock(id="2", original_text="整体師さんと看護師さんが来たよ"),
            TranslationBlock(id="3", original_text="井手さんと桜井さんと宮篠さんはこちらです"),
            TranslationBlock(id="4", original_text="もう、いいむ以外見ちゃだめ"),
        ],
        [
            TranslationBlock(id="5", original_text="運転手さんありがとう"),
            TranslationBlock(id="6", original_text="整体師さん、看護師さんお願いします"),
            TranslationBlock(id="7", original_text="井手さん、桜井さん、宮篠さんまたね"),
            TranslationBlock(id="8", original_text="いいむが待ってるよ"),
        ],
    ]
    learned = mgr.extract_auto_glossary(pages, source_lang="japan", target_lang="简体中文")
    assert set(captured) == {"井手", "桜井", "宮篠"}
    assert learned == {"桜井": "樱井", "宮篠": "宫筱"}


def test_sakura_history_chaining_context_none_non_mutation_and_token_stripping():
    from app.core.translation.base import parse_sakura_line_response, translate_blocks_with_sakura

    # 1. parse_sakura_line_response strips leaked chat template tokens & reasoning tags
    parsed = parse_sakura_line_response("<think>internal</think>第一行<|im_end|>\n<|im_start|>第二行</s><|endoftext|>")
    assert parsed == ["第一行", "第二行"]

    # 2. context=None works cleanly
    seen_calls: List[List[str]] = []

    def fake_req_single(_url, body):
        seen_calls.append([m["content"] for m in body["messages"]])
        return {"message": {"content": "你好"}}

    out_none = translate_blocks_with_sakura(
        [TranslationBlock(id="n1", original_text="おはよう")],
        "http://127.0.0.1:11434/v1",
        "sakura-14b-qwen3",
        None,
        fake_req_single,
    )
    assert out_none[0].translated_text == "你好"

    # 3. page_boundaries fallback + midpoint fallback chain recent_history[-8:] without mutating caller context
    initial_history = [(f"前{i}", f"译前{i}") for i in range(6)]
    caller_ctx = TranslationContext(
        glossary={"宮篠": "宫筱"},
        page_boundaries=[2, 2],
        recent_history=list(initial_history),
    )

    page_split_msgs: List[List[dict]] = []

    def fake_req_page_split(_url, body):
        page_split_msgs.append(body["messages"])
        user_txt = body["messages"][-1]["content"]
        src_lines = [ln for ln in user_txt.rsplit("：\n", 1)[1].splitlines() if ln.strip()]
        if len(src_lines) == 4:
            # Force page_boundaries split
            return {"message": {"content": "合并成一行"}}
        return {"message": {"content": "\n".join(f"译:{ln}<|im_end|>" for ln in src_lines)}}

    blks = [
        TranslationBlock(id="b1", original_text="台詞1"),
        TranslationBlock(id="b2", original_text="台詞2"),
        TranslationBlock(id="b3", original_text="台詞3"),
        TranslationBlock(id="b4", original_text="台詞4"),
    ]
    translate_blocks_with_sakura(blks, "http://127.0.0.1:11434/v1", "sakura-14b-qwen3", caller_ctx, fake_req_page_split)
    assert [b.translated_text for b in blks] == ["译:台詞1", "译:台詞2", "译:台詞3", "译:台詞4"]
    # Caller's recent_history must NEVER be mutated
    assert caller_ctx.recent_history == initial_history
    # Page 2 call (index 2) must see Page 1's translated pairs appended and capped at last 8 turns
    p2_hist_user = page_split_msgs[2][1]["content"]
    p2_hist_asst = page_split_msgs[2][2]["content"]
    assert "台詞1" in p2_hist_user and "台詞2" in p2_hist_user
    assert "译:台詞1" in p2_hist_asst and "译:台詞2" in p2_hist_asst
    assert len(p2_hist_asst.splitlines()) == 8

    # 4. Midpoint binary split chains left-half translations into right-half history ([-8:])
    mid_msgs: List[List[dict]] = []

    def fake_req_midpoint(_url, body):
        mid_msgs.append(body["messages"])
        user_txt = body["messages"][-1]["content"]
        src_lines = [ln for ln in user_txt.rsplit("：\n", 1)[1].splitlines() if ln.strip()]
        if len(src_lines) == 2:
            return {"message": {"content": "合并一行"}}
        return {"message": {"content": f"右半:{src_lines[0]}"}}

    mid_ctx = TranslationContext(recent_history=list(initial_history))
    mid_blks = [TranslationBlock(id="m1", original_text="左句"), TranslationBlock(id="m2", original_text="右句")]
    translate_blocks_with_sakura(mid_blks, "http://127.0.0.1:11434/v1", "sakura-14b-qwen3", mid_ctx, fake_req_midpoint)
    assert [b.translated_text for b in mid_blks] == ["右半:左句", "右半:右句"]
    assert mid_ctx.recent_history == initial_history
    # Right-half call (index 2) must include left-half ("左句" -> "右半:左句") in its history
    assert "左句" in mid_msgs[2][1]["content"]
    assert "右半:左句" in mid_msgs[2][2]["content"]


def test_simplified_chinese_table_punctuation_normalization_and_dot_matrix_noise():
    from app.core.pipeline.utils import (
        classify_spurious_ocr_noise,
        normalize_to_simplified_chinese,
        post_process_translated_text,
    )

    # 1. Traditional -> Simplified keeps 著 in 著:/原著/著作/著名 while converting 看著/等著/著急 & 宮篠/宫筿
    assert normalize_to_simplified_chinese("著:ぶっちぃ") == "著:ぶっちぃ"
    assert normalize_to_simplified_chinese("原著 著作 著名") == "原著 著作 著名"
    assert normalize_to_simplified_chinese("看著 等著 著急 說著") == "看着 等着 着急 说着"
    assert normalize_to_simplified_chinese("宮篠") == "宫筱"
    assert normalize_to_simplified_chinese("宫筿") == "宫筱"

    # 2. post_process_translated_text strips chat tokens, fixes CJK-internal ASCII ','/':' and preserves URLs/times
    assert post_process_translated_text(
        "「这种尺寸,怎么可能进得去」<|im_end|>", "「こんなサイズ…」", target_lang="简体中文"
    ) == "「这种尺寸，怎么可能进得去」"
    assert post_process_translated_text(
        "原著:宫筿,現在12:30访问http://example.com/a,1,000元</s>",
        "原著:宮篠",
        target_lang="简体中文",
    ) == "原著：宫筱，现在12:30访问http://example.com/a,1,000元"

    # 3. classify_spurious_ocr_noise drops dot-matrix QR noise while preserving multi-dot ellipses / normal text
    assert classify_spurious_ocr_noise("•• · · · 。 • • •", 10.0, 10.0, 30.0, 30.0) == "drop"
    assert classify_spurious_ocr_noise("• • • • • •", 10.0, 10.0, 30.0, 30.0) == "drop"
    assert classify_spurious_ocr_noise("……", 10.0, 10.0, 20.0, 20.0) is None
    assert classify_spurious_ocr_noise("......", 10.0, 10.0, 20.0, 20.0) is None
    assert classify_spurious_ocr_noise(". . . .", 10.0, 10.0, 20.0, 20.0) is None
    assert classify_spurious_ocr_noise("・・・・・・", 10.0, 10.0, 20.0, 20.0) is None
    assert classify_spurious_ocr_noise("・ハイ", 10.0, 10.0, 20.0, 20.0) is None

