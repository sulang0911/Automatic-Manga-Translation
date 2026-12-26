"""
tests/unit/test_in_scene_prop_skip.py
Unit tests for skipping in-scene printed props (tables, questionnaires, forms, and held book pages)
across OCR, translation, inpainting, and render partitioning without touching genuine speech bubbles.
"""
import numpy as np
from unittest.mock import MagicMock

from app.core.models import TranslationBlock
from app.core.pipeline.utils import (
    detect_in_scene_prop_block_indices,
    partition_render_blocks,
)
from app.core.translation import BaseTranslationProvider, ProviderConfig, TranslationManager
from desktop.core.inpaint_engine import InpaintEngine


def _blk(
    text: str,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    *,
    direction: str = "vertical",
    angle: float = 0.0,
    font_size_pct: float = 2.0,
    line_count: int = 1,
    polygon=None,
    force_erase: bool = False,
    btype: str = "bubble",
):
    return {
        "id": f"b_{xmin}_{ymin}",
        "original_text": text,
        "translated_text": "",
        "xmin": xmin,
        "ymin": ymin,
        "xmax": xmax,
        "ymax": ymax,
        "direction": direction,
        "angle": angle,
        "font_size_pct": font_size_pct,
        "line_count": line_count,
        "polygon": polygon,
        "force_erase": force_erase,
        "type": btype,
    }


def _vertical_dialogue_context():
    return [
        _blk("お邪魔しまーす", 84.8, 5.4, 86.7, 13.8, font_size_pct=1.92),
        _blk("俺の部屋に", 73.3, 12.5, 76.0, 21.3, font_size_pct=2.68),
        _blk("荷物ここでいいかな", 46.2, 11.6, 49.9, 16.8, font_size_pct=1.75, line_count=2),
        _blk("早速だけどこれ書いてくださいっ", 31.8, 82.2, 36.5, 94.8, font_size_pct=2.35, line_count=2),
    ]


def test_oblique_held_questionnaire_skipped_while_keeping_dialogue_and_force_erase():
    dialogue = _vertical_dialogue_context()
    prop_blocks = [
        _blk("連絡先を聞き出す行為 ●店外デートの要求", 61.3, 89.2, 71.2, 96.7, angle=-50.0, font_size_pct=0.84, line_count=3),
        _blk("優しいお姉さんに甘いイタズラ ●口内で( ●パイズリで(", 36.8, 68.5, 77.0, 97.5, angle=-40.8, font_size_pct=1.10, line_count=3),
        _blk("ご希望のプレイは?(複数回答可)手コキその他(", 45.6, 76.5, 63.9, 89.5, angle=-45.5, font_size_pct=1.55, line_count=2),
        _blk("ロ\n●素股で(", 56.0, 87.9, 61.8, 91.6, angle=-40.6, font_size_pct=2.05, line_count=2),
        _blk("ロ女王様に上から目線で終始支配された", 43.3, 77.7, 54.1, 84.5, angle=-39.0, font_size_pct=0.93, line_count=2),
        # Stray 1-char artifact enclosed inside the held sheet hull
        _blk("旦", 68.3, 77.5, 71.2, 79.0, direction="horizontal", angle=0.0, font_size_pct=2.11),
    ]
    blocks = dialogue + prop_blocks
    flagged = detect_in_scene_prop_block_indices(blocks)
    assert flagged == set(range(len(dialogue), len(blocks)))

    # force_erase=True on a prop block opts that block back in
    blocks_forced = [dict(b) for b in blocks]
    blocks_forced[len(dialogue)]["force_erase"] = True
    flagged_forced = detect_in_scene_prop_block_indices(blocks_forced)
    assert len(dialogue) not in flagged_forced
    assert (len(dialogue) + 1) in flagged_forced


def test_horizontal_table_prop_skipped_but_overlapping_vertical_speech_bubble_preserved():
    dialogue = _vertical_dialogue_context()
    # Real vertical speech bubble drawn right on top of the form (like page 9 'あの…')
    overlap_bubble = _blk("あの…", 88.9, 8.4, 90.9, 11.5, direction="vertical", angle=0.0, font_size_pct=1.74)
    form_blocks = [
        _blk("事前アンケート\nご希望の呼ばれ方", 78.6, 0.2, 98.1, 2.9, direction="horizontal", font_size_pct=1.30, line_count=3),
        _blk("優しいお姉さん、エロい痴女から積極的にリードされ", 80.1, 3.5, 97.7, 5.8, direction="horizontal", font_size_pct=0.42),
        _blk("ご希望のプレイは?", 80.8, 5.7, 92.9, 7.4, direction="horizontal", angle=-4.0, font_size_pct=1.59),
        _blk("ディープキス", 83.7, 7.3, 88.4, 8.1, direction="horizontal", font_size_pct=1.16),
        _blk("足コキ", 94.2, 8.7, 97.1, 9.6, direction="horizontal", angle=-5.7, font_size_pct=1.12),
        _blk("ロ", 91.7, 7.8, 92.5, 8.2, direction="horizontal", font_size_pct=0.65),
        _blk("手コキ", 84.6, 9.3, 87.7, 10.2, direction="horizontal", angle=-5.3, font_size_pct=1.16),
        _blk("ニッシュ", 92.8, 11.0, 98.3, 12.2, direction="horizontal", angle=-5.5, font_size_pct=1.59),
    ]
    blocks = dialogue + [overlap_bubble] + form_blocks
    flagged = detect_in_scene_prop_block_indices(blocks)
    assert len(dialogue) not in flagged  # overlap_bubble ('あの…') MUST be preserved
    assert flagged == set(range(len(dialogue) + 1, len(blocks)))

    active, ignored = partition_render_blocks(blocks, "ignore", skip_interjections=True)
    assert len(active) == len(dialogue) + 1
    assert len(ignored) == len(form_blocks)


def test_tilted_two_page_open_book_and_upright_micro_book_props_skipped():
    # 1) Character holding an open two-page book tilted at +28 degrees
    dialogue = _vertical_dialogue_context()
    book_pages = [
        _blk(
            "第一章 魔法の基礎理論について詳しく解説する本文が続く",
            40.0, 50.0, 52.0, 70.0, direction="vertical", angle=28.0, font_size_pct=1.15, line_count=4,
        ),
        _blk(
            "第二節 実践的な詠唱手順と魔力制御の注意点を確認する",
            54.0, 48.0, 66.0, 68.0, direction="vertical", angle=26.5, font_size_pct=1.10, line_count=4,
        ),
    ]
    flagged_book = detect_in_scene_prop_block_indices(dialogue + book_pages)
    assert flagged_book == {4, 5}

    # 2) Upright micro-print vertical book/newspaper inside a panel
    micro_book = [
        _blk("本日の新聞記事一覧はこちら", 50.0, 50.0, 52.0, 62.0, direction="vertical", font_size_pct=0.80),
        _blk("市内中心部で新たな計画が発表", 53.0, 50.0, 55.0, 62.0, direction="vertical", font_size_pct=0.82),
        _blk("関係者は今後の動向を注視", 56.0, 50.0, 58.0, 62.0, direction="vertical", font_size_pct=0.78),
        _blk("詳細は明日の朝刊にて掲載", 59.0, 50.0, 61.0, 62.0, direction="vertical", font_size_pct=0.81),
    ]
    flagged_micro = detect_in_scene_prop_block_indices(dialogue + micro_book)
    assert flagged_micro == {4, 5, 6, 7}


def test_no_false_positives_on_afterword_english_comic_or_tilted_shout_bubbles():
    # 1) Full-page horizontal Japanese afterword (no vertical dialogue bubbles)
    afterword = [
        _blk("最後までお読みいただき、ありがとうございます。", 15.0, 15.0, 85.0, 19.0, direction="horizontal", font_size_pct=1.9),
        _blk("前作から随分と間が空いてしまいました。", 15.0, 25.0, 85.0, 29.0, direction="horizontal", font_size_pct=1.9),
        _blk("次回作は早めに届けられるよう頑張ります。", 15.0, 35.0, 85.0, 39.0, direction="horizontal", font_size_pct=2.1),
        _blk("それでは、良いお年を！", 15.0, 45.0, 60.0, 49.0, direction="horizontal", font_size_pct=1.85),
    ]
    assert detect_in_scene_prop_block_indices(afterword) == set()

    # 2) Normal horizontal English comic page
    en_comic = [
        _blk("Hey, wait up for me!", 10.0, 10.0, 40.0, 18.0, direction="horizontal", font_size_pct=2.1),
        _blk("I told you we are already late!", 55.0, 12.0, 88.0, 20.0, direction="horizontal", font_size_pct=2.0),
        _blk("Fine, let's hurry then.", 12.0, 40.0, 42.0, 48.0, direction="horizontal", font_size_pct=2.0),
        _blk("Don't forget your bag!", 58.0, 42.0, 86.0, 50.0, direction="horizontal", font_size_pct=2.1),
    ]
    assert detect_in_scene_prop_block_indices(en_comic) == set()

    # 3) Tilted large shout dialogue bubbles scattered across panels
    tilted_shouts = _vertical_dialogue_context() + [
        _blk("きもちいいっ！", 10.0, 30.0, 16.0, 46.0, direction="vertical", angle=-18.0, font_size_pct=3.1),
        _blk("人の心がないのかっ", 45.0, 40.0, 55.0, 58.0, direction="vertical", angle=-25.0, font_size_pct=4.5),
        _blk("もっと奥までっ！", 70.0, 60.0, 80.0, 76.0, direction="vertical", angle=22.0, font_size_pct=3.8),
    ]
    assert detect_in_scene_prop_block_indices(tilted_shouts) == set()


def test_translation_manager_and_inpaint_engine_preserve_prop_blocks_untouched():
    seen_texts = []

    class RecordingProvider(BaseTranslationProvider):
        def supports_vision(self):
            return False

        def translate_text_blocks(self, blocks, source_lang="ja", target_lang="简体中文", context=None, progress_callback=None):
            for b in blocks:
                seen_texts.append(b.original_text)
                b.translated_text = f"译:{b.original_text}"
            return blocks

        def translate_vision(self, image_bytes, target_lang="简体中文", source_lang=None, progress_callback=None):
            return []

        def test_connection(self):
            return None

    TranslationManager.register_provider("mock_prop_guard", RecordingProvider)
    mgr = TranslationManager()
    mgr.set_active_provider("mock_prop_guard", ProviderConfig(provider_name="mock_prop_guard", api_key="k"))

    dialogue = _vertical_dialogue_context()
    form_blocks = [
        _blk("事前アンケート", 78.6, 0.2, 98.1, 2.9, direction="horizontal", font_size_pct=1.30),
        _blk("ご希望のプレイは?", 80.8, 5.7, 92.9, 7.4, direction="horizontal", angle=-4.0, font_size_pct=1.59),
        _blk("ディープキス", 83.7, 7.3, 88.4, 8.1, direction="horizontal", font_size_pct=1.16),
        _blk("足コキ", 94.2, 8.7, 97.1, 9.6, direction="horizontal", angle=-5.7, font_size_pct=1.12),
        _blk("手コキ", 84.6, 9.3, 87.7, 10.2, direction="horizontal", angle=-5.3, font_size_pct=1.16),
    ]
    page_blocks = dialogue + form_blocks

    res = mgr.translate(page_blocks, source_lang="japan", target_lang="简体中文", skip_interjections=True)
    assert len(seen_texts) == len(dialogue)
    for b in res:
        if b["original_text"] in {fb["original_text"] for fb in form_blocks}:
            assert b["translated_text"] == ""
        else:
            assert b["translated_text"].startswith(("译:", "译："))

    # InpaintEngine must leave prop region pixels 100% untouched (place dialogue on left half away from top-right prop)
    left_dialogue = [
        _blk("お邪魔しまーす", 10.0, 5.4, 13.0, 13.8, font_size_pct=1.92),
        _blk("俺の部屋に", 20.0, 12.5, 23.0, 21.3, font_size_pct=2.68),
        _blk("荷物ここでいいかな", 30.0, 11.6, 34.0, 16.8, font_size_pct=1.75, line_count=2),
        _blk("早速だけどこれ書いてくださいっ", 31.8, 82.2, 36.5, 94.8, font_size_pct=2.35, line_count=2),
    ]
    canvas = np.full((1000, 700, 3), 240, dtype=np.uint8)
    canvas[2:105, 550:690] = (40, 40, 40)  # simulated form print in top-right
    inp = InpaintEngine(mode="opencv")
    erased = inp.inpaint(canvas, left_dialogue + form_blocks, skip_interjections=True)
    assert np.array_equal(erased[2:105, 550:690], canvas[2:105, 550:690])
