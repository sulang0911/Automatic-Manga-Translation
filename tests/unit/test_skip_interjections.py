"""
tests/unit/test_skip_interjections.py
Unit tests verifying configurable skip-interjections (default ON: skip pure interjections/symbols,
translate dialogue only) across classifier, config, translation, inpaint, typography, and Settings UI.
"""
import sys
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.core.models import StyleConfig, TranslationBlock
from app.core.pipeline.utils import (
    extract_skip_interjections,
    is_block_ignored_interjection,
    is_interjection_text,
    partition_render_blocks,
)
from app.core.translation import ProviderConfig, TranslationManager
from app.core.translation.base import BaseTranslationProvider
from app.core.typography.engine import TypographyEngine
from desktop.core.config_manager import DEFAULT_CONFIG
from desktop.core.inpaint_engine import InpaintEngine
from desktop.core.translation_engine import TranslationEngine


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


@pytest.mark.parametrize("text", [
    # Pure punctuation / symbols / sokuon
    "……", "．．．", "！？", "？！", "？", "！", "！！！", "ーーー", "～～～", "♥", "っ．．．", "ッ", "＞＞",
    # Single Japanese interjection kana + optional elongations/symbols
    "あ", "あっ", "あー", "あぁっ！", "あああっ！！", "あ……♥",
    "ん", "んっ", "んっ…", "んぅ♥", "は", "はっ．．．", "はーっ",
    "ふ", "ふっ…", "ふぅ…", "え", "えっ！？", "え？", "おっ！", "うっ", "くっ…",
    "ひっ！", "ちっ", "ぐっ", "へ？", "ほぉ", "むぅ", "わっ！", "ど",
    # Multi-kana pure breaths / moans / laughs / compound interjections
    "ハアッ．．．", "はぁっ……", "ハァッ！！", "はぁ… はぁ…", "あっ… んっ♥",
    "きゃあ！", "うわぁ", "ハハハ", "ふふふ", "ちゅっ", "どき", "ピクッ", "うん…",
    # Chinese pure modal interjections
    "啊！", "嗯……", "唔！", "哈？", "哈哈", "呵呵", "嘿嘿", "唉……", "嘶——", "哎呀！",
    # Korean pure interjections
    "헉!", "앗...", "하아...", "ㅋㅋㅋ", "ㅎㅎ",
    # English pure interjections
    "Ah!", "Aaaah!!", "Oh...", "Uh...", "Mmm...", "Hmph!", "Ugh!", "Huh?", "Haha!", "Eek!", "Shhh...", "Zzz",
])
def test_is_interjection_text_detects_interjections(text):
    assert is_interjection_text(text) is True, f"Expected interjection: {text!r}"


@pytest.mark.parametrize("text", [
    "", "   ",
    # Short genuine Japanese dialogue (kana and kanji)
    "はい", "はい！", "いいよ", "いい！", "パパ！", "いやだ", "ダメッ！！", "まって…",
    "それは、", "えっと…", "えーっと…", "あれ…？", "じゃあ…", "でも", "すき…",
    "そ、にっ", "〜っまっ", "なるほど…",
    "何！？", "誰？", "嘘！", "待っ…", "本当！？", "俺の", "私も", "違う", "好！",
    "真くん…", "宮篠さん", "今日はいい天気ですね",
    # Short genuine Chinese / English / numeric dialogue
    "好。", "不行！", "等等", "谁？", "什么？", "是我", "100%", "30", "3",
    "I...", "No!", "Yes!", "Stop!", "Wait...", "Hey!", "Okay.", "Hello",
])
def test_is_interjection_text_preserves_dialogue(text):
    assert is_interjection_text(text) is False, f"Dialogue wrongly flagged as interjection: {text!r}"


def test_default_config_skips_interjections_by_default():
    assert StyleConfig().skip_interjections is True
    assert AppConfig().style.skip_interjections is True
    assert DEFAULT_CONFIG["skip_interjections"] is True
    assert extract_skip_interjections({}) is True
    assert extract_skip_interjections({"style": {"skip_interjections": False}}) is False
    assert extract_skip_interjections({"skip_interjections": False}) is False
    assert extract_skip_interjections(StyleConfig(skip_interjections=False)) is False


def test_force_erase_overrides_interjection_skip():
    blk_skip = TranslationBlock(id="b1", original_text="あっ…")
    blk_force = TranslationBlock(id="b2", original_text="あっ…", force_erase=True)
    assert is_block_ignored_interjection(blk_skip, True) is True
    assert is_block_ignored_interjection(blk_skip, False) is False
    assert is_block_ignored_interjection(blk_force, True) is False


class _RecordingMockProvider(BaseTranslationProvider):
    def __init__(self):
        super().__init__(ProviderConfig(provider_name="mock", api_key="k", model="m"))
        self.seen_originals = []

    def translate_text_blocks(self, blocks, source_lang="auto", target_lang="简体中文", context=None, progress_callback=None):
        for b in blocks:
            self.seen_originals.append(b.original_text)
            b.translated_text = f"译:{b.original_text}"
        return blocks

    def test_connection(self):
        return True, "ok"

    def supports_vision(self) -> bool:
        return False


def test_translation_manager_and_engine_skip_interjections_toggle():
    mgr = TranslationManager()
    prov = _RecordingMockProvider()
    mgr._providers["mock_interj"] = lambda _cfg: prov
    mgr.set_active_provider("mock_interj", ProviderConfig(provider_name="mock_interj", api_key="k", model="m"))

    raw = [
        {"id": "1", "original_text": "あっ…", "xmin": 10, "ymin": 10, "xmax": 20, "ymax": 30},
        {"id": "2", "original_text": "！？", "xmin": 25, "ymin": 10, "xmax": 35, "ymax": 30},
        {"id": "3", "original_text": "本当に大丈夫？", "xmin": 40, "ymin": 10, "xmax": 60, "ymax": 30},
    ]

    # Enabled (skip interjections): only dialogue sent to provider
    res_skip = mgr.translate(raw, skip_interjections=True)
    assert prov.seen_originals == ["本当に大丈夫？"]
    by_id = {b["id"]: b["translated_text"] for b in res_skip}
    assert by_id["1"] == ""
    assert by_id["2"] == ""
    assert by_id["3"] == "译:本当に大丈夫？"

    # Disabled (translate everything): all 3 blocks sent to provider
    prov.seen_originals.clear()
    res_all = mgr.translate(raw, skip_interjections=False)
    assert len(prov.seen_originals) == 3
    assert all(b["translated_text"] for b in res_all)

    # Multi-page translate_pages respects skip_interjections
    prov.seen_originals.clear()
    res_pages = mgr.translate_pages([raw, raw], skip_interjections=True)
    assert prov.seen_originals == ["本当に大丈夫？", "本当に大丈夫？"]
    p0_by_id = {b["id"]: b["translated_text"] for b in res_pages[0]}
    p1_by_id = {b["id"]: b["translated_text"] for b in res_pages[1]}
    assert p0_by_id["1"] == ""
    assert p1_by_id["3"] == "译:本当に大丈夫？"

    # Legacy desktop TranslationEngine demo mode respects skip_interjections
    d_eng = TranslationEngine(provider="openai", api_key="", model="gpt-4o-mini")
    d_blocks = [
        {"id": "a", "original_text": "はぁっ…"},
        {"id": "b", "original_text": "おはよう！"},
    ]
    d_out = d_eng.translate_blocks(d_blocks, skip_interjections=True)
    assert d_out[0]["translated_text"] == ""
    assert d_out[1]["translated_text"] == "【译】おはよう！"


def test_inpaint_partition_and_typography_respect_skip_interjections():
    # White canvas with dark stroke drawn inside the interjection box & dialogue box
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    img[40:80, 40:80] = 0    # Interjection ink at (10..30%, 10..30%)
    img[160:200, 160:200] = 0  # Dialogue ink at (50..70%, 50..70%)

    b_interj = TranslationBlock(
        id="i1", xmin=10.0, ymin=10.0, xmax=30.0, ymax=30.0,
        original_text="あっ！", translated_text="啊！",
    )
    b_dialog = TranslationBlock(
        id="d1", xmin=50.0, ymin=50.0, xmax=75.0, ymax=75.0,
        original_text="本当に？", translated_text="真的吗？",
    )

    active, ignored = partition_render_blocks([b_interj, b_dialog], skip_interjections=True)
    assert [b.id for b in active] == ["d1"]
    assert [b.id for b in ignored] == ["i1"]

    active_off, ignored_off = partition_render_blocks([b_interj, b_dialog], skip_interjections=False)
    assert len(active_off) == 2 and len(ignored_off) == 0

    # Inpaint with skip_interjections=True leaves interjection pixels untouched
    inp = InpaintEngine(mode="opencv_telea")
    erased = inp.inpaint(img, [b_interj.to_dict(), b_dialog.to_dict()], skip_interjections=True)
    assert np.array_equal(erased[40:80, 40:80], img[40:80, 40:80])

    # TypographyEngine with skip_interjections=True (default) must NOT draw inside interjection box
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    out_skip = TypographyEngine().render_page(blank, [b_interj], StyleConfig(skip_interjections=True))
    assert np.all(out_skip == 255)
    out_keep = TypographyEngine().render_page(blank, [b_interj], StyleConfig(skip_interjections=False))
    assert not np.all(out_keep == 255)


def test_settings_and_page_style_dialog_skip_interjections_toggle(qapp, tmp_path, monkeypatch):
    from app.ui.settings.page_style_dialog import PageStyleDialog
    from app.ui.settings.settings_dialog import SettingsDialog

    app_cfg = AppConfig()
    orig_save = app_cfg.save
    monkeypatch.setattr(app_cfg, "save", lambda _path: orig_save(str(tmp_path / "desktop_config.json")))

    dlg = SettingsDialog(config=app_cfg)
    assert dlg.skip_interjections_cb.isChecked() is True
    dlg.skip_interjections_cb.setChecked(False)
    dlg._on_save()
    assert dlg.config.style.skip_interjections is False

    # Reload persisted JSON and confirm False round-trips
    reloaded = AppConfig.load(str(tmp_path / "desktop_config.json"))
    assert reloaded.style.skip_interjections is False

    # Per-page PageStyleDialog inherits & overrides cleanly
    pdlg = PageStyleDialog({"id": "p1", "path": "p1.png"}, StyleConfig(skip_interjections=True))
    assert pdlg.skip_interjections_cb.isChecked() is True
    pdlg.override_cb.setChecked(True)
    pdlg.skip_interjections_cb.setChecked(False)
    pdlg._on_apply()
    assert pdlg.applied_style is not None
    assert pdlg.applied_style.skip_interjections is False
