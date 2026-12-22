"""
tests/unit/test_typography.py
Unit tests for Smart Typography Engine:
- ITU-R BT.709 perceived luminance auto-contrast
- JIS X 4051 Kinsoku Shori line-breaking rules
- Western word-wrapping
- Vertical CJK layout & RTL column ordering
- 10-iteration bisection font auto-fit algorithm (< 0.07px accuracy)
- Headless PIL drawing pipeline
"""
import pytest
import numpy as np
from PIL import Image, ImageFont

from app.core.models import TranslationBlock, StyleConfig, TextDirection
from app.core.typography.stroke_renderer import StrokeRenderer, StrokeStyle
from app.core.typography.line_breaker import LineBreaker, GYOTO_KINSOKU, GYOMATSU_KINSOKU
from app.core.typography.vertical_layout import VerticalLayoutEngine, VERTICAL_GLYPH_MAP
from app.core.typography.auto_fit import AutoFitEngine, LayoutResult
from app.core.typography.engine import TypographyEngine, PilTextMeasurer


def test_bt709_luminance_precision():
    # Pure Green in BT.709 gives 0.7152 * 255 = 182.376
    green_lum = StrokeRenderer.calculate_bt709_luminance(0, 255, 0)
    assert pytest.approx(green_lum, 0.01) == 182.38

    # Pure Red: 0.2126 * 255 = 54.213
    red_lum = StrokeRenderer.calculate_bt709_luminance(255, 0, 0)
    assert pytest.approx(red_lum, 0.01) == 54.21

    # Pure Blue: 0.0722 * 255 = 18.411
    blue_lum = StrokeRenderer.calculate_bt709_luminance(0, 0, 255)
    assert pytest.approx(blue_lum, 0.01) == 18.41

    # White: 255
    white_lum = StrokeRenderer.calculate_bt709_luminance(255, 255, 255)
    assert pytest.approx(white_lum, 0.01) == 255.0


def test_auto_contrast_stroke_selection():
    # Light text (White) -> Dark outline (85% black)
    light_stroke = StrokeRenderer.get_auto_contrast_stroke((255, 255, 255), font_size=24.0)
    assert light_stroke.color_rgba == (0, 0, 0, 217)
    assert pytest.approx(light_stroke.width, 0.01) == 24.0 * 0.06

    # Dark text (Black) -> Light outline (85% white)
    dark_stroke = StrokeRenderer.get_auto_contrast_stroke((10, 10, 10), font_size=24.0)
    assert dark_stroke.color_rgba == (255, 255, 255, 217)

    # Clamping test: font_size = 100 -> stroke width clamped to 3.5px
    large_stroke = StrokeRenderer.get_auto_contrast_stroke((0, 0, 0), font_size=100.0)
    assert large_stroke.width == 3.5

    # Clamping test: font_size = 5 -> stroke width clamped to 0.5px
    small_stroke = StrokeRenderer.get_auto_contrast_stroke((0, 0, 0), font_size=5.0)
    assert small_stroke.width == 0.5


def test_kinsoku_prohibition_sets():
    breaker = LineBreaker()
    # Verify Gyōtō Kinsoku characters
    for char in ["。", "、", "！", "？", "」", "）", "ー", "っ", "…"]:
        assert char in GYOTO_KINSOKU

    # Verify Gyōmatsu Kinsoku characters
    for char in ["「", "『", "（", "《", "“"]:
        assert char in GYOMATSU_KINSOKU


def test_western_word_wrap():
    breaker = LineBreaker()

    class SimpleMeasurer:
        def measure_width(self, text: str, font_size: float) -> float:
            return len(text) * 10.0  # 10px per character

    measurer = SimpleMeasurer()
    # Line width = 75px (can hold at most 7 characters)
    text = "Hello world from manga translation"
    lines = breaker.wrap_text(text, max_width=75.0, font_size=14.0, measurer=measurer)

    # Words should not be split in half
    for line in lines:
        assert line in ["Hello", "world", "from", "manga", "translation"] or len(line) <= 7


def test_vertical_glyph_substitutions():
    for orig, target in [("「", "﹁"), ("」", "﹂"), ("（", "︵"), ("）", "︶"), ("ー", "丨"), ("!?", "⁉")]:
        assert VERTICAL_GLYPH_MAP.get(orig) == target


def test_vertical_column_rtl_ordering():
    engine = VerticalLayoutEngine()
    # 2 columns of vertical text in a 200x200 box
    cols, total_w, max_h = engine.compute_layout(
        text="第一行文字\n第二行文字",
        font_size=20.0,
        box_x=0.0,
        box_y=0.0,
        box_w=200.0,
        box_h=200.0
    )

    assert len(cols) >= 2
    # In Japanese Manga RTL: Column 0 X coordinate > Column 1 X coordinate
    assert cols[0].x_center > cols[1].x_center

    # Verify glyph stacking top-to-bottom: glyph 0 Y < glyph 1 Y
    assert cols[0].glyphs[0].y < cols[0].glyphs[1].y


def test_bisection_auto_fit_convergence():
    engine = AutoFitEngine(min_font_size=6.0, max_font_size=72.0, bisection_iterations=10)

    class MockEvaluator:
        def evaluate(self, text, font_size, max_w, max_h, is_vertical):
            # Text fits if font_size <= 28.5
            fits = font_size <= 28.5
            return LayoutResult(
                fits=fits,
                total_width=font_size * 5.0,
                total_height=font_size * 3.0,
                lines_or_columns=["L1", "L2"],
                font_size=font_size
            )

    evaluator = MockEvaluator()
    res = engine.fit_text(
        text="Test Auto Fit",
        box_w=200.0,
        box_h=200.0,
        is_vertical=False,
        evaluator=evaluator
    )

    # After 10 iterations on [6, 72], resolution is (72 - 6) / 1024 = 0.0645px
    assert res.iterations_run == 10
    assert abs(res.optimal_font_size - 28.5) < 0.15


def test_typography_engine_render_page():
    typ_engine = TypographyEngine()

    # Synthetic canvas (400x400 white)
    img = np.ones((400, 400, 3), dtype=np.uint8) * 255

    block = TranslationBlock.from_pixel_box(
        xmin=50, ymin=50, xmax=350, ymax=200,
        img_width=400, img_height=400,
        original_text="テスト",
        translated_text="自动排版测试",
        direction=TextDirection.HORIZONTAL.value
    )

    rendered = typ_engine.render_page(img, [block])
    assert rendered is not None
    assert rendered.shape == img.shape
    # Some pixels inside the bounding box should now be non-white (drawn text)
    center_crop = rendered[80:150, 100:300]
    assert np.min(center_crop) < 200


def test_typography_engine_render_translations_unpacks_nested_style_config():
    """Verify render_translations handles full config dict with nested style and raw dict blocks."""
    typ_engine = TypographyEngine()
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    raw_blocks = [{
        "id": "b1",
        "original_text": "こんにちは",
        "translated_text": "你好世界",
        "xmin": 10.0,
        "ymin": 10.0,
        "xmax": 80.0,
        "ymax": 80.0,
        "type": "bubble"
    }]
    full_config = {
        "llm": {"provider": "openai"},
        "style": {
            "font_family": "霞鹜文楷",
            "font_size_scale": 1.0,
            "auto_fit_font_size": True
        }
    }

    called_fonts = []
    orig_get_font = typ_engine.get_font
    def spy_get_font(font_family, size):
        called_fonts.append(font_family)
        return orig_get_font(font_family, size)

    typ_engine.get_font = spy_get_font
    rendered = typ_engine.render_translations(img, raw_blocks, full_config)
    assert rendered is not None
    assert rendered.shape == (300, 300, 3)
    assert "霞鹜文楷" in called_fonts


def test_auto_contrast_black_and_white_backgrounds():
    """Verify dark background automatically renders white text and white background renders black text."""
    engine = TypographyEngine()
    cfg = StyleConfig()

    # Black background (黑底)
    black_bg = np.zeros((300, 300, 3), dtype=np.uint8)
    block_black = TranslationBlock(
        id="b_dark",
        original_text="テスト",
        translated_text="黑底白字测试",
        xmin=10.0, ymin=10.0, xmax=60.0, ymax=60.0,
        text_color="#000000"  # Default/accidental black should auto-invert to white
    )
    res_dark = engine.render_page(black_bg, [block_black], cfg)
    crop_dark = res_dark[30:180, 30:180]
    assert np.max(crop_dark) > 200, "Dark background must render bright text (white)"

    # White background (白底)
    white_bg = np.full((300, 300, 3), 255, dtype=np.uint8)
    block_white = TranslationBlock(
        id="b_light",
        original_text="テスト",
        translated_text="白底黑字测试",
        xmin=10.0, ymin=10.0, xmax=60.0, ymax=60.0,
        text_color="#FFFFFF"  # Default/accidental white should auto-invert to black
    )
    res_light = engine.render_page(white_bg, [block_white], cfg)
    crop_light = res_light[30:180, 30:180]
    assert np.min(crop_light) < 50, "Light background must render dark text (black)"


def test_rotated_slanted_typography_rendering():
    """Verify that blocks with an angle/angle_override render rotated text."""
    engine = TypographyEngine()
    cfg = StyleConfig()
    bg = np.full((400, 400, 3), 255, dtype=np.uint8)

    block_tilted = TranslationBlock(
        id="b_tilted",
        original_text="ナナメ",
        translated_text="斜向排版",
        xmin=20.0, ymin=20.0, xmax=60.0, ymax=45.0,
        angle=30.0
    )

    rendered = engine.render_page(bg, [block_tilted], cfg)
    assert rendered is not None
    assert rendered.shape == (400, 400, 3)

    # Text rendered in bounding area
    crop = rendered[80:200, 80:260]
    assert np.min(crop) < 50, "Rotated text should be drawn"


def test_tall_english_column_auto_direction_stays_horizontal():
    """Tall multi-turn horizontal English dialogue column must NOT be flipped to vertical Chinese columns."""
    engine = TypographyEngine()
    cfg = StyleConfig()
    bg = np.full((600, 400, 3), 255, dtype=np.uint8)

    tall_en_col = TranslationBlock(
        id="b_mid_col",
        original_text='(Suk) "Can you be more specific?"\n(Yuna) "I cannot stop it!!"',
        translated_text='(Suk) “你能说得更具体一点吗？”\n(Yuna) “快给我停下来！！”',
        xmin=20.0, ymin=10.0, xmax=50.0, ymax=90.0,  # w=120, h=480 (h > w * 1.5!)
        direction=TextDirection.AUTO.value,
    )

    called_vertical = []
    orig_compute = engine.vertical_layout.compute_layout
    def spy_vertical(*args, **kwargs):
        called_vertical.append(True)
        return orig_compute(*args, **kwargs)
    engine.vertical_layout.compute_layout = spy_vertical

    rendered = engine.render_page(bg, [tall_en_col], cfg)
    assert rendered is not None
    assert called_vertical == [], "Horizontal English column must render horizontally even when h > w * 1.5"


def test_auto_fit_font_scale_shrinks_fitted_size():
    """Verify font_scale < 1.0 scales down the bisection result even when high_bound clamps at max_font_size."""
    auto_fit = AutoFitEngine(min_font_size=8.0, max_font_size=72.0, bisection_iterations=10)

    class MockEvaluator:
        def evaluate(self, text, font_size, max_w, max_h, is_vertical):
            fits = font_size <= 50.0
            return LayoutResult(
                fits=fits,
                total_width=font_size * 5.0,
                total_height=font_size * 3.0,
                lines_or_columns=["L1", "L2"],
                font_size=font_size,
            )

    evaluator = MockEvaluator()
    res_10 = auto_fit.fit_text("Sample", box_w=400.0, box_h=400.0, is_vertical=False, evaluator=evaluator, font_scale=1.0)
    res_08 = auto_fit.fit_text("Sample", box_w=400.0, box_h=400.0, is_vertical=False, evaluator=evaluator, font_scale=0.8)

    assert pytest.approx(res_10.optimal_font_size, abs=0.2) == 50.0
    assert pytest.approx(res_08.optimal_font_size, abs=0.2) == 40.0
    assert res_08.optimal_font_size < res_10.optimal_font_size


def test_short_text_in_large_dialogue_box_respects_resolution_and_max_font_size():
    """Short dialogue inside an oversized box must respect cfg.max_font_size and resolution cap, while SFX stays free."""
    engine = TypographyEngine()
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    orig_fit = engine.auto_fit_engine.fit_text

    recorded_bubble = []
    def spy_fit(*args, **kwargs):
        res = orig_fit(*args, **kwargs)
        recorded_bubble.append(res.optimal_font_size)
        return res

    engine.auto_fit_engine.fit_text = spy_fit
    bubble_block = TranslationBlock(
        id="b_short",
        xmin=20.0, ymin=20.0, xmax=80.0, ymax=80.0,  # 600x600 huge box on 1000x1000 page
        original_text="Stop!!",
        translated_text="住手！！",
        type="bubble",
    )
    engine.render_page(img, [bubble_block], StyleConfig(font_size_scale=0.8, max_font_size=72))
    assert len(recorded_bubble) == 1
    assert recorded_bubble[0] <= 40.0, f"Short bubble on 1000px page should stay proportional, got {recorded_bubble[0]}"

    recorded_sfx = []
    def spy_fit_sfx(*args, **kwargs):
        res = orig_fit(*args, **kwargs)
        recorded_sfx.append(res.optimal_font_size)
        return res

    engine.auto_fit_engine.fit_text = spy_fit_sfx
    sfx_block = TranslationBlock(
        id="sfx_big",
        xmin=20.0, ymin=20.0, xmax=80.0, ymax=80.0,
        original_text="ドカーン！",
        translated_text="轰隆！",
        type="onomatopoeia",
    )
    engine.render_page(img, [sfx_block], StyleConfig(font_size_scale=1.0, max_font_size=72))
    assert len(recorded_sfx) == 1
    assert pytest.approx(recorded_sfx[0], abs=0.5) == 72.0


def test_vertical_bubble_uses_tall_column_height_during_auto_fit():
    """Upright vertical bubble (w=120, h=360) must wrap vertical columns along height=360 rather than swapped width=120."""
    engine = TypographyEngine()
    img = np.full((500, 500, 3), 255, dtype=np.uint8)
    orig_fit = engine.auto_fit_engine.fit_text

    seen_dims = []
    def spy_fit(*args, **kwargs):
        seen_dims.append((kwargs.get("box_w"), kwargs.get("box_h"), kwargs.get("is_vertical")))
        return orig_fit(*args, **kwargs)

    engine.auto_fit_engine.fit_text = spy_fit
    vert_block = TranslationBlock(
        id="v1",
        xmin=10.0, ymin=10.0, xmax=34.0, ymax=82.0,  # w=120, h=360
        original_text="そんな\nこと\nないよ",
        translated_text="才没有那种事呢，别担心啦",
        direction=TextDirection.VERTICAL.value,
        line_count=3,
    )
    engine.render_page(img, [vert_block], StyleConfig(font_size_scale=0.8))
    assert len(seen_dims) == 1
    bw, bh, is_vert = seen_dims[0]
    assert is_vert is True
    assert bw == pytest.approx(120.0, abs=1.0)
    assert bh == pytest.approx(360.0, abs=1.0)


def test_vertical_kinsoku_and_chinese_quotes():
    """Vertical layout maps Chinese curly quotes / fullwidth double punct and enforces Kinsoku Shori."""
    v = VerticalLayoutEngine()
    cols = v.wrap_vertical_columns(
        text="“真的假的！？太棒了。”",
        max_height=20.0 * 1.10 * 5.2,  # 5 chars per column
        font_size=20.0,
    )
    assert len(cols) >= 2
    assert cols[0][0] == "﹁"
    flat = "".join("".join(c) for c in cols)
    assert "⁉" in flat
    assert cols[-1][-1] == "﹂"
    # Gyōtō kinsoku chars must never begin a vertical column
    for col in cols:
        assert col[0] not in ("。", "、", "！", "？", "⁉", "‼", "﹂", "︶")


def test_japanese_oval_bubble_multicolumn_auto_vertical_vs_english_korean():
    """Squarish multi-column Japanese bubble & explicit VERTICAL render vertically RTL; Korean/English stay horizontal."""
    engine = TypographyEngine()
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    calls = []
    orig_compute = engine.vertical_layout.compute_layout

    def spy_compute(*args, **kwargs):
        calls.append(kwargs.get("text") if "text" in kwargs else args[0])
        return orig_compute(*args, **kwargs)

    engine.vertical_layout.compute_layout = spy_compute

    # 1. Squarish 3-column Japanese oval bubble (120x120) -> vertical RTL
    ja_multi = TranslationBlock(
        id="ja_oval", xmin=10.0, ymin=10.0, xmax=40.0, ymax=40.0,
        original_text="そんな\nこと\nないよ",
        translated_text="才没有那种事",
        line_count=3,
        type="bubble",
    )
    # 2. Explicit VERTICAL on square box -> honored for CJK
    explicit_vert = TranslationBlock(
        id="exp_v", xmin=50.0, ymin=10.0, xmax=80.0, ymax=40.0,
        original_text="まさか",
        translated_text="难道说",
        direction=TextDirection.VERTICAL.value,
    )
    # 3. Squarish Korean bubble -> stays horizontal under AUTO
    ko_block = TranslationBlock(
        id="ko_sq", xmin=10.0, ymin=50.0, xmax=40.0, ymax=85.0,
        original_text="정말\n그래요?",
        translated_text="真的吗？",
        line_count=2,
    )
    engine.render_page(img, [ja_multi, explicit_vert, ko_block], StyleConfig(font_size_scale=0.8))
    assert "才没有那种事" in calls
    assert "难道说" in calls
    assert "真的吗？" not in calls







def _collect_fitted_sizes(engine, img, blocks, style):
    from unittest.mock import patch
    recorded = {}
    orig_fit = engine.auto_fit_engine.fit_text

    def spy_fit(*args, **kwargs):
        res = orig_fit(*args, **kwargs)
        recorded[kwargs.get("text", "")] = float(res.optimal_font_size)
        return res

    with patch.object(engine.auto_fit_engine, "fit_text", side_effect=spy_fit):
        engine.render_page(img, blocks, style)
    return recorded


def test_page_level_dialogue_font_size_harmonization():
    from app.core.models import StyleConfig, TranslationBlock
    from app.core.typography.engine import TypographyEngine

    img = np.zeros((2160, 4165, 3), dtype=np.uint8)
    raw = [
        {
            "id": "b0", "type": "bubble", "line_count": 4,
            "xmin": 2.0, "ymin": 2.0, "xmax": 30.5, "ymax": 13.8,
            "original_text": "A naked woman in front of me. Her face covered in tears, saliva, and snot. Sweating profusely, trembling in fear of me.",
            "translated_text": "眼前是一个赤身裸体的女人，满脸泪水与汗水，正因恐惧而瑟瑟发抖。",
        },
        {
            "id": "b1", "type": "bubble", "line_count": 1,
            "xmin": 5.0, "ymin": 17.0, "xmax": 16.2, "ymax": 19.6,
            "original_text": "going to whip her again,",
            "translated_text": "正要再抽她一鞭，",
        },
        {
            "id": "b2", "type": "bubble", "line_count": 2,
            "xmin": 1.5, "ymin": 24.0, "xmax": 20.0, "ymax": 29.8,
            "original_text": "Suddenly... I felt somewhat confused about the woman in front of me.",
            "translated_text": "突然……我对眼前这个女人感到有些困惑。",
        },
        {
            "id": "b3", "type": "bubble", "line_count": 2,
            "xmin": 2.0, "ymin": 63.0, "xmax": 17.2, "ymax": 69.2,
            "original_text": "And yet, she was there not as my doctor, as my... plaything.",
            "translated_text": "然而，她此刻并不是以医生的身份在我面前，而是作为我的……玩物。",
        },
        {
            "id": "b4", "type": "bubble", "line_count": 5,
            "xmin": 43.0, "ymin": 80.0, "xmax": 60.8, "ymax": 94.8,
            "original_text": "What's wrong, are you embarrassed? I guess there's still some shame left in a pervert like you, haha. At first I thought she was disgusting, now I think she's cute.",
            "translated_text": "怎么了，害羞了吗？看来你这种变态也还剩下一点羞耻心嘛，哈哈。起初觉得她恶心，现在却觉得有点可爱。",
        },
    ]
    blocks = [TranslationBlock.from_dict(b) for b in raw]
    engine = TypographyEngine()

    sizes_08 = _collect_fitted_sizes(engine, img, blocks, StyleConfig(font_size_scale=0.8, auto_fit_font_size=True))
    vals_08 = [sizes_08[b["translated_text"]] for b in raw]
    assert max(vals_08) - min(vals_08) <= 1.5

    sizes_10 = _collect_fitted_sizes(engine, img, blocks, StyleConfig(font_size_scale=1.0, auto_fit_font_size=True))
    vals_10 = [sizes_10[b["translated_text"]] for b in raw]
    ratio = sum(vals_08) / max(1e-6, sum(vals_10))
    assert 0.75 <= ratio <= 0.85


def test_page_harmonization_preserves_display_shouts_and_sfx():
    from app.core.models import StyleConfig, TranslationBlock
    from app.core.typography.engine import TypographyEngine

    img = np.full((2000, 2000, 3), 255, dtype=np.uint8)
    raw = [
        {
            "id": "d1", "type": "bubble", "line_count": 3,
            "xmin": 5.0, "ymin": 5.0, "xmax": 25.0, "ymax": 14.0,
            "original_text": "First normal line here\nSecond line in bubble\nThird line text",
            "translated_text": "第一句普通对白内容。",
        },
        {
            "id": "d2", "type": "bubble", "line_count": 3,
            "xmin": 30.0, "ymin": 5.0, "xmax": 50.0, "ymax": 14.0,
            "original_text": "Another normal box\nWith three lines too\nUniform lettering",
            "translated_text": "第二句对白内容稍微更长一些以便验证排版字号。",
        },
        {
            "id": "d3", "type": "bubble", "line_count": 2,
            "xmin": 55.0, "ymin": 5.0, "xmax": 75.0, "ymax": 11.0,
            "original_text": "Normal two line\ndialogue sample",
            "translated_text": "第三句普通对白。",
        },
        {
            "id": "shout", "type": "bubble", "line_count": 1,
            "xmin": 10.0, "ymin": 40.0, "xmax": 45.0, "ymax": 52.0,
            "original_text": "STOP RIGHT THERE!",
            "translated_text": "给我站住！",
        },
        {
            "id": "sfx", "type": "onomatopoeia", "line_count": 1,
            "xmin": 60.0, "ymin": 45.0, "xmax": 85.0, "ymax": 60.0,
            "original_text": "BOOM",
            "translated_text": "轰隆！",
        },
    ]
    blocks = [TranslationBlock.from_dict(b) for b in raw]
    engine = TypographyEngine()
    sizes = _collect_fitted_sizes(engine, img, blocks, StyleConfig(font_size_scale=0.8, auto_fit_font_size=True))

    reg = [sizes[b["translated_text"]] for b in raw[:3]]
    assert max(reg) - min(reg) <= 2.0
    assert sizes["给我站住！"] > (sum(reg) / len(reg)) * 1.35
    assert sizes["轰隆！"] > (sum(reg) / len(reg)) * 1.25


def test_page_harmonization_pulls_down_oversized_short_block_when_body_constrained():
    from app.core.models import StyleConfig, TranslationBlock
    from app.core.typography.engine import TypographyEngine

    img = np.full((1600, 1200, 3), 255, dtype=np.uint8)
    long_zh = "这是一段必须换行挤进紧凑气泡里的比较长的解释性对白台词内容，而且后面还有很长一串补充说明。"
    raw = [
        {
            "id": "c1", "type": "bubble", "line_count": 2,
            "xmin": 5.0, "ymin": 5.0, "xmax": 35.0, "ymax": 12.0,
            "original_text": "I think so too,\nyou know right?",
            "translated_text": long_zh + "一",
        },
        {
            "id": "c2", "type": "bubble", "line_count": 2,
            "xmin": 40.0, "ymin": 5.0, "xmax": 70.0, "ymax": 12.0,
            "original_text": "I think so too,\nyou know right?",
            "translated_text": long_zh + "二",
        },
        {
            "id": "c3", "type": "bubble", "line_count": 2,
            "xmin": 5.0, "ymin": 15.0, "xmax": 35.0, "ymax": 22.0,
            "original_text": "I think so too,\nyou know right?",
            "translated_text": long_zh + "三",
        },
        {
            "id": "short", "type": "bubble", "line_count": 1,
            "xmin": 45.0, "ymin": 25.0, "xmax": 61.0, "ymax": 28.8,
            "original_text": "Okay.",
            "translated_text": "好。",
        },
    ]
    blocks = [TranslationBlock.from_dict(b) for b in raw]
    engine = TypographyEngine()
    sizes = _collect_fitted_sizes(engine, img, blocks, StyleConfig(font_size_scale=1.0, auto_fit_font_size=True))

    body_med = sorted([sizes[long_zh + "一"], sizes[long_zh + "二"], sizes[long_zh + "三"]])[1]
    assert sizes["好。"] <= body_med * 1.15


def test_page_harmonization_vertical_japanese_multi_bubble():
    from app.core.models import StyleConfig, TranslationBlock
    from app.core.typography.engine import TypographyEngine

    img = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    raw = [
        {
            "id": "v1", "type": "bubble", "line_count": 2,
            "xmin": 80.0, "ymin": 8.0, "xmax": 88.0, "ymax": 32.0,
            "original_text": "これは\nテスト",
            "translated_text": "这是一个测试",
        },
        {
            "id": "v2", "type": "bubble", "line_count": 2,
            "xmin": 55.0, "ymin": 10.0, "xmax": 63.0, "ymax": 36.0,
            "original_text": "縦書き\nの会話",
            "translated_text": "竖排对话也保持一致",
        },
        {
            "id": "v3", "type": "bubble", "line_count": 2,
            "xmin": 25.0, "ymin": 12.0, "xmax": 33.0, "ymax": 34.0,
            "original_text": "そうだ\nね",
            "translated_text": "是的呀",
        },
    ]
    blocks = [TranslationBlock.from_dict(b) for b in raw]
    engine = TypographyEngine()
    sizes = _collect_fitted_sizes(engine, img, blocks, StyleConfig(font_size_scale=0.8, auto_fit_font_size=True))
    vals = list(sizes.values())
    assert len(vals) == 3
    assert max(vals) - min(vals) <= 2.0


def test_calculate_padding_wide_multiline_horizontal_box():
    from app.core.typography.auto_fit import AutoFitEngine

    pad_x, pad_y = AutoFitEngine().calculate_padding(741, 320, bubble_shape="auto")
    assert pad_x <= 14
    assert pad_y <= 14


def test_horizontal_kinsoku_consecutive_punctuation_and_atomic_dash_ellipsis():
    """Consecutive prohibited punctuation like `），` or `”！` must never start a line, nor split `——`/`……`."""
    eng = TypographyEngine()
    lb = LineBreaker()
    meas = PilTextMeasurer(lambda sz: eng.get_font("华康方圆体W7", sz))

    # Exact regression case from colophon paragraph that previously produced `），并非...`
    txt = "※未经许可，请勿复制、转载、出借、转让或向未成年人提供阅览。本作品纯属虚构（二次元），并非赞美或夸大违反社会规范的性行为。"
    for w in range(240, 420, 10):
        lines = lb.wrap_text(txt, float(w), 24.0, meas, balance=True)
        for ln in lines:
            assert ln[0] not in GYOTO_KINSOKU, f"Prohibited start at w={w}: {ln!r}"
            assert ln[-1] not in GYOMATSU_KINSOKU, f"Prohibited end at w={w}: {ln!r}"

    # Em-dash pair `——` and ellipsis pair `……` must stay atomic
    tokens = LineBreaker.tokenize("真是的——怎么会……！？❤️")
    assert "——" in tokens
    assert "……" in tokens
    assert "！？" in tokens


def test_vertical_balanced_columns_avoid_orphan_and_word_splits():
    """Balanced vertical layout avoids 1-char orphans, keeps Chinese words/names intact, and maps U+301C wave dash."""
    v = VerticalLayoutEngine()

    # 1. Eliminate 1-char orphan tail ('我帮你脱衣服' | '咯' -> balanced 2 columns)
    cols1 = v.wrap_vertical_columns("我帮你脱衣服咯", max_height=20.0 * 1.10 * 6.2, font_size=20.0, balance=True)
    assert len(cols1) == 2
    assert len(cols1[-1]) >= 3

    # 2. Keep name '爱梨' intact and avoid orphan '啊‼'
    cols2 = v.wrap_vertical_columns("老师可不是爱梨的跑腿小弟啊！！", max_height=20.0 * 1.10 * 6.2, font_size=20.0, balance=True)
    col_strs2 = ["".join(c) for c in cols2]
    assert len(col_strs2) == 3
    assert any("爱梨" in s for s in col_strs2), f"Name split across columns: {col_strs2}"
    assert len(col_strs2[-1]) >= 3

    # 3. U+301C Japanese wave dash '〜' must map to vertical wave glyph and never start a column
    assert VERTICAL_GLYPH_MAP.get("〜") == "︴"
    cols3 = v.wrap_vertical_columns("好想吃蛋糕呢〜老师♡", max_height=20.0 * 1.10 * 5.2, font_size=20.0, balance=True)
    for col in cols3:
        assert col[0] not in ("︴", "〜", "～", "♡")

    # 4. Short Latin word 'Dim' and number '100' stay atomic across column breaks
    cols4 = v.wrap_vertical_columns("我想去Dim看看", max_height=20.0 * 1.10 * 5.2, font_size=20.0, balance=True)
    assert any("Dim" in "".join(c) for c in cols4)


def test_horizontal_cjk_preserves_colophon_and_paragraph_newlines():
    from app.core.typography.engine import _should_join_horizontal_cjk_lines

    assert _should_join_horizontal_cjk_lines("发行：ノラネコノタマ\n发行日期：2026年12月31日") is False
    assert _should_join_horizontal_cjk_lines("——版权页——\n《被讨回钱的梅亚莉酱》") is False
    assert _should_join_horizontal_cjk_lines("第一句结束了。\n第二句开始。") is False
    assert _should_join_horizontal_cjk_lines("段落一\n\n段落二") is False
    assert _should_join_horizontal_cjk_lines("我今天在学校\n遇到了同班同学") is True


def test_multi_tier_symbol_and_emoji_font_fallback_and_vertical_rotation():
    """Emoji/symbols missing from primary + WenKai resolve via system symbol font; vertical wave/ellipsis render cleanly."""
    eng = TypographyEngine()
    # Multi-tier fallback resolves symbols & emoji without crashing
    for sym in ("♡", "♥", "❤", "♪", "💕", "💦", "✨", "😀"):
        f, _ = eng.resolve_char_font("华康方圆体W7", sym, 28.0)
        assert f is not None

    # Render both vertical (with 〜, ……, ——, ♡, ❤, 💕) and horizontal (with ❤️, 💦, ✦, \n colophon)
    bg = np.full((600, 800, 3), 255, dtype=np.uint8)
    blocks = [
        TranslationBlock(
            id="v_sym", xmin=65.0, ymin=5.0, xmax=95.0, ymax=90.0,
            original_text="好想吃蛋糕呢〜老师♡……❤💕",
            translated_text="好想吃蛋糕呢〜老师♡……❤💕",
            direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock(
            id="h_sym", xmin=5.0, ymin=10.0, xmax=55.0, ymax=55.0,
            original_text="发行：测试\n内容：❤️💦✨✦♪",
            translated_text="发行：测试\n内容：❤️💦✨✦♪",
            direction=TextDirection.HORIZONTAL.value,
        ),
    ]
    out = eng.render_page(bg, blocks, StyleConfig(font_family="华康方圆体W7", font_size_scale=1.0))
    assert out is not None and out.shape == bg.shape
    # Both vertical and horizontal regions must contain rendered dark ink pixels
    assert np.min(out[40:540, 520:760]) < 80
    assert np.min(out[60:330, 40:440]) < 80


def test_expand_blocks_into_enclosed_white_bubble_and_skip_blank_canvas():
    import cv2
    eng = TypographyEngine()

    # 1. All-white synthetic canvas (>18% white area) must NOT expand
    blank = np.full((600, 600, 3), 255, dtype=np.uint8)
    blk = TranslationBlock(id="b1", xmin=40.0, ymin=40.0, xmax=55.0, ymax=60.0, translated_text="测试")
    assert eng.expand_blocks_into_bubble_interior(blank, [blk]) == {}

    # 2. Enclosed black-bordered white oval bubble on dark page MUST safely expand into interior
    page = np.full((800, 600, 3), 80, dtype=np.uint8)
    cv2.ellipse(page, (300, 400), (110, 160), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (300, 400), (110, 160), 0, 0, 360, (0, 0, 0), 4)
    # Tight OCR box sitting in the center (x=270..330 -> 45%..55%, y=320..480 -> 40%..60%)
    tight = TranslationBlock(id="b2", xmin=45.0, ymin=40.0, xmax=55.0, ymax=60.0, translated_text="你好世界")
    exp = eng.expand_blocks_into_bubble_interior(page, [tight])
    assert 0 in exp
    ex, ey, ew, eh = exp[0]
    assert ew > 60  # Expanded horizontally beyond tight 60px box
    assert ex >= 190 and (ex + ew) <= 410  # Safely inside bubble borders
    # Must NOT mutate original block coordinates
    assert tight.xmin == 45.0 and tight.xmax == 55.0


def test_resolution_adaptive_font_ceiling_and_dynamic_emphasis_impact(monkeypatch):
    from app.core.typography.engine import _detect_block_emphasis_level

    # 1. Unit checks for _detect_block_emphasis_level (no >=4 char cliff on short shouts!)
    assert _detect_block_emphasis_level("おはよう", "早安。", 30.0, 30.0, False, True) == 0
    assert _detect_block_emphasis_level("なんで？", "为什么？", 30.0, 30.0, False, True) == 0
    assert _detect_block_emphasis_level("えっ！", "咦！", 34.0, 30.0, False, True) == 1
    assert _detect_block_emphasis_level("だめっ！！", "不行！！", 33.0, 30.0, False, True) == 2
    assert _detect_block_emphasis_level("あっ", "啊！！", 50.0, 30.0, False, True) == 2

    # 2. High-res 4K/6K page must NOT cap dialogue/shouts at 72px, and dramatic shouts
    #    must switch to emphasis_font_family and render larger than calm body dialogue.
    eng = TypographyEngine()
    recorded_draws = []
    orig_get_font = eng.get_font

    def spy_get_font(ff, sz):
        recorded_draws.append((ff, float(sz)))
        return orig_get_font(ff, sz)

    monkeypatch.setattr(eng, "get_font", spy_get_font)

    # Simulated high-res 3000x4200 manga scan (res_scale = 3000/1200 = 2.5 -> hard_max = 180px)
    bg = np.full((4200, 3000, 3), 255, dtype=np.uint8)
    blocks = [
        TranslationBlock(
            id="calm1", xmin=70.0, ymin=10.0, xmax=80.0, ymax=36.0,
            original_text="今日はいい天気ですね、散歩しよう。",
            translated_text="今天天气真不错，去散步吧。",
            line_count=3, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock(
            id="calm2", xmin=50.0, ymin=10.0, xmax=60.0, ymax=36.0,
            original_text="うん、そうしようか、駅前で待ってる。",
            translated_text="嗯，好啊，我在车站前等你。",
            line_count=3, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock(
            id="shout1", xmin=10.0, ymin=10.0, xmax=28.0, ymax=42.0,
            original_text="ダメッ！！",
            translated_text="不行！！",
            line_count=1, direction=TextDirection.VERTICAL.value,
        ),
    ]

    cfg = StyleConfig(
        font_family="华康方圆体W7",
        font_size_scale=1.2,
        max_font_size=72,
        auto_emphasis_style=True,
        emphasis_font_family="思源黑体特粗",
    )
    out = eng.render_page(bg, blocks, cfg)
    assert out is not None and out.shape == bg.shape

    calm_sizes = [sz for ff, sz in recorded_draws if ff == "华康方圆体W7"]
    shout_sizes = [sz for ff, sz in recorded_draws if ff == "思源黑体特粗"]
    assert calm_sizes, "Calm dialogue should render with primary font"
    assert shout_sizes, "High-impact burst shout should switch to emphasis impact font"
    # High-res adaptive ceiling must exceed legacy 72px cap!
    assert max(shout_sizes) > 100.0
    assert max(shout_sizes) > max(calm_sizes) * 1.15

    # 3. Disabling auto_emphasis_style keeps primary font on all blocks
    recorded_draws.clear()
    cfg_off = StyleConfig(
        font_family="华康方圆体W7",
        font_size_scale=1.2,
        max_font_size=72,
        auto_emphasis_style=False,
        emphasis_font_family="思源黑体特粗",
    )
    eng.render_page(bg, blocks, cfg_off)
    assert all(ff == "华康方圆体W7" for ff, _ in recorded_draws)


def test_expanded_bubble_uses_original_rect_for_emphasis_and_symmetric_vertical_padding():
    """
    Regression test for pages 10 & 12 sizing bugs:
    1. Expanding a tight box into a roomy white oval must NOT inflate source size estimation
       or falsely trigger Level 1/2 emphasis heavy font.
    2. Narrow vertical Japanese boxes must receive compact symmetric padding (matching horizontal).
    3. 1-char square punctuation boxes (e.g. '？') must ignore spurious 45-deg angles and not
       fall back to res_cap for emphasis.
    """
    import cv2
    from app.core.typography.auto_fit import AutoFitEngine
    from app.core.typography.engine import _estimate_source_dialogue_size, _resolve_block_rotation

    # 1. Symmetric compact padding on narrow vertical boxes & minimal padding on expanded bubbles
    af = AutoFitEngine()
    px_v, py_v = af.calculate_padding(45.0, 170.0, bubble_shape="rect")
    assert px_v <= 3.0 and py_v <= 7.0
    px_e, py_e = af.calculate_padding(120.0, 190.0, bubble_shape="expanded")
    assert px_e <= 6.0 and py_e <= 6.0

    # 2. 1-char square punctuation box ignores spurious 45-deg detector angle & estimates real box size
    q_blk = TranslationBlock(
        id="q1", xmin=63.5, ymin=64.0, xmax=66.0, ymax=66.1,
        original_text="？", translated_text="？",
        line_count=1, direction=TextDirection.VERTICAL.value, angle=45.0,
    )
    ang, is_rot = _resolve_block_rotation(q_blk, 26.0, 31.0)
    assert is_rot is False and ang == 0.0
    est_q, raw_q, _ = _estimate_source_dialogue_size(q_blk, 1062, 1500, 26.0, 31.0, True, False, 72.0)
    assert raw_q < 25.0  # Must reflect 26x31 box (~22px), NOT res_cap (47.8px)

    # 3. Calm bubbles inside roomy white ovals must NOT switch to emphasis heavy font after expansion
    page = np.full((1500, 1062, 3), 60, dtype=np.uint8)
    for cx, cy in [(230, 200), (530, 200), (830, 200)]:
        cv2.ellipse(page, (cx, cy), (95, 130), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (cx, cy), (95, 130), 0, 0, 360, (0, 0, 0), 3)
    blocks = [
        TranslationBlock(
            id="b1", xmin=19.2, ymin=7.5, xmax=24.2, ymax=19.0,
            original_text="イきたい♥エッチしたい．．．",
            translated_text="好想高潮♥好想做爱……",
            line_count=2, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock(
            id="b2", xmin=47.5, ymin=7.5, xmax=52.5, ymax=19.0,
            original_text="今日はいい天気ですね",
            translated_text="今天天气真不错呀",
            line_count=2, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock(
            id="b3", xmin=75.5, ymin=7.5, xmax=80.5, ymax=19.0,
            original_text="ゆっくり休んでね",
            translated_text="好好休息一下哦",
            line_count=2, direction=TextDirection.VERTICAL.value,
        ),
    ]
    eng = TypographyEngine()
    used_fonts = []
    orig_gf = eng.get_font

    def spy_gf(ff, sz):
        used_fonts.append(ff)
        return orig_gf(ff, sz)

    eng.get_font = spy_gf
    eng.render_page(
        page, blocks,
        StyleConfig(font_family="华康方圆体W7", font_size_scale=1.15, auto_emphasis_style=True, emphasis_font_family="思源黑体特粗"),
    )
    assert all(ff == "华康方圆体W7" for ff in used_fonts)


def test_split_vertical_siblings_expand_rebalance_and_harmonize_font_size():
    """
    Two adjacent vertical columns inside one white narration box must expand into their open sides
    (per-side sibling clamping), rebalance horizontal width proportionally, and render at matching font size.
    """
    import cv2

    page = np.full((1200, 900, 3), 70, dtype=np.uint8)
    # Single white rectangular narration box: x=260..430 (170px), y=200..460 (260px)
    cv2.rectangle(page, (260, 200), (430, 460), (255, 255, 255), -1)
    cv2.rectangle(page, (260, 200), (430, 460), (0, 0, 0), 3)

    # Right column (short 5 chars, wider OCR box) + Left column (long 10 chars, narrow 20px sliver)
    b_right = TranslationBlock.from_pixel_box(
        xmin=335, ymin=230, xmax=387, ymax=410, img_width=900, img_height=1200,
        original_text="こんなに\nやましい", translated_text="我居然会有",
        direction=TextDirection.VERTICAL.value,
    )
    b_right.line_count = 2
    b_left = TranslationBlock.from_pixel_box(
        xmin=310, ymin=230, xmax=330, ymax=410, img_width=900, img_height=1200,
        original_text="いるなんて…！", translated_text="这么下流的想法……！",
        direction=TextDirection.VERTICAL.value,
    )
    b_left.line_count = 1

    eng = TypographyEngine()
    exp, groups = eng.expand_blocks_into_bubble_interior(page, [b_right, b_left], return_groups=True)
    assert 0 in exp and 1 in exp
    assert len(groups) == 1 and set(groups[0]) == {0, 1}
    # Narrow left sliver must expand substantially beyond its tight 20px OCR box and never overlap right sibling
    rx, _, rw, _ = exp[0]
    lx, _, lw, _ = exp[1]
    assert lw >= 45
    assert lx + lw <= rx

    drawn_sizes = {}
    orig_compute = eng.vertical_layout.compute_layout

    def spy_compute(text, font_size, *args, **kwargs):
        drawn_sizes[text] = float(font_size)
        return orig_compute(text, font_size, *args, **kwargs)

    eng.vertical_layout.compute_layout = spy_compute
    eng.render_page(page, [b_right, b_left], StyleConfig(font_family="华康方圆体W7", font_size_scale=1.15))
    assert abs(drawn_sizes["我居然会有"] - drawn_sizes["这么下流的想法……！"]) <= 0.6
    assert drawn_sizes["这么下流的想法……！"] >= 20.0


def test_dedup_exact_double_phrase_and_post_process():
    from app.core.models import collapse_ocr_repetitions, dedup_exact_double_phrase
    from app.core.pipeline.utils import post_process_translated_text

    assert dedup_exact_double_phrase("刚才没能高潮，所以更加……刚才没能高潮，所以更加……") == "刚才没能高潮，所以更加……"
    assert collapse_ocr_repetitions("さっきイケなかったから余計に…さっきイケなかったから余計に…") == "さっきイケなかったから余計に…"
    assert post_process_translated_text("好开心……好开心……", "うれしい…うれしい…", target_lang="简体中文") == "好开心……好开心……"  # short 5-char half preserved
    assert post_process_translated_text("我就已经很开心了。我就已经很开心了。", target_lang="简体中文") == "我就已经很开心了。"
    assert dedup_exact_double_phrase("啊——啊——啊——啊————") == "啊——啊——啊——啊————"
