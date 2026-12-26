"""
tests/unit/test_ocr_inpaint.py
Unit tests verifying OCR preprocessing, color analysis, inpainting pipelines, and hardware queries.
"""
import pytest
import numpy as np
import cv2

from app.core.models import TranslationBlock, BlockType, StyleConfig
from app.core.ocr.base import is_solid_color_page, merge_adjacent_boxes
from app.core.inpaint.color_analyzer import (
    get_background_color_rgb,
    get_background_color_hex,
    is_background_uniform,
    get_text_mask,
    get_stroked_text_mask,
    analyze_text_color,
    dilate_mask,
    _classify_color_family,
    collapse_color_turns,
    extract_line_text_colors,
)
from app.core.inpaint.base import blend_inpainted_image
from app.core.inpaint.opencv_engine import OpenCVInpainter
from app.core.inpaint.lama_engine import LaMaInpainter
from app.core.hardware import (
    get_gpu_info,
    is_legacy_pascal_or_maxwell_gpu,
    is_vram_constrained,
    cleanup_gpu_memory
)


def test_solid_color_page_bypass():
    # Solid white blank page
    white_page = np.ones((800, 600, 3), dtype=np.uint8) * 255
    assert is_solid_color_page(white_page) is True

    # Solid black spacer page
    black_page = np.zeros((800, 600, 3), dtype=np.uint8)
    assert is_solid_color_page(black_page) is True

    # Page with content
    content_page = np.ones((800, 600, 3), dtype=np.uint8) * 255
    cv2.circle(content_page, (300, 400), 100, (0, 0, 0), -1)
    assert is_solid_color_page(content_page) is False


def test_merge_adjacent_boxes():
    # Two stacked lines in the same bubble
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 200, "ymax": 125, "text": "Line 1", "conf": 0.95},
        {"xmin": 105, "ymin": 130, "xmax": 195, "ymax": 155, "text": "Line 2", "conf": 0.90},
        # Distant bubble
        {"xmin": 400, "ymin": 500, "xmax": 500, "ymax": 540, "text": "Far line", "conf": 0.88},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 2
    # The first two should be merged
    assert "Line 1\nLine 2" in merged[0]["text"] or "Line 1\nLine 2" in merged[1]["text"]
    assert merged[0]["xmin"] <= 105
    assert merged[0]["ymax"] >= 155 or merged[1]["ymax"] >= 155


def test_merge_adjacent_boxes_preserves_multiline_ctd_line_count():
    # A multi-line CTD block joined with spaces on one OCR item must keep line_count=4,
    # and merging two multi-line strips must sum their line counts instead of collapsing to len(rows).
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 400, "ymax": 220, "text": "Row 1a Row 1b", "conf": 0.95, "line_count": 2},
        {"xmin": 100, "ymin": 225, "xmax": 400, "ymax": 345, "text": "Row 2a Row 2b", "conf": 0.94, "line_count": 2},
        {"xmin": 600, "ymin": 100, "xmax": 950, "ymax": 400, "text": "Standalone five line block", "conf": 0.96, "line_count": 5},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=2000, img_h=2000)
    assert len(merged) == 2
    by_x = sorted(merged, key=lambda b: b["xmin"])
    assert by_x[0]["line_count"] == 4
    assert by_x[1]["line_count"] == 5


def test_merge_user_sample_vertically_adjacent_independent_bubbles():
    """
    Verifies that two vertically adjacent independent rectangular dialogue boxes
    (from the user problem sample) are NOT erroneously merged into one large box.
    """
    from desktop.core.ocr_engine import OCREngine
    desktop_engine = OCREngine(use_gpu=False)

    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 450, "ymax": 135, "text": "It's always good to pick one that loves dogs.", "conf": 0.95},
        {"xmin": 120, "ymin": 165, "xmax": 340, "ymax": 195, "text": "Their mind last longer.", "conf": 0.92},
    ]

    # Test app core
    merged_app = merge_adjacent_boxes(boxes, img_w=1000, img_h=1200)
    assert len(merged_app) == 2
    assert merged_app[0]["text"] == "It's always good to pick one that loves dogs."
    assert merged_app[1]["text"] == "Their mind last longer."
    assert merged_app[0]["line_count"] == 1
    assert merged_app[1]["line_count"] == 1

    # Test desktop engine consistency
    merged_desk = desktop_engine._merge_adjacent_boxes(boxes, w_img=1000, h_img=1200)
    assert len(merged_desk) == 2
    assert merged_desk[0]["text"] == merged_app[0]["text"]
    assert merged_desk[1]["text"] == merged_app[1]["text"]


def test_merge_user_sample_horizontally_adjacent_independent_bubbles():
    """
    Verifies that two horizontally adjacent independent rectangular dialogue boxes
    are NOT erroneously merged horizontally.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 420, "ymax": 135, "text": "It's always good to pick one that loves dogs.", "conf": 0.95},
        {"xmin": 450, "ymin": 105, "xmax": 660, "ymax": 138, "text": "Their mind last longer.", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 2
    assert merged[0]["text"] == "It's always good to pick one that loves dogs."
    assert merged[1]["text"] == "Their mind last longer."


def test_merge_user_sample_staggered_independent_bubbles():
    """
    Verifies that two staggered / misaligned dialogue boxes are isolated.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 300, "ymax": 130, "text": "It's always good to pick one that loves dogs.", "conf": 0.95},
        {"xmin": 280, "ymin": 140, "xmax": 480, "ymax": 170, "text": "Their mind last longer.", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 2
    assert merged[0]["text"] == "It's always good to pick one that loves dogs."
    assert merged[1]["text"] == "Their mind last longer."


def test_merge_single_bubble_multiline_horizontal():
    """
    Verifies that multi-line text (>= 2 lines) within a single bubble is correctly aggregated
    with newline character separator and updated line_count.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 350, "ymax": 125, "text": "It's always good to pick", "conf": 0.96},
        {"xmin": 105, "ymin": 132, "xmax": 345, "ymax": 157, "text": "one that loves dogs.", "conf": 0.94},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "It's always good to pick\none that loves dogs."
    assert merged[0]["line_count"] == 2
    assert merged[0]["xmin"] == 100
    assert merged[0]["ymin"] == 100
    assert merged[0]["xmax"] == 350
    assert merged[0]["ymax"] == 157
    assert 0.94 <= merged[0]["conf"] <= 0.96


def test_merge_multiline_bubble_with_nearby_independent_bubble():
    """
    Verifies that a multi-line bubble correctly aggregates its own lines
    while keeping an adjacent independent dialogue bubble separate.
    """
    boxes = [
        # Bubble 1: 2 lines
        {"xmin": 100, "ymin": 100, "xmax": 350, "ymax": 125, "text": "It's always good to pick", "conf": 0.96},
        {"xmin": 105, "ymin": 132, "xmax": 345, "ymax": 157, "text": "one that loves dogs.", "conf": 0.94},
        # Bubble 2: 1 line, nearby below
        {"xmin": 110, "ymin": 185, "xmax": 330, "ymax": 210, "text": "Their mind last longer.", "conf": 0.91},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 2
    assert merged[0]["text"] == "It's always good to pick\none that loves dogs."
    assert merged[0]["line_count"] == 2
    assert merged[1]["text"] == "Their mind last longer."
    assert merged[1]["line_count"] == 1


def test_merge_vertical_manga_text_multiline_and_separation():
    """
    Verifies that vertical Japanese text lines in the same bubble are merged Right-to-Left,
    while a nearby independent vertical dialogue bubble remains separate.
    """
    boxes = [
        # Bubble 1: 2 vertical columns (Japanese text read right-to-left)
        {"xmin": 500, "ymin": 100, "xmax": 525, "ymax": 260, "text": "犬が好きな人を", "conf": 0.95},
        {"xmin": 470, "ymin": 105, "xmax": 495, "ymax": 255, "text": "選ぶのは常に良い", "conf": 0.92},
        # Bubble 2: Independent vertical bubble to the left
        {"xmin": 390, "ymin": 100, "xmax": 415, "ymax": 250, "text": "心が長持ちする", "conf": 0.90},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 2
    # First bubble should have joined the 2 columns in RTL order
    assert merged[0]["text"] == "犬が好きな人を\n選ぶのは常に良い"
    assert merged[0]["line_count"] == 2
    assert merged[0]["xmin"] == 470
    assert merged[0]["xmax"] == 525
    # Second bubble remains isolated
    assert merged[1]["text"] == "心が長持ちする"
    assert merged[1]["line_count"] == 1


def test_merge_same_line_horizontal_word_fragments():
    """
    Verifies that words or fragments on the exact same horizontal line
    are joined with a space (not newline) and line_count is preserved as 1.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 160, "ymax": 130, "text": "Hello", "conf": 0.95},
        {"xmin": 170, "ymin": 100, "xmax": 250, "ymax": 130, "text": "world!", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "Hello world!"
    assert merged[0]["line_count"] == 1
    assert merged[0]["xmin"] == 100
    assert merged[0]["xmax"] == 250


def test_merge_same_line_ascenders_descenders_xheight():
    """
    Verifies that lowercase words without ascenders/descenders (e.g. 'see')
    merge with adjacent words having ascenders/descenders ('happy') on the same line.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 180, "ymax": 130, "text": "happy", "conf": 0.95},
        {"xmin": 190, "ymin": 108, "xmax": 240, "ymax": 125, "text": "see", "conf": 0.90},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "happy see"
    assert merged[0]["line_count"] == 1


def test_merge_multiline_with_multiple_fragments_per_line():
    """
    Verifies that a 2-line bubble where each line has multiple detected word fragments
    joins same-line fragments with spaces, different lines with '\\n', and reports line_count = 2.
    """
    boxes = [
        # Line 1: 2 fragments
        {"xmin": 100, "ymin": 100, "xmax": 190, "ymax": 125, "text": "It's always", "conf": 0.95},
        {"xmin": 200, "ymin": 100, "xmax": 350, "ymax": 125, "text": "good to pick", "conf": 0.94},
        # Line 2: 2 fragments
        {"xmin": 105, "ymin": 132, "xmax": 210, "ymax": 157, "text": "one that", "conf": 0.93},
        {"xmin": 220, "ymin": 132, "xmax": 345, "ymax": 157, "text": "loves dogs.", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "It's always good to pick\none that loves dogs."
    assert merged[0]["line_count"] == 2


def test_merge_vertical_japanese_collinear_fragments():
    """
    Verifies that two broken fragments in the same vertical Japanese column
    merge into 1 column without inserting '\\n', preserving line_count = 1.
    """
    boxes = [
        {"xmin": 500, "ymin": 100, "xmax": 525, "ymax": 180, "text": "我が名は", "conf": 0.95},
        {"xmin": 500, "ymin": 185, "xmax": 525, "ymax": 260, "text": "ルシファー", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "我が名はルシファー"
    assert merged[0]["line_count"] == 1


def test_merge_small_cropped_image_multiline():
    """
    Verifies that a multi-line bubble on a small cropped canvas (e.g. 400x400)
    properly merges based on font size and is not choked by image-height ratio.
    """
    boxes = [
        {"xmin": 50, "ymin": 50, "xmax": 250, "ymax": 75, "text": "Line One", "conf": 0.95},
        {"xmin": 52, "ymin": 87, "xmax": 248, "ymax": 112, "text": "Line Two", "conf": 0.90},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=400, img_h=400)
    assert len(merged) == 1
    assert merged[0]["text"] == "Line One\nLine Two"
    assert merged[0]["line_count"] == 2


def test_merge_cjk_same_line_fragments_no_space():
    """
    Verifies that CJK characters on the same line are merged without western spaces.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 180, "ymax": 125, "text": "こんにちは", "conf": 0.95},
        {"xmin": 185, "ymin": 100, "xmax": 230, "ymax": 125, "text": "世界", "conf": 0.93},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "こんにちは世界"
    assert merged[0]["line_count"] == 1


def test_merge_narrow_single_character_multiline():
    """
    Verifies that a multi-line bubble with a single-character or narrow line (e.g. 'I')
    is correctly merged into a single bubble with newline and line_count = 2.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 108, "ymax": 125, "text": "I", "conf": 0.95},
        {"xmin": 100, "ymin": 133, "xmax": 250, "ymax": 158, "text": "know you", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "I\nknow you"
    assert merged[0]["line_count"] == 2
    assert merged[0]["xmin"] == 100
    assert merged[0]["xmax"] == 250


def test_merge_short_western_words_multiline_preserves_newlines():
    """
    Verifies that short Western words on adjacent vertical lines (e.g. 'OH!\\nNO!')
    are NOT misclassified as Japanese vertical text and preserve newlines and line_count = 2.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 117, "ymax": 125, "text": "OH!", "conf": 0.95},
        {"xmin": 100, "ymin": 133, "xmax": 117, "ymax": 158, "text": "NO!", "conf": 0.93},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "OH!\nNO!"
    assert merged[0]["line_count"] == 2


def test_merge_short_words_two_lines_go_on():
    """
    Verifies that short 2-letter words ('Go', 'on') are correctly merged with newline.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 120, "ymax": 125, "text": "Go", "conf": 0.94},
        {"xmin": 100, "ymin": 133, "xmax": 120, "ymax": 158, "text": "on", "conf": 0.91},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "Go\non"
    assert merged[0]["line_count"] == 2


def test_merge_custom_v_thresh_ratio_loose_spacing():
    """
    Verifies that custom v_thresh_ratio parameter is respected to merge dialogue
    lines with unusually loose inter-line spacing.
    """
    # Line height 30, gap 30px: 30px > 0.70 * 30 = 21px (separated under default 0.025)
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 300, "ymax": 130, "text": "Loose line 1", "conf": 0.95},
        {"xmin": 100, "ymin": 160, "xmax": 300, "ymax": 190, "text": "Loose line 2", "conf": 0.92},
    ]

    # Under default threshold: separated
    default_merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000, v_thresh_ratio=0.025)
    assert len(default_merged) == 2

    # Under adjusted threshold: merged
    loose_merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000, v_thresh_ratio=0.045)
    assert len(loose_merged) == 1
    assert loose_merged[0]["text"] == "Loose line 1\nLoose line 2"
    assert loose_merged[0]["line_count"] == 2


def test_merge_output_schema_and_types():
    """
    Verifies that every output dictionary contains the complete schema required by downstream
    translation, typography, and inpaint pipelines with exact expected types.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 300, "ymax": 125, "text": "Line one", "conf": 0.95},
        {"xmin": 102, "ymin": 132, "xmax": 298, "ymax": 157, "text": "Line two", "conf": 0.85},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    b = merged[0]
    expected_fields = {
        "xmin": int,
        "ymin": int,
        "xmax": int,
        "ymax": int,
        "text": str,
        "conf": float,
        "line_count": int,
    }
    for field_name, expected_type in expected_fields.items():
        assert field_name in b, f"Missing field {field_name}"
        assert isinstance(b[field_name], expected_type), f"Field {field_name} type {type(b[field_name])} != {expected_type}"


def test_merge_narrow_single_char_same_line_horizontal():
    """
    Verifies that narrow single letters or words (e.g. 'I') on the exact same horizontal line
    are correctly merged with adjacent words into a single box with line_count = 1.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 110, "ymax": 125, "text": "I", "conf": 0.95},
        {"xmin": 118, "ymin": 100, "xmax": 160, "ymax": 125, "text": "love", "conf": 0.94},
        {"xmin": 168, "ymin": 100, "xmax": 230, "ymax": 125, "text": "manga", "conf": 0.92},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "I love manga"
    assert merged[0]["line_count"] == 1
    assert merged[0]["xmin"] == 100
    assert merged[0]["xmax"] == 230


def test_merge_horizontal_cjk_with_western_digit_and_no_column_flip():
    """
    Verifies that a horizontal Japanese line containing a narrow Western digit ('第1話')
    is correctly merged into a single horizontal box, without being misclassified as a
    vertical cluster or having its reading order reversed.
    """
    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 125, "ymax": 125, "text": "第", "conf": 0.96},
        {"xmin": 128, "ymin": 100, "xmax": 136, "ymax": 125, "text": "1", "conf": 0.95},
        {"xmin": 140, "ymin": 100, "xmax": 165, "ymax": 125, "text": "話", "conf": 0.94},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "第1話"
    assert merged[0]["line_count"] == 1
    assert merged[0]["xmin"] == 100
    assert merged[0]["xmax"] == 165


def test_merge_cjk_punctuation_no_spurious_space():
    """
    Verifies that CJK punctuation symbols (like ideographic period '。', comma '、', and brackets '「', '」')
    do not cause spurious ASCII spaces when joined with adjacent CJK text.
    """
    from app.core.ocr.base import _join_line_texts
    assert _join_line_texts(["そうだね。", "」"]) == "そうだね。」"
    assert _join_line_texts(["はい、", "「えっ？」"]) == "はい、「えっ？」"

    boxes = [
        {"xmin": 100, "ymin": 100, "xmax": 180, "ymax": 125, "text": "そうだね。", "conf": 0.95},
        {"xmin": 182, "ymin": 100, "xmax": 200, "ymax": 125, "text": "」", "conf": 0.90},
    ]
    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "そうだね。」"
    assert merged[0]["line_count"] == 1


def test_merge_vertical_japanese_unequal_column_lengths():
    """
    Verifies that a multi-column vertical Japanese speech bubble with unequal column lengths
    (e.g. 7-character column and 1-character column '？') correctly merges into 1 bubble
    with newline separation and line_count = 2.
    """
    boxes = [
        {"xmin": 500, "ymin": 100, "xmax": 525, "ymax": 250, "text": "だれかいるのか", "conf": 0.95},
        {"xmin": 470, "ymin": 100, "xmax": 495, "ymax": 125, "text": "？", "conf": 0.90},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "だれかいるのか\n？"
    assert merged[0]["line_count"] == 2
    assert merged[0]["xmin"] == 470
    assert merged[0]["xmax"] == 525


def test_merge_vertical_japanese_short_punctuation_fragment():
    """
    Verifies that a vertical Japanese column broken into text and a trailing punctuation fragment
    (e.g. ellipsis '…' or dash '―') correctly merges into 1 column without inserting newline.
    """
    boxes = [
        {"xmin": 500, "ymin": 100, "xmax": 525, "ymax": 180, "text": "お前は", "conf": 0.95},
        {"xmin": 500, "ymin": 185, "xmax": 525, "ymax": 200, "text": "…", "conf": 0.90},
    ]

    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "お前は…"
    assert merged[0]["line_count"] == 1
    assert merged[0]["ymin"] == 100
    assert merged[0]["ymax"] == 200


def test_color_analyzer_perimeter_and_uniformity():
    # 100x60 white crop with black text
    crop = np.ones((60, 100, 3), dtype=np.uint8) * 255
    cv2.putText(crop, "MANGA", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    bg_rgb = get_background_color_rgb(crop)
    assert bg_rgb == (255, 255, 255)
    assert get_background_color_hex(crop) == "#FFFFFF"
    assert is_background_uniform(crop) is True

    # Text mask: text strokes should be 255, borders should be 0
    mask = get_text_mask(crop, (255, 255, 255))
    assert mask[0, 0] == 0
    assert np.sum(mask == 255) > 40

    # Text stroke color
    text_color = analyze_text_color(crop, (255, 255, 255))
    assert text_color == "#000000"

    # Dilate mask expands text region
    dilated = dilate_mask(mask, dilation_pixels=2)
    assert np.sum(dilated == 255) > np.sum(mask == 255)


def test_color_family_cyan_distinct_and_speck_filtering():
    # Green, cyan, and blue speaker colors must remain distinct turns
    assert _classify_color_family("#1BBD60") == "green"
    assert _classify_color_family("#0DB7B0") == "cyan"
    assert _classify_color_family("#2B96DE") == "blue"
    turns = collapse_color_turns(["#1BBD60", "#1CBD61", "#0DB7B0", "#2B96DE", "#2C96DD"])
    assert len(turns) == 3

    # extract_line_text_colors should ignore small isolated colored prop specks between stroked text lines
    crop = np.full((320, 480, 3), 25, dtype=np.uint8)
    # 3 stroked dialogue rows: green, blue, cyan (with bright outer glow halo)
    for y, bgr in [(55, (96, 189, 27)), (165, (222, 150, 43)), (265, (176, 183, 13))]:
        cv2.putText(crop, "Sample Line Text", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 5)
        cv2.putText(crop, "Sample Line Text", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, bgr, 2)
    # Inject a tiny red LED speck in the vertical gap between line 1 and line 2
    cv2.rectangle(crop, (300, 100), (312, 112), (0, 0, 220), -1)

    extracted = extract_line_text_colors(crop, (25, 25, 25))
    fams = [_classify_color_family(c) for c in extracted]
    assert "red" not in fams
    assert collapse_color_turns(extracted) and fams == ["green", "blue", "cyan"]


def test_color_analyzer_dark_inverted_bubble():
    # Dark bubble with white text
    crop = np.ones((60, 100, 3), dtype=np.uint8) * 15
    cv2.putText(crop, "DARK", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)

    bg_rgb = get_background_color_rgb(crop)
    assert bg_rgb == (15, 15, 15)
    assert is_background_uniform(crop) is True

    text_color = analyze_text_color(crop, (15, 15, 15))
    assert text_color == "#FFFFFF" or text_color.upper() == "#F0F0F0"


def test_blend_inpainted_image_feathering():
    orig = np.zeros((100, 100, 3), dtype=np.uint8)
    inpainted = np.ones((100, 100, 3), dtype=np.uint8) * 255
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 255

    blended = blend_inpainted_image(orig, inpainted, mask, feather_radius=3)
    assert blended.shape == orig.shape
    # Center should be mostly 255, edges feathered
    assert blended[50, 50, 0] > 240
    assert blended[0, 0, 0] == 0


def test_opencv_inpainter_execution():
    img = np.ones((400, 300, 3), dtype=np.uint8) * 255
    cv2.circle(img, (150, 150), 60, (255, 255, 255), -1)
    cv2.putText(img, "TEST", (120, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    block = TranslationBlock.from_pixel_box(
        xmin=100, ymin=100, xmax=200, ymax=200,
        img_width=300, img_height=400,
        original_text="TEST"
    )

    inpainter = OpenCVInpainter(method="telea")
    erased = inpainter.inpaint(img, [block])

    assert erased is not None
    assert erased.shape == img.shape
    # Center where text was should now be restored to white
    center_patch = erased[140:160, 130:170]
    assert np.mean(center_patch) > 240


def test_lama_inpainter_telea_fallback(monkeypatch):
    inpainter = LaMaInpainter(fallback_to_opencv=True)

    # Simulate CUDA OOM during neural inpainting
    def mock_lama_error(*args, **kwargs):
        raise RuntimeError("CUDA out of memory in test simulation")

    if inpainter._lama:
        monkeypatch.setattr(inpainter, "_lama", mock_lama_error)
    else:
        # Force lama available flag to test execution exception handling
        inpainter._lama_available = True
        inpainter._lama = mock_lama_error

    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.putText(img, "OOM", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    b = TranslationBlock.from_pixel_box(40, 60, 160, 140, 200, 200, original_text="OOM")

    erased = inpainter.inpaint(img, [b])
    assert erased is not None
    assert erased.shape == img.shape


def test_hardware_gpu_detection():
    info = get_gpu_info()
    assert isinstance(info, dict)
    assert "cuda_available" in info
    assert "device_name" in info
    assert "compute_capability" in info
    assert "is_legacy_gpu" in info

    # Cleanup call should execute without raising
    cleanup_gpu_memory()


def test_merge_split_multiline_paragraph_bubble_user_sample():
    """
    Verifies that a paragraph split into two unequal chunks (e.g. 2 lines + 6 lines)
    within the same speech bubble/narration box is properly merged into one block.
    """
    boxes = [
        {
            "xmin": 20, "ymin": 40, "xmax": 480, "ymax": 75,
            "text": "Emergency Sexual Service Submissive Seat or ES3\nseat is a special seat implemented recently",
            "conf": 0.95
        },
        {
            "xmin": 18, "ymin": 78, "xmax": 482, "ymax": 195,
            "text": "in a few specialized airlines to handle emergency cases of\nHAHAA. A person sitting in this special seat is required\nto perform special services to a passenger in need.\nThe cabin crew will inform the person sitting in the\nseat before the take-off of the requirement.\nIf the passenger cannot perform the task, they can ask to change the seating.",
            "conf": 0.94
        }
    ]
    merged = merge_adjacent_boxes(boxes, img_w=600, img_h=400)
    assert len(merged) == 1
    assert "Emergency Sexual Service" in merged[0]["text"]
    assert "change the seating." in merged[0]["text"]
    assert merged[0]["xmin"] <= 20
    assert merged[0]["ymin"] == 40
    assert merged[0]["ymax"] == 195


def test_merge_adjacent_boxes_nested_child_does_not_overwrite_multiline_parent():
    """
    Regression test for 4K CTD nested duplicate detection:
    When a full multi-line parent box overlaps with a tiny enclosed bottom sub-box that
    happens to have higher single-line OCR confidence, the sub-box must NOT overwrite
    the parent box's full text or collapse its line_count.
    """
    parent_text = (
        "(Suk) Can you be more specific, Ms Yuna?\n"
        "(Yuna) \"I'm cumming even now!\"\n"
        "(Jun) \"So you're cumming now or what?\"\n"
        "(Yuna) \"I don't know! I want to cum!\"\n"
        "(Suk) \"We're blocking orgasm with electrical pulses.\"\n"
        "(Yuna) \"I don't care how you're doing this! Just Stop!!\""
    )
    boxes = [
        {
            "xmin": 1742, "ymin": 700, "xmax": 2621, "ymax": 2056,
            "text": parent_text,
            "conf": 0.5969,
            "line_count": 18,
            "polygon": [[1742, 700], [2621, 700], [2621, 2056], [1742, 2056]],
        },
        {
            "xmin": 1807, "ymin": 1855, "xmax": 2540, "ymax": 1977,
            "text": 'una) [ don t care how youre doing this Just Stopll"',
            "conf": 0.6918,
            "line_count": 1,
            "polygon": [[1807, 1855], [2540, 1855], [2540, 1977], [1807, 1977]],
        },
    ]
    merged = merge_adjacent_boxes(boxes, img_w=3840, img_h=2160)
    assert len(merged) == 1
    assert "(Suk) Can you be more specific" in merged[0]["text"]
    assert "(Jun)" in merged[0]["text"]
    assert merged[0]["line_count"] >= 6

    # Also verify vertical Japanese column does not duplicate an enclosed sub-box
    v_boxes = [
        {"xmin": 500, "ymin": 100, "xmax": 560, "ymax": 420, "text": "本当に大丈夫ですか？\nはい、問題ありません。", "conf": 0.80, "line_count": 2},
        {"xmin": 506, "ymin": 310, "xmax": 554, "ymax": 410, "text": "問題ありません", "conf": 0.96, "line_count": 1},
    ]
    v_merged = merge_adjacent_boxes(v_boxes, img_w=1000, img_h=1000)
    assert len(v_merged) == 1
    assert v_merged[0]["text"].count("問題ありません") == 1


def test_stroked_mask_and_erase_black_text_white_outline_over_mixed_and_colored_bg():
    """
    Regression test for incomplete erasure of black-fill + white-outline text:
    Saturated yellow/warm background elements touching white outlines or floor stripes
    must not trigger the chromatic-only branch or drop dark-core glyph strokes.
    """
    # 1. Mixed dark leather (left) + textured yellow floor with white stripe (right)
    scene = np.full((150, 420, 3), (24, 24, 22), dtype=np.uint8)
    scene[:, 240:] = (55, 175, 210)
    cv2.line(scene, (240, 95), (419, 120), (235, 235, 235), 5)
    # Mild texture on dark side so is_uniform=False
    scene[::2, :240] = (32, 30, 26)

    core_ref = np.zeros((150, 420), dtype=np.uint8)
    cv2.putText(scene, "Dark+White", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (248, 248, 248), 8, cv2.LINE_AA)
    cv2.putText(scene, "Dark+White", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (6, 6, 6), 3, cv2.LINE_AA)
    cv2.putText(core_ref, "Dark+White", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 255, 3, cv2.LINE_AA)

    mask = get_stroked_text_mask(scene)
    assert mask is not None
    assert np.count_nonzero((core_ref > 0) & (mask == 0)) == 0
    # Left dark-side glyph strokes must be covered, not skipped
    assert np.count_nonzero((core_ref[:, :240] > 0) & (mask[:, :240] == 0)) == 0

    # End-to-end unboxed + InpaintEngine erasure must leave no white halo pixels on either side
    from desktop.core.inpaint_engine import InpaintEngine
    block = {
        "id": "b_stroked_split",
        "type": "bubble",
        "polygon": [[20, 42], [385, 42], [385, 96], [20, 96]],
        "xmin": 20 / 420 * 100.0,
        "ymin": 42 / 150 * 100.0,
        "xmax": 385 / 420 * 100.0,
        "ymax": 96 / 150 * 100.0,
        "bg_color": "#1A1816",
        "text_color": "#FFFFFF",
        "translated_text": "test",
    }
    erased = InpaintEngine(mode="opencv_telea").inpaint(scene, [block])
    left_band = cv2.cvtColor(erased[45:95, 25:230], cv2.COLOR_BGR2GRAY)
    assert np.count_nonzero(left_band > 165) == 0

    # 2. Pure saturated yellow canvas & interior yellow block behind black-fill + white-outline text
    for interior_only in (False, True):
        canvas = np.full((140, 340, 3), (35, 35, 35) if interior_only else (40, 200, 240), dtype=np.uint8)
        if interior_only:
            canvas[20:120, 130:270] = (40, 200, 240)
        ref = np.zeros((140, 340), dtype=np.uint8)
        cv2.putText(canvas, "Wait!", (75, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 8, cv2.LINE_AA)
        cv2.putText(canvas, "Wait!", (75, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (8, 8, 8), 3, cv2.LINE_AA)
        cv2.putText(ref, "Wait!", (75, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 255, 3, cv2.LINE_AA)
        m = get_stroked_text_mask(canvas)
        assert m is not None
        assert np.count_nonzero((ref > 0) & (m == 0)) == 0
        assert np.count_nonzero(m) < m.size * 0.45

    # 3. Mixed chromatic + black text with white outlines, and pure red text on dark bg
    mixed = np.full((150, 320, 3), (35, 35, 35), dtype=np.uint8)
    m_ref = np.zeros((150, 320), dtype=np.uint8)
    for y_pos, txt, col in [(55, "Pink", (130, 35, 210)), (115, "Black", (8, 8, 8))]:
        cv2.putText(mixed, txt, (45, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 7, cv2.LINE_AA)
        cv2.putText(mixed, txt, (45, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3, cv2.LINE_AA)
        cv2.putText(m_ref, txt, (45, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3, cv2.LINE_AA)
    m_mix = get_stroked_text_mask(mixed)
    assert m_mix is not None
    assert np.count_nonzero((m_ref > 0) & (m_mix == 0)) == 0

    red_dark = np.full((120, 280, 3), (20, 25, 30), dtype=np.uint8)
    r_ref = np.zeros((120, 280), dtype=np.uint8)
    cv2.putText(red_dark, "SFX!", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 7, cv2.LINE_AA)
    cv2.putText(red_dark, "SFX!", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 35, 230), 3, cv2.LINE_AA)
    cv2.putText(r_ref, "SFX!", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3, cv2.LINE_AA)
    m_red = get_stroked_text_mask(red_dark)
    assert m_red is not None
    assert np.count_nonzero((r_ref > 0) & (m_red == 0)) == 0
    assert np.count_nonzero(m_red) < m_red.size * 0.35


def test_stroked_mask_high_res_and_soft_outer_glow_coverage():
    """High-res pages (e.g. 2.5x-4K) and soft Gaussian outer glows around black/chromatic text
    must cover the entire outer fade ramp (gray ~ 50..165) without leaving white halo ghosts,
    and chromatic thin AA punctuation near text lines must also be covered."""
    from app.core.inpaint.color_analyzer import get_stroked_text_mask

    # 1. High-res (~2.5x / 3x) thick outline + soft Gaussian outer glow on dark leather background
    for scale, img_dim in [(2.5, 2560), (3.0, 3072)]:
        h, w = int(160 * scale), int(460 * scale)
        bg = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
        glow_src = np.zeros((h, w), dtype=np.float32)
        org = (int(45 * scale), int(95 * scale))
        font_scale = 1.0 * scale
        cv2.putText(
            glow_src, "This is it.", org, cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, 255.0, max(3, int(round(6 * scale))), cv2.LINE_AA
        )
        k = int(round(9 * scale)) | 1
        glow_blur = cv2.GaussianBlur(glow_src, (k, k), 2.4 * scale)
        canvas = np.clip(bg.astype(np.float32) + np.expand_dims(glow_blur * 1.3, 2), 0, 255).astype(np.uint8)
        cv2.putText(
            canvas, "This is it.", org, cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (6, 6, 6), max(2, int(round(2.5 * scale))), cv2.LINE_AA
        )

        m = get_stroked_text_mask(canvas, img_max_dim=img_dim)
        assert m is not None
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        # Every visible outer-glow pixel significantly brighter than the dark background must be masked
        visible_glow = gray > 55
        assert np.count_nonzero(visible_glow) > 100
        uncovered = int(np.count_nonzero(visible_glow & (m == 0)))
        assert uncovered == 0, f"Scale {scale}x left {uncovered} soft-glow pixels unmasked"

    # 2. 1x extra-wide Gaussian outer glow when img_max_dim is 1024 (compact-halo TOPHAT auto-boost)
    w_bg = np.full((180, 420, 3), (22, 24, 28), dtype=np.uint8)
    w_halo = np.zeros((180, 420), dtype=np.float32)
    cv2.putText(w_halo, "Soft Glow", (35, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255.0, 9, cv2.LINE_AA)
    w_blur = cv2.GaussianBlur(w_halo, (21, 21), 5.0)
    w_canvas = np.clip(w_bg.astype(np.float32) + np.expand_dims(w_blur * 1.35, 2), 0, 255).astype(np.uint8)
    cv2.putText(w_canvas, "Soft Glow", (35, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (5, 5, 5), 3, cv2.LINE_AA)
    m_wide = get_stroked_text_mask(w_canvas, img_max_dim=1024)
    assert m_wide is not None
    w_gray = cv2.cvtColor(w_canvas, cv2.COLOR_BGR2GRAY)
    assert np.count_nonzero((w_gray > 60) & (m_wide == 0)) == 0

    # 3. Thin mid-saturation chromatic punctuation (e.g. AA pink quote mark) adjacent to white-wall text
    wall = np.full((110, 260, 3), (242, 242, 244), dtype=np.uint8)
    cv2.putText(wall, "Uniform", (35, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (125, 45, 225), 3, cv2.LINE_AA)
    # Place thin quote-like AA marks (~6-11px from "Uniform") with mid saturation (~62)
    cv2.line(wall, (167, 42), (167, 48), (130, 118, 180), 2)
    cv2.line(wall, (172, 42), (172, 48), (132, 120, 182), 2)
    m_wall = get_stroked_text_mask(wall, img_max_dim=1024)
    assert m_wall is not None
    assert m_wall[45, 167] == 255 and m_wall[45, 172] == 255


def test_merge_wide_4col_vertical_japanese_bubble():
    """A 4-column Japanese vertical speech bubble wider than tall still merges Right-to-Left."""
    from app.core.ocr.base import merge_adjacent_boxes
    boxes = [
        {"xmin": 260, "ymin": 100, "xmax": 280, "ymax": 190, "text": "一列", "conf": 0.95},
        {"xmin": 230, "ymin": 100, "xmax": 250, "ymax": 190, "text": "二列", "conf": 0.95},
        {"xmin": 200, "ymin": 100, "xmax": 220, "ymax": 190, "text": "三列", "conf": 0.95},
        {"xmin": 170, "ymin": 100, "xmax": 190, "ymax": 190, "text": "四列", "conf": 0.95},
    ]
    merged = merge_adjacent_boxes(boxes, img_w=1000, img_h=1000)
    assert len(merged) == 1
    assert merged[0]["text"] == "一列\n二列\n三列\n四列"


def test_halftone_screentone_stroked_text_mask_preserves_dots():
    """White-outlined black text over B&W manga halftone screentone must mask glyphs cleanly without 100% saturation."""
    from app.core.inpaint.color_analyzer import get_stroked_text_mask
    h, w = 160, 260
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)
    for y in range(0, h, 4):
        for x in range((y // 2) % 4, w, 4):
            canvas[y:y+2, x:x+2] = 45
    ref = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(canvas, "NANI?!", (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 8, cv2.LINE_AA)
    cv2.putText(canvas, "NANI?!", (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(ref, "NANI?!", (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3, cv2.LINE_AA)

    m = get_stroked_text_mask(canvas, img_max_dim=1024)
    assert m is not None
    assert np.count_nonzero((ref > 0) & (m == 0)) == 0
    assert np.count_nonzero(m) < m.size * 0.45
    # Clean corner screentone away from text must stay unmasked
    assert np.count_nonzero(m[0:20, 0:20]) == 0



def test_4k_multiline_stroked_text_mask_preserves_interline_background():
    """On 4K pages (img_max_dim=4096), get_stroked_text_mask must cover black strokes and white outer
    glow completely without over-dilating into 90-100% rectangular blobs across textured inter-line background."""
    from app.core.inpaint.color_analyzer import get_stroked_text_mask

    h, w = 220, 520
    yy, xx = np.mgrid[0:h, 0:w]
    # Mid-tone textured background (wall/curtain ripples ~96..122 gray)
    ripple = (110 + 10 * np.sin(xx * 0.09) + 6 * np.cos(yy * 0.14)).astype(np.uint8)
    canvas = np.stack([ripple, ripple, np.clip(ripple.astype(np.int16) + 2, 0, 255).astype(np.uint8)], axis=-1)

    glow_src = np.zeros((h, w), dtype=np.float32)
    text_ref = np.zeros((h, w), dtype=np.uint8)
    lines = [("First dialogue line.", (28, 72)), ("Second dialogue line.", (28, 152))]
    for txt, org in lines:
        cv2.putText(glow_src, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255.0, 6, cv2.LINE_AA)
    glow_blur = cv2.GaussianBlur(glow_src, (13, 13), 3.2)
    # Blend white outer glow around text over textured background
    alpha = np.clip(glow_blur / 180.0, 0.0, 1.0)[..., None]
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - alpha) + 255.0 * alpha, 0, 255).astype(np.uint8)
    for txt, org in lines:
        cv2.putText(canvas, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (2, 2, 2), 3, cv2.LINE_AA)
        cv2.putText(text_ref, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3, cv2.LINE_AA)

    m = get_stroked_text_mask(canvas, img_max_dim=4096)
    assert m is not None
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    # All black strokes and visible white glow (>145) must be masked
    assert np.count_nonzero((text_ref > 0) & (m == 0)) == 0
    assert np.count_nonzero((gray > 145) & (m == 0)) == 0
    # Must not saturate into a 90-100% solid rectangular blob on 4K pages
    assert np.count_nonzero(m) < m.size * 0.65
    # Textured band midway between the two lines (y ~ 104..116) must stay unmasked
    assert np.count_nonzero(m[104:116, 40:480] == 0) > (12 * 440) * 0.5



def test_bordered_dark_and_translucent_oval_bubbles_clean_erasure():
    """
    Regression test for dark/translucent/light oval bubbles with contrasting thin borders and un-stroked
    interior text whose OCR bounding boxes clip the oval outline:
    1. Must NOT be hijacked by false border-only get_stroked_text_mask hits (which left 100% text unerased).
    2. Must erase 100% of interior letters via InpaintEngine while preserving the crisp bubble border.
    """
    from desktop.core.inpaint_engine import InpaintEngine
    from app.core.inpaint.color_analyzer import get_stroked_text_mask, extract_coherent_bubble_text_mask

    # 1. Translucent dark gray-brown (#4F4840) oval with white border + un-stroked white text
    bg_page = np.full((200, 180, 3), (125, 155, 190), dtype=np.float32)
    yy, xx = np.mgrid[0:200, 0:180]
    bg_page += ((np.sin(xx * 0.5) + np.cos(yy * 0.5)) * 10.0)[..., None]
    canvas = np.clip(bg_page, 0, 255).astype(np.uint8)
    oval_fill = ((xx - 90) / 48.0) ** 2 + ((yy - 100) / 62.0) ** 2 <= 1.0
    canvas[oval_fill] = np.clip(
        canvas[oval_fill].astype(np.float32) * 0.15 + np.array([64, 72, 79]) * 0.85, 0, 255
    ).astype(np.uint8)
    cv2.ellipse(canvas, (90, 100), (48, 62), 0, 0, 360, (248, 248, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, "NON", (58, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, "HO", (64, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (250, 250, 250), 2, cv2.LINE_AA)

    # Corner-grazed OCR bounding box overlapping the white oval ring
    x1, y1, x2, y2 = 50, 44, 130, 156
    block = {
        "id": "b_dark_oval",
        "type": "bubble",
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "xmin": x1 / 180 * 100.0,
        "ymin": y1 / 200 * 100.0,
        "xmax": x2 / 180 * 100.0,
        "ymax": y2 / 200 * 100.0,
        "bg_color": "#4F4840",
        "text_color": "#FFFFFF",
        "translated_text": "test",
    }
    for mode in ("opencv_telea", "auto"):
        erased = InpaintEngine(mode=mode).inpaint(canvas, [block])
        interior_gray = cv2.cvtColor(erased[66:132, 60:120], cv2.COLOR_BGR2GRAY)
        assert np.count_nonzero(interior_gray > 140) == 0, f"Mode {mode} left un-erased white text inside dark oval"
        # Top white oval outline peak (90, 38) must remain intact
        assert int(np.min(erased[38, 90])) > 200

    # 2. Solid dark (#1E1E1E) oval with white border + un-stroked white text: must preserve white ring
    dark_oval = np.full((200, 180, 3), (130, 160, 195), dtype=np.uint8)
    cv2.ellipse(dark_oval, (90, 100), (48, 62), 0, 0, 360, (30, 30, 30), -1)
    cv2.ellipse(dark_oval, (90, 100), (48, 62), 0, 0, 360, (248, 248, 248), 2, cv2.LINE_AA)
    cv2.putText(dark_oval, "NON", (58, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (252, 252, 252), 2, cv2.LINE_AA)
    cv2.putText(dark_oval, "HO", (64, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (252, 252, 252), 2, cv2.LINE_AA)
    erased_blk = InpaintEngine(mode="opencv_telea").inpaint(dark_oval, [block])
    assert np.count_nonzero(cv2.cvtColor(erased_blk[66:132, 60:120], cv2.COLOR_BGR2GRAY) > 140) == 0
    assert int(np.min(erased_blk[38, 90])) > 200

    # 3. White oval with black outline grazed at corners: must erase interior black text cleanly
    white_oval = np.full((200, 180, 3), (85, 70, 60), dtype=np.uint8)
    cv2.ellipse(white_oval, (90, 100), (50, 60), 0, 0, 360, (252, 252, 252), -1)
    cv2.ellipse(white_oval, (90, 100), (50, 60), 0, 0, 360, (12, 12, 12), 3, cv2.LINE_AA)
    cv2.putText(white_oval, "YES", (60, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 2, cv2.LINE_AA)
    cv2.putText(white_oval, "OK", (66, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 2, cv2.LINE_AA)
    wx1, wy1, wx2, wy2 = 46, 45, 134, 155
    w_block = {
        "id": "b_white_oval",
        "type": "bubble",
        "polygon": [[wx1, wy1], [wx2, wy1], [wx2, wy2], [wx1, wy2]],
        "xmin": wx1 / 180 * 100.0,
        "ymin": wy1 / 200 * 100.0,
        "xmax": wx2 / 180 * 100.0,
        "ymax": wy2 / 200 * 100.0,
    }
    erased_wh = InpaintEngine(mode="opencv_telea").inpaint(white_oval, [w_block])
    assert np.count_nonzero(cv2.cvtColor(erased_wh[65:135, 58:122], cv2.COLOR_BGR2GRAY) < 150) == 0
    assert int(np.max(erased_wh[40, 90])) < 40

    # 4. Guardrail: true stroked text with white outer glow on dark leather must keep using stroked_mask
    bg_d = np.full((160, 360, 3), (18, 20, 26), dtype=np.uint8)
    g_src = np.zeros((160, 360), dtype=np.float32)
    cv2.putText(g_src, "Stroked", (45, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255.0, 7, cv2.LINE_AA)
    g_blur = cv2.GaussianBlur(g_src, (13, 13), 2.5)
    dark_stroked = np.clip(bg_d.astype(np.float32) + np.expand_dims(g_blur * 1.3, 2), 0, 255).astype(np.uint8)
    cv2.putText(dark_stroked, "Stroked", (45, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (6, 6, 6), 3, cv2.LINE_AA)
    sx1, sy1, sx2, sy2 = 30, 40, 280, 125
    sm_s = get_stroked_text_mask(dark_stroked[sy1:sy2, sx1:sx2], img_max_dim=1024)
    assert sm_s is not None
    assert extract_coherent_bubble_text_mask(
        dark_stroked, dark_stroked[sy1:sy2, sx1:sx2], sx1, sy1, sx2, sy2, (20, 20, 20), stroked_mask_in_crop=sm_s
    ) is None


def test_flat_white_coherent_bubble_solid_fills_without_lama_and_cleans_overhangs():
    """
    Regression test for pure-white speech bubbles whose tight OCR box clips a character stroke
    or grazes the black bubble border:
    1. Must direct solid-fill instead of routing to LaMa (avoiding hallucinated black streaks/dots).
    2. Must absorb 2px clipped glyph overhang tips and detached punctuation dots outside the tight box.
    3. Must preserve 100% of the curved black bubble border outline.
    """
    from desktop.core.inpaint_engine import InpaintEngine
    from app.core.inpaint.color_analyzer import extract_coherent_bubble_text_mask

    canvas = np.full((260, 200, 3), 180, dtype=np.uint8)
    cv2.ellipse(canvas, (100, 130), (58, 102), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(canvas, (100, 130), (58, 102), 0, 0, 360, (10, 10, 10), 3)
    # Draw bold dark text where the right edge overhangs x2=130 by 3px, plus a tiny period dot 3px below y2=180
    cv2.rectangle(canvas, (76, 80), (133, 175), (12, 12, 12), 3)
    cv2.circle(canvas, (100, 184), 2, (12, 12, 12), -1)

    # Tight OCR box grazing bottom/sides slightly and clipping 3px right overhang + bottom dot
    x1, y1, x2, y2 = 60, 74, 130, 180
    crop = canvas[y1:y2, x1:x2]
    det = extract_coherent_bubble_text_mask(canvas, crop, x1, y1, x2, y2, (255, 255, 255), return_details=True)
    assert det is not None
    _, _, _, is_flat_solid = det
    assert is_flat_solid is True

    block = {
        "id": "b_tight_white",
        "type": "bubble",
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "xmin": x1 / 200 * 100.0,
        "ymin": y1 / 260 * 100.0,
        "xmax": x2 / 200 * 100.0,
        "ymax": y2 / 260 * 100.0,
        "bg_color": "#FFFFFF",
        "translated_text": "中文测试",
    }

    eng = InpaintEngine(mode="auto")
    # Sabotage _lama to prove flat white bubbles NEVER invoke LaMa
    called = []
    eng._lama = lambda *a, **kw: called.append(True)
    eng._lama_available = True
    erased = eng.inpaint(canvas, [block])
    assert called == [], "Flat solid white bubble must direct solid-fill without calling LaMa!"

    # Interior + 3px right overhang + bottom punctuation dot must all be pure white
    interior = cv2.cvtColor(erased[76:188, 72:136], cv2.COLOR_BGR2GRAY)
    assert np.count_nonzero(interior < 240) == 0, "Clipped stroke overhang and punctuation dot must be cleanly erased"
    # Curved black bubble outline on left (42, 130) and right (158, 130) must stay intact
    assert int(erased[130, 42, 0]) < 40
    assert int(erased[130, 158, 0]) < 40


def test_dense_narrow_white_box_relaxes_bg_iqr_without_affecting_non_dense_crops():
    """
    Regression test for Defect 4A (e.g. narrow dense-white box 21x91 inside a #FFFFFF bubble):
    1. When dense_white_bubble=True and bg_iqr is in (6.0, 10.0], extract_coherent_bubble_text_mask
       must return is_flat_solid=True and (255, 255, 255), and InpaintEngine must solid-fill
       without invoking LaMa.
    2. When dense_white_bubble=False (eff_dom >= 0.58) and bg_iqr > 6.0, is_flat_solid must stay False.
    """
    from desktop.core.inpaint_engine import InpaintEngine
    from app.core.inpaint.color_analyzer import extract_coherent_bubble_text_mask

    # 1. Narrow 21x91 dense-white box inside a solid #FFFFFF bubble (8px ring all 255)
    canvas = np.full((150, 100, 3), 255, dtype=np.uint8)
    x1, y1, x2, y2 = 40, 30, 61, 121  # 21x91 crop (1911 px)
    crop = canvas[y1:y2, x1:x2]
    # Dense black glyphs (~49.9% of 21x91 box, <55% in center) + subtle off-white fringe (247)
    # -> eff_dom ~ 0.50 (in [0.40, 0.58)) so dense_white_bubble=True, and bg_iqr = 8.0 (in (6.0, 10.0])
    crop[4:87, 2:19] = (247, 247, 247)
    for gy in range(6, 86, 13):
        crop[gy:gy + 7, 2:19] = (10, 10, 10)
    crop[6:85, 3:5] = (10, 10, 10)
    crop[6:85, 16:18] = (10, 10, 10)

    # Confirm our synthetic crop actually exercises the 6.0 < bg_iqr <= 10.0 band
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bg_vals = gray[np.abs(gray.astype(np.float32) - 255.0) < 35.0]
    q75, q25 = np.percentile(bg_vals, [75, 25])
    assert 6.0 < float(q75 - q25) <= 10.0

    det = extract_coherent_bubble_text_mask(
        canvas, crop, x1, y1, x2, y2, (255, 255, 255), return_details=True
    )
    assert det is not None
    tm_clean, bgr_tuple, _, is_flat_solid = det
    assert bgr_tuple == (255, 255, 255)
    assert is_flat_solid is True
    assert np.count_nonzero(tm_clean) > 100

    # Verify InpaintEngine direct-fills clean white without calling LaMa
    block = {
        "id": "b_dense_narrow_white",
        "type": "bubble",
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "xmin": x1 / 100.0 * 100.0,
        "ymin": y1 / 150.0 * 100.0,
        "xmax": x2 / 100.0 * 100.0,
        "ymax": y2 / 150.0 * 100.0,
        "bg_color": "#FFFFFF",
        "translated_text": "换个心情",
    }
    eng = InpaintEngine(mode="auto")
    called = []
    eng._lama = lambda *a, **kw: called.append(True)
    eng._lama_available = True
    erased = eng.inpaint(canvas, [block])
    assert called == [], "Dense narrow flat-white bubble must solid-fill without calling LaMa"
    assert np.count_nonzero(cv2.cvtColor(erased[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) < 245) == 0

    # 2. Non-dense-white crop (eff_dom >= 0.58 => dense_white_bubble=False) with bg_iqr > 6.0
    non_dense = np.full((150, 100, 3), 255, dtype=np.uint8)
    nd_crop = non_dense[y1:y2, x1:x2]
    # ~11% dark text, ~89% background (~70% of bg at 248, ~30% of bg at 255) => eff_dom ~ 0.89 >= 0.58, bg_iqr = 7.0
    nd_crop[4:87, 2:19] = (248, 248, 248)
    nd_crop[20:32, 6:15] = (10, 10, 10)
    nd_crop[55:67, 6:15] = (10, 10, 10)
    nd_gray = cv2.cvtColor(nd_crop, cv2.COLOR_BGR2GRAY)
    nd_bg = nd_gray[np.abs(nd_gray.astype(np.float32) - 255.0) < 35.0]
    nd_q75, nd_q25 = np.percentile(nd_bg, [75, 25])
    assert 6.0 < float(nd_q75 - nd_q25) <= 10.0

    nd_det = extract_coherent_bubble_text_mask(
        non_dense, nd_crop, x1, y1, x2, y2, (255, 255, 255), return_details=True
    )
    assert nd_det is not None
    assert nd_det[3] is False


def test_anime_lama_model_cache_download_and_env_isolation(tmp_path, monkeypatch):
    """
    Verifies that anime-manga-big-lama.pt is resolved from local cache without network,
    downloads atomically on cache miss (never silently falling back to photo big-lama.pt),
    honors explicit LAMA_MODEL override, and restores os.environ cleanly after loading.
    """
    import os
    import sys
    import types
    import pytest
    from app.core.inpaint import lama_engine

    monkeypatch.delenv("LAMA_MODEL", raising=False)
    monkeypatch.delenv("ANIME_LAMA_URL", raising=False)

    cache_file = tmp_path / "anime-manga-big-lama.pt"

    # 1. Cache miss -> downloads atomically into cache_file and verifies min_bytes
    dl_calls = []

    def fake_download(url, part_path, timeout=45.0, max_attempts=4):
        dl_calls.append(url)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        part_path.write_bytes(b"anime-lama-weights" * 8)

    monkeypatch.setattr(lama_engine, "_download_file_resumable", fake_download)
    resolved = lama_engine.resolve_anime_lama_model_path(
        cache_path=cache_file,
        download_urls=["https://example.invalid/anime-manga-big-lama.pt"],
        min_bytes=64,
    )
    assert resolved == cache_file
    assert cache_file.is_file()
    assert not cache_file.with_suffix(".pt.part").exists()
    assert dl_calls == ["https://example.invalid/anime-manga-big-lama.pt"]

    # 2. Cache hit -> zero network calls
    dl_calls.clear()
    resolved_hit = lama_engine.resolve_anime_lama_model_path(
        cache_path=cache_file,
        download_urls=["https://example.invalid/anime-manga-big-lama.pt"],
        min_bytes=64,
    )
    assert resolved_hit == cache_file
    assert dl_calls == []

    # 3. load_anime_lama_model passes resolved path via LAMA_MODEL and restores env afterwards
    seen_env = []

    class FakeSimpleLama:
        def __init__(self):
            seen_env.append(os.environ.get("LAMA_MODEL"))

    fake_mod = types.ModuleType("simple_lama_inpainting")
    fake_mod.SimpleLama = FakeSimpleLama
    monkeypatch.setattr(lama_engine, "_ANIME_LAMA_MIN_BYTES", 64)
    monkeypatch.setattr(lama_engine, "resolve_anime_lama_model_path", lambda cache_path=None: cache_file)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "simple_lama_inpainting", fake_mod)
        inst = lama_engine.load_anime_lama_model(cache_path=cache_file)
        assert isinstance(inst, FakeSimpleLama)
    assert seen_env == [str(cache_file)]
    assert "LAMA_MODEL" not in os.environ

    # 4. Explicit missing LAMA_MODEL raises FileNotFoundError; failed download raises RuntimeError
    monkeypatch.undo()
    monkeypatch.setenv("LAMA_MODEL", str(tmp_path / "nonexistent.pt"))
    with pytest.raises(FileNotFoundError):
        lama_engine.resolve_anime_lama_model_path(cache_path=cache_file)

    monkeypatch.delenv("LAMA_MODEL", raising=False)
    empty_target = tmp_path / "missing_cache.pt"
    monkeypatch.setattr(
        lama_engine,
        "_download_file_resumable",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")),
    )
    with pytest.raises(RuntimeError, match="anime-manga-big-lama.pt"):
        lama_engine.resolve_anime_lama_model_path(cache_path=empty_target, min_bytes=64)

