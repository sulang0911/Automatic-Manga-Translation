import cv2
import numpy as np

from app.core.inpaint.color_analyzer import extract_coherent_bubble_text_mask
from app.core.models import TranslationBlock
from app.core.ocr.ctd_engine import _refine_light_bubble_boxes
from app.core.typography.engine import (
    TypographyEngine,
    _detect_block_emphasis_level,
    _estimate_source_dialogue_size,
)
from desktop.core.inpaint_engine import InpaintEngine


def _make_touching_white_bubbles():
    """Creates a synthetic manga page with two touching white oval bubbles separated by a crisp black outline."""
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Draw panel background slightly white/light-gray around two touching white bubbles
    cv2.rectangle(img, (20, 20), (780, 580), (220, 220, 220), -1)
    # Right bubble (behind)
    cv2.ellipse(img, (500, 300), (110, 170), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (500, 300), (110, 170), 0, 0, 360, (0, 0, 0), 5)
    # Left bubble (overlapping in front on the left side of the right bubble)
    cv2.ellipse(img, (320, 310), (120, 180), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (320, 310), (120, 180), 0, 0, 360, (0, 0, 0), 5)

    # Interior dark vertical columns inside right bubble (2 columns, upright)
    # Right column (shorter)
    for y in (220, 255):
        cv2.rectangle(img, (525, y), (547, y + 22), (0, 0, 0), -1)
    # Left column (taller)
    for y in (225, 260, 295, 330, 365):
        cv2.rectangle(img, (485, y), (507, y + 22), (0, 0, 0), -1)

    # Interior dark vertical columns inside left bubble
    for x in (345, 305, 265):
        for y in (220, 260, 300, 340):
            cv2.rectangle(img, (x, y), (x + 22, y + 22), (0, 0, 0), -1)

    return img


def test_white_on_white_bubble_border_preserved_during_inpaint():
    """A sloppy box crossing a black outline between two white bubbles must erase text without erasing the outline."""
    img = _make_touching_white_bubbles()
    # Sloppy tilted box around right bubble that crosses the left bubble's black arc at x~440
    px1, py1, px2, py2 = 415, 190, 575, 420
    crop = img[py1:py2, px1:px2]

    res = extract_coherent_bubble_text_mask(
        img, crop, px1, py1, px2, py2, (255, 255, 255), return_details=True
    )
    assert res is not None
    tm_clean, _, border_arcs, is_flat = res
    assert is_flat is True
    assert int(np.count_nonzero(border_arcs)) > 150, "Crossing bubble outline must be classified as protected border_arcs"

    # Full InpaintEngine run must erase the interior glyphs while preserving the black outline pixels
    blk = {
        "xmin": px1 / 800.0 * 100.0,
        "ymin": py1 / 600.0 * 100.0,
        "xmax": px2 / 800.0 * 100.0,
        "ymax": py2 / 600.0 * 100.0,
        "type": "bubble",
        "bg_color": "#FFFFFF",
        "original_text": "あっミユキさんは",
        "translated_text": "啊美雪小姐",
    }
    inp = InpaintEngine(mode="opencv_telea")
    erased = inp.inpaint(img, [blk])

    # Interior glyph at (495, 305) must be erased to white
    assert int(erased[305, 495, 0]) > 240
    # Black border arc of the left bubble inside the box (around x=438..442, y=310) must remain dark!
    border_strip = cv2.cvtColor(erased[305:315, 430:448], cv2.COLOR_BGR2GRAY)
    assert int(border_strip.min()) < 40, "Black speech-bubble border between touching white bubbles was erased!"


def test_refine_light_bubble_boxes_tightens_border_crossing_box():
    """Sloppy CTD box crossing into an adjacent bubble is tightened onto its own bubble ink with upright line_count=2."""
    img = _make_touching_white_bubbles()
    sloppy_box = {
        "xmin": 415,
        "ymin": 190,
        "xmax": 575,
        "ymax": 420,
        "text": "",
        "conf": 0.95,
        "polygon": [[435, 190], [575, 210], [555, 420], [415, 400]],
        "angle": 10.0,
        "lines": [],
        "line_count": 1,
    }
    refined = _refine_light_bubble_boxes([sloppy_box], img)
    assert len(refined) == 1
    rb = refined[0]
    assert rb["xmin"] >= 460, f"Tightened box should stay strictly right of neighbor border, got xmin={rb['xmin']}"
    assert rb["xmax"] <= 565
    assert rb["angle"] == 0.0
    assert rb["line_count"] == 2

    # Hollow symbol (like '♡' / '○') at bottom of column must NOT be dropped due to its own interior white label
    img_h = img.copy()
    cv2.circle(img_h, (496, 420), 18, (0, 0, 0), 3)  # hollow circle with large white interior hole
    sloppy_with_hollow = dict(sloppy_box, ymax=455)
    refined_h = _refine_light_bubble_boxes([sloppy_with_hollow], img_h)
    assert len(refined_h) == 1
    assert refined_h[0]["ymax"] >= 435, f"Hollow symbol at column bottom was clipped: ymax={refined_h[0]['ymax']}"


def test_refine_light_bubble_boxes_splits_diagonal_peanut_lobe_and_two_bubbles():
    """Single CTD box covering diagonally-offset peanut lobes or two distinct bubbles splits cleanly."""
    # 1. Conjoined diagonal 2-lobe peanut bubble on white page margin
    img = np.full((600, 700, 3), 255, dtype=np.uint8)
    # Draw peanut outline: two overlapping ovals merged into one white interior with black contour
    mask = np.zeros((600, 700), dtype=np.uint8)
    cv2.ellipse(mask, (430, 210), (75, 105), 0, 0, 360, 255, -1)
    cv2.ellipse(mask, (315, 345), (90, 120), 0, 0, 360, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (0, 0, 0), 5)

    # Upper-right lobe text (1 column: dots)
    for y in range(155, 240, 18):
        cv2.rectangle(img, (425, y), (437, y + 10), (0, 0, 0), -1)
    # Lower-left lobe text (2 vertical columns, strictly below upper-right lobe)
    for x in (325, 275):
        for y in (270, 310, 350, 390):
            cv2.rectangle(img, (x, y), (x + 26, y + 26), (0, 0, 0), -1)

    merged_peanut_box = {
        "xmin": 245,
        "ymin": 135,
        "xmax": 460,
        "ymax": 445,
        "text": "",
        "conf": 0.9,
        "polygon": [[245, 135], [460, 135], [460, 445], [245, 445]],
        "angle": 0.0,
        "lines": [],
        "line_count": 1,
    }
    split_peanut = _refine_light_bubble_boxes([merged_peanut_box], img)
    assert len(split_peanut) == 2, f"Expected diagonal peanut bubble to split into 2 lobes, got {len(split_peanut)}"
    # Right-to-left ordering: upper-right lobe first, lower-left lobe second
    assert split_peanut[0]["xmin"] > split_peanut[1]["xmax"]
    assert split_peanut[1]["line_count"] == 2

    # 2. Two completely separate dark-outlined white bubbles merged into one CTD box
    img2 = _make_touching_white_bubbles()
    spanning_both = {
        "xmin": 250,
        "ymin": 200,
        "xmax": 565,
        "ymax": 405,
        "text": "",
        "conf": 0.9,
        "polygon": [[250, 200], [565, 200], [565, 405], [250, 405]],
        "angle": 0.0,
        "lines": [],
        "line_count": 1,
    }
    split_two = _refine_light_bubble_boxes([spanning_both], img2)
    assert len(split_two) == 2, f"Expected box spanning two separate bubbles to split into 2, got {len(split_two)}"
    assert split_two[0]["xmin"] > split_two[1]["xmax"]


def test_expand_blocks_never_invades_grazing_sibling():
    """Even if two sibling boxes slightly overlap by a few pixels in a shared white region, expansion must not invade the sibling."""
    page = np.full((800, 1000, 3), 200, dtype=np.uint8)
    # Single large enclosed white region containing two slightly-overlapping sibling boxes
    cv2.rectangle(page, (150, 150), (850, 650), (255, 255, 255), -1)
    cv2.rectangle(page, (150, 150), (850, 650), (0, 0, 0), 4)

    # Left sibling: x = 250..505, Right sibling: x = 495..700 (10px overlap)
    b_right = TranslationBlock(
        id="r",
        original_text="あっミユキさんは…",
        translated_text="啊，美雪小姐你……",
        xmin=49.5,
        ymin=25.0,
        xmax=70.0,
        ymax=70.0,
    )
    b_left = TranslationBlock(
        id="l",
        original_text="歳下なんでいいですよ",
        translated_text="毕竟我年纪小都可以哦",
        xmin=25.0,
        ymin=28.0,
        xmax=50.5,
        ymax=72.0,
    )

    exp = TypographyEngine.expand_blocks_into_bubble_interior(page, [b_right, b_left])
    if 0 in exp:
        rx, _, rw, _ = exp[0]
        assert rx >= 492, f"Right box invaded left sibling! Expanded xmin={rx} (orig=495)"
        assert rx + rw <= 845
    if 1 in exp:
        lx, _, lw, _ = exp[1]
        assert lx + lw <= 508, f"Left box invaded right sibling! Expanded xmax={lx + lw} (orig=505)"


def test_along_pitch_prevents_false_emphasis_on_undercounted_box():
    """Undercounted line_count=1 on a wide vertical box must not trigger false shout emphasis (even without font_size_pct)."""
    calm_blk = TranslationBlock(
        id="calm",
        original_text="あっミユキさんは…",
        translated_text="啊，美雪小姐你……",
        xmin=69.7,
        ymin=40.1,
        xmax=76.2,
        ymax=47.4,
        line_count=1,
    )
    est, raw, _ = _estimate_source_dialogue_size(
        calm_blk, w_img=6071, h_img=8598, box_w=394.0, box_h=621.0,
        is_vertical=True, orig_is_horizontal_script=False, hard_max=364.0,
    )
    assert raw <= 85.0, f"Expected vertical along_pitch (~81px) to cap raw_est, got {raw}"
    emp = _detect_block_emphasis_level(
        calm_blk.original_text, calm_blk.translated_text,
        raw_src_fs=raw, page_baseline_1x=100.0, is_sfx=False, has_page_baseline=True,
    )
    assert emp == 0, f"Calm dialogue falsely promoted to emphasis_level={emp}"

    # Genuine giant shout (240x850, 5 chars vs 100px page baseline) MUST still achieve emphasis_level=2
    shout_blk = TranslationBlock(
        id="shout",
        original_text="やめて！！",
        translated_text="住手！！",
        xmin=40.0,
        ymin=40.0,
        xmax=45.0,
        ymax=50.0,
        line_count=1,
    )
    _, raw_s, _ = _estimate_source_dialogue_size(
        shout_blk, w_img=6071, h_img=8598, box_w=240.0, box_h=850.0,
        is_vertical=True, orig_is_horizontal_script=False, hard_max=364.0,
    )
    emp_s = _detect_block_emphasis_level(
        shout_blk.original_text, shout_blk.translated_text,
        raw_src_fs=raw_s, page_baseline_1x=100.0, is_sfx=False, has_page_baseline=True,
    )
    assert emp_s == 2, f"Genuine giant shout lost emphasis_level=2 (got {emp_s})"


def test_spacious_big_bubble_fills_readably_while_small_bubbles_stay_compact():
    """Large roomy speech bubbles must not be crushed down to tiny text by smaller side bubbles on the same page."""
    from app.core.models import StyleConfig, TextDirection

    # Gray page background with 2 small compact white bubbles + 2 large spacious white ovals
    page = np.full((2400, 1800, 3), 140, dtype=np.uint8)
    # Small compact bubble 1 & 2 (left)
    cv2.ellipse(page, (300, 500), (90, 140), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (300, 500), (90, 140), 0, 0, 360, (0, 0, 0), 4)
    cv2.ellipse(page, (300, 1000), (90, 140), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (300, 1000), (90, 140), 0, 0, 360, (0, 0, 0), 4)
    # Large spacious oval bubble 3 & 4 (right)
    cv2.ellipse(page, (1200, 650), (220, 360), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (1200, 650), (220, 360), 0, 0, 360, (0, 0, 0), 4)
    cv2.ellipse(page, (1200, 1650), (220, 360), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (1200, 1650), (220, 360), 0, 0, 360, (0, 0, 0), 4)

    blocks = [
        TranslationBlock.from_pixel_box(
            245, 410, 355, 590, 1800, 2400,
            original_text="えっとあのね…", translated_text="那个呃我……",
            line_count=2, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock.from_pixel_box(
            245, 910, 355, 1090, 1800, 2400,
            original_text="ちょっと待って", translated_text="稍微等一下",
            line_count=2, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock.from_pixel_box(
            1100, 440, 1300, 860, 1800, 2400,
            original_text="今日はいい天気だから一緒に帰ろうよ",
            translated_text="今天天气真好，一起回去吧。",
            line_count=3, direction=TextDirection.VERTICAL.value,
        ),
        TranslationBlock.from_pixel_box(
            1100, 1440, 1300, 1860, 1800, 2400,
            original_text="本当に楽しかったねまた遊ぼうね",
            translated_text="今天真开心，下次再一起玩。",
            line_count=3, direction=TextDirection.VERTICAL.value,
        ),
    ]

    eng = TypographyEngine()
    drawn = {}
    orig_v = eng.vertical_layout.compute_layout

    def spy_v(text, font_size, *args, **kwargs):
        drawn[text] = float(font_size)
        return orig_v(text, font_size, *args, **kwargs)

    eng.vertical_layout.compute_layout = spy_v
    eng.render_page(page, blocks, StyleConfig(font_family="华康方圆体W7", font_size_scale=0.8, auto_fit_font_size=True))

    small_fs = drawn["那个呃我……"]
    big_fs = drawn["今天天气真好，一起回去吧。"]
    assert big_fs > small_fs * 1.20, f"Big spacious bubble ({big_fs:.1f}) was crushed close to small bubble ({small_fs:.1f})"
    assert big_fs >= 45.0, f"Big spacious bubble font size too small: {big_fs:.1f}"


def test_highres_unboxed_thick_white_halo_not_painted_white_on_shaded_or_dark_bg():
    """
    Unboxed black text with a thick 25-35px pure-white outline/halo on 6K shaded gray or pitch-black
    backgrounds must:
    1. Have 100% of its thick white outline captured by get_stroked_text_mask (leaving 0% white ring).
    2. NEVER be hijacked by extract_coherent_bubble_text_mask into a solid-white speech bubble fill.
    3. Erase seamlessly back to the underlying dark/gray background in InpaintEngine.
    """
    from app.core.inpaint.color_analyzer import get_stroked_text_mask

    for bg_val in (24, 90, 208):
        canvas = np.full((600, 500, 3), bg_val, dtype=np.uint8)
        # Draw a vertical column of dark glyphs surrounded by a thick ~22px pure-white halo (6K style)
        for y in (160, 260, 360):
            cv2.circle(canvas, (250, y), 46, (255, 255, 255), -1)
            cv2.rectangle(canvas, (226, y - 24), (274, y + 24), (10, 10, 10), -1)

        x1, y1, x2, y2 = 200, 110, 300, 410
        pad_s = 60
        exp_crop = canvas[y1 - pad_s:y2 + pad_s, x1 - pad_s:x2 + pad_s]
        sm = get_stroked_text_mask(exp_crop, img_max_dim=8598)
        assert sm is not None
        # Outer 6px ring outside sm must NOT sit on unmasked pure-white halo pixels!
        gray_e = cv2.cvtColor(exp_crop, cv2.COLOR_BGR2GRAY)
        outer = (cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0) & (sm == 0)
        assert float(np.mean(gray_e[outer] >= 235)) < 0.05, f"Unmasked white halo leaked at bg={bg_val}!"

        sm_in = sm[pad_s:pad_s + (y2 - y1), pad_s:pad_s + (x2 - x1)]
        coh = extract_coherent_bubble_text_mask(
            canvas, canvas[y1:y2, x1:x2], x1, y1, x2, y2, (bg_val, bg_val, bg_val),
            stroked_mask_in_crop=sm_in, return_details=True,
        )
        assert coh is None, f"Unboxed white-halo text on bg={bg_val} was falsely hijacked by coherent bubble fill!"

        # End-to-end InpaintEngine (opencv_telea fallback) must restore underlying bg_val, NOT paint white!
        blk = {
            "xmin": x1 / 500.0 * 100.0,
            "ymin": y1 / 600.0 * 100.0,
            "xmax": x2 / 500.0 * 100.0,
            "ymax": y2 / 600.0 * 100.0,
            "type": "bubble",
            "bg_color": f"#{bg_val:02X}{bg_val:02X}{bg_val:02X}",
            "original_text": "でも…",
            "translated_text": "可是……",
        }
        erased = InpaintEngine(mode="opencv_telea").inpaint(canvas, [blk])
        erased_gray = cv2.cvtColor(erased[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        assert float(np.mean(erased_gray >= 235)) < 0.05, f"Erased unboxed text turned into white blob on bg={bg_val}!"
        assert abs(float(np.median(erased_gray)) - bg_val) <= 15.0

    # Tight narrow column whose OCR box sits 100% inside the white halo (all 4 crop edges white),
    # while dark artwork surrounds the halo just outside the box (regression for page-5 left column).
    dark_hair = np.full((600, 400, 3), 12, dtype=np.uint8)
    cv2.rectangle(dark_hair, (158, 122), (242, 398), (255, 255, 255), -1)
    for y in (160, 260, 360):
        cv2.circle(dark_hair, (200, y), 44, (255, 255, 255), -1)
        cv2.rectangle(dark_hair, (176, y - 24), (224, y + 24), (8, 8, 8), -1)
    tx1, ty1, tx2, ty2 = 166, 130, 234, 390
    exp_hair = dark_hair[ty1 - 40:ty2 + 40, tx1 - 40:tx2 + 40]
    sm_hair = get_stroked_text_mask(exp_hair, img_max_dim=2048)
    assert sm_hair is not None
    sm_hair_in = sm_hair[40:40 + (ty2 - ty1), 40:40 + (tx2 - tx1)]
    coh_hair = extract_coherent_bubble_text_mask(
        dark_hair, dark_hair[ty1:ty2, tx1:tx2], tx1, ty1, tx2, ty2, (255, 255, 255),
        stroked_mask_in_crop=sm_hair_in, return_details=True,
    )
    assert coh_hair is None, "Tight white-halo column on dark hair must NOT be hijacked into solid white fill!"


def test_stroked_mask_seed_roi_protects_external_eye_while_capturing_thick_halo():
    """
    When pad_s expands a high-res stroked-text crop by ~60px around a text box that sits next
    to a character's eye/face, passing seed_roi must:
    1) Never seed/mask dark artwork (e.g. eye pupil/eyelid) outside seed_roi on adjacent white sclera;
    2) Still capture a thick ~30px white outer halo extending past seed_roi onto dark/gray artwork.
    """
    from app.core.inpaint.color_analyzer import get_stroked_text_mask

    canvas = np.full((600, 600, 3), 24, dtype=np.uint8)
    # Right side: bright character face/sclera + dark eye pupil at x=435..465 (35px outside box x2=400)
    canvas[120:540, 385:580] = 246
    cv2.circle(canvas, (448, 320), 16, (10, 10, 10), -1)  # external pupil
    cv2.ellipse(canvas, (448, 285), (42, 18), 0, 180, 360, (12, 12, 12), 8)  # external eyelid

    # Inside box x=180..400, y=140..460: black glyphs with thick 30px white halo extending left past x1=180
    for y in (195, 305, 415):
        cv2.circle(canvas, (220, y), 48, (255, 255, 255), -1)
        cv2.rectangle(canvas, (202, y - 18), (238, y + 18), (10, 10, 10), -1)

    x1, y1, x2, y2 = 180, 140, 400, 460
    pad_s = 60
    ex1, ey1, ex2, ey2 = x1 - pad_s, y1 - pad_s, x2 + pad_s, y2 + pad_s
    exp_crop = canvas[ey1:ey2, ex1:ex2]
    sm = get_stroked_text_mask(
        exp_crop,
        img_max_dim=8598,
        seed_roi=(x1 - ex1, y1 - ey1, x2 - ex1, y2 - ey1),
    )
    assert sm is not None

    # 1) External pupil (x=448, y=320) must remain completely unmasked (0% masked)
    px, py = 448 - ex1, 320 - ey1
    assert int(np.count_nonzero(sm[py - 16:py + 16, px - 16:px + 16])) == 0, "External eye pupil was wrongly masked!"

    # 2) Thick white halo poking left outside x1=180 (at x=174, y=305) must still be masked!
    hx, hy = 174 - ex1, 305 - ey1
    assert sm[hy, hx] == 255, "Outer white halo belonging to in-box glyph was missed!"


def test_route_a_neural_mask_isolates_active_block_protects_eye_and_captures_halo():
    """
    Route A end-to-end verification:
    1) Compact (half-res) neural text probability map upsamples cleanly per active block and
       strictly excludes adjacent ignored blocks' neural text pixels.
    2) Character eye/pupil right beside the text box remains 100% unmasked.
    3) Thick white halo around active stroked text on shaded/dark background is captured cleanly
       by expand_neural_inpaint_mask without painting a solid white blob via InpaintEngine.
    """
    from app.core.inpaint.color_analyzer import extract_neural_block_mask, expand_neural_inpaint_mask
    from desktop.core.inpaint_engine import InpaintEngine

    H, W = 600, 600
    canvas = np.full((H, W, 3), 26, dtype=np.uint8)
    # Bright character face/sclera + dark eye pupil right beside active box
    canvas[120:520, 355:560] = 238
    cv2.circle(canvas, (430, 300), 18, (8, 8, 8), -1)

    # Active block (x=150..340, y=140..440): dark glyphs with 26px white halo
    neural_full = np.zeros((H, W), dtype=np.uint8)
    for y in (190, 290, 390):
        cv2.circle(canvas, (235, y), 42, (255, 255, 255), -1)
        cv2.rectangle(canvas, (218, y - 16), (252, y + 16), (10, 10, 10), -1)
        cv2.rectangle(neural_full, (214, y - 20), (256, y + 20), 220, -1)

    # Separate ignored block on far left (x=25..90): also marked in neural_full, must NOT be erased!
    cv2.rectangle(canvas, (35, 240), (75, 320), (255, 255, 255), -1)
    cv2.rectangle(canvas, (45, 255), (65, 305), (10, 10, 10), -1)
    cv2.rectangle(neural_full, (42, 252), (68, 308), 230, -1)

    # Simulate compact CTD probability map (half-res)
    compact_mask = cv2.resize(neural_full, (300, 300), interpolation=cv2.INTER_AREA)

    res = extract_neural_block_mask(compact_mask, H, W, 150, 140, 340, 440)
    assert res is not None
    core_loc, (nx1, ny1, nx2, ny2) = res
    core_page = np.zeros((H, W), dtype=np.uint8)
    core_page[ny1:ny2, nx1:nx2] = core_loc
    box_page = np.zeros((H, W), dtype=np.uint8)
    box_page[140:440, 150:340] = 255

    expanded = expand_neural_inpaint_mask(canvas, core_page, box_page)
    # 1) Active text strokes & white halo are covered
    assert expanded[290, 235] == 255
    assert expanded[290, 198] == 255
    # 2) Eye pupil right next to box stays 100% untouched
    assert int(np.count_nonzero(expanded[282:318, 412:448])) == 0
    # 3) Ignored far-left block stays 100% untouched
    assert int(np.count_nonzero(expanded[240:320, 35:75])) == 0

    # 4) End-to-end InpaintEngine with explicit text_mask uses Route A and restores dark bg (not white blob)
    active_blk = {
        "xmin": 150 / W * 100.0,
        "ymin": 140 / H * 100.0,
        "xmax": 340 / W * 100.0,
        "ymax": 440 / H * 100.0,
        "type": "bubble",
        "bg_color": "#1A1A1A",
        "original_text": "汗とおしっこと…",
        "translated_text": "汗味和尿骚味……",
    }
    erased = InpaintEngine(mode="opencv_telea").inpaint(canvas, [active_blk], text_mask=compact_mask)
    # Eye pupil preserved
    assert int(np.mean(erased[292:308, 422:438])) < 20
    # Ignored left block preserved
    assert int(np.mean(erased[255:305, 45:65])) < 20
    # Active white halo erased back to dark background (not white blob)
    assert float(np.mean(cv2.cvtColor(erased[160:420, 185:285], cv2.COLOR_BGR2GRAY) >= 230)) < 0.05


def test_ctd_detect_returns_compact_neural_mask():
    """Verifies ComicTextDetectorEngine.detect returns a compact (<=1024px) neural mask instead of raw 6K mask_refined."""
    from unittest.mock import MagicMock
    from app.core.ocr.ctd_engine import ComicTextDetectorEngine

    eng = ComicTextDetectorEngine(use_gpu=False)
    mock_det = MagicMock()
    big_mask = np.zeros((2048, 1440), dtype=np.uint8)
    big_mask[400:600, 300:500] = 220
    mock_det.return_value = (big_mask, np.zeros((2048, 1440), dtype=np.uint8), [])
    eng._detector = mock_det

    _, compact = eng.detect(np.full((2048, 1440, 3), 255, dtype=np.uint8))
    assert compact is not None
    assert max(compact.shape[:2]) == 1024
    assert int(compact.max()) >= 200




