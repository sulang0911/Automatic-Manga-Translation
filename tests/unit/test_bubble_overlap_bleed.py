import pytest
import numpy as np
import cv2
from app.core.ocr.base import can_merge_pair, merge_adjacent_boxes
from desktop.core.ocr_engine import mask_crop_with_lines


class TestBubbleOverlapBleed:
    def test_multiline_block_does_not_swallow_overlapping_outside_box(self):
        b1_bubble = {
            'xmin': 246, 'ymin': 1028, 'xmax': 430, 'ymax': 1136,
            'text': 'Is this new dress also your sisters?',
            'line_count': 3,
            'lines': [
                [[267, 1031], [414, 1031], [414, 1061], [267, 1061]],
                [[268, 1067], [403, 1067], [403, 1097], [268, 1097]],
                [[249, 1103], [427, 1100], [427, 1130], [249, 1133]],
            ],
            'angle': 0.0
        }
        b2_outside = {
            'xmin': 360, 'ymin': 1123, 'xmax': 461, 'ymax': 1171,
            'text': 'qbout the',
            'line_count': 1,
            'angle': 0.0
        }
        assert not can_merge_pair(b1_bubble, b2_outside, 1536, 1536)
        assert not can_merge_pair(b2_outside, b1_bubble, 1536, 1536)

    def test_same_line_outside_fragments_still_merge_properly(self):
        b_what = {
            'xmin': 309, 'ymin': 1148, 'xmax': 370, 'ymax': 1181,
            'text': 'What',
            'line_count': 1,
            'angle': 0.0
        }
        b_about = {
            'xmin': 360, 'ymin': 1146, 'xmax': 461, 'ymax': 1175,
            'text': 'about the',
            'line_count': 1,
            'angle': 0.0
        }
        assert can_merge_pair(b_what, b_about, 1536, 1536)
        merged = merge_adjacent_boxes([b_what, b_about], 1536, 1536)
        assert len(merged) == 1
        assert 'What about the' in merged[0]['text']

    def test_row_box_deduplication_prevents_repeated_words(self):
        b1 = {
            'xmin': 564, 'ymin': 770, 'xmax': 670, 'ymax': 806,
            'text': 'F-Fuckl',
            'conf': 0.95,
            'angle': 0.0
        }
        b2 = {
            'xmin': 563, 'ymin': 768, 'xmax': 672, 'ymax': 806,
            'text': 'F-Fuckl',
            'conf': 0.88,
            'angle': 0.0
        }
        merged = merge_adjacent_boxes([b1, b2], 1536, 1536)
        assert len(merged) == 1
        assert merged[0]['text'] == 'F-Fuckl'
        assert 0.90 <= float(merged[0]['conf']) <= 1.0

    def test_mask_crop_with_lines_clears_corners(self):
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        box = {
            'xmin': 0, 'ymin': 0, 'xmax': 100, 'ymax': 100,
            'lines': [
                [[10, 10], [90, 10], [90, 40], [10, 40]]
            ],
            'bg_color': '#FFFFFF'
        }
        masked = mask_crop_with_lines(crop, box, bx1=0, by1=0)
        assert masked is not None
        assert np.array_equal(masked[80, 80], [255, 255, 255])
        assert np.array_equal(masked[25, 25], [0, 0, 0])

    def test_side_by_side_multiline_columns_do_not_merge_across_panel_gutter(self):
        # Dark CG 2-panel page with a bright white vertical panel divider (x=490..510)
        img = np.full((1000, 1000, 3), 40, dtype=np.uint8)
        img[:, 490:510] = 255

        # Left column (10 lines, x=150..460, y=350..950) and Right column (8 lines, x=530..920, y=620..960)
        left_lines = [[[150, 350 + i * 60], [460, 350 + i * 60], [460, 385 + i * 60], [150, 385 + i * 60]] for i in range(10)]
        right_lines = [[[530, 620 + i * 42], [920, 620 + i * 42], [920, 650 + i * 42], [530, 650 + i * 42]] for i in range(8)]
        b_left = {
            "xmin": 150, "ymin": 350, "xmax": 460, "ymax": 950,
            "text": "\n".join(f"L{i}" for i in range(10)), "conf": 0.95,
            "lines": left_lines, "line_count": 10,
        }
        b_right = {
            "xmin": 530, "ymin": 620, "xmax": 920, "ymax": 960,
            "text": "\n".join(f"R{i}" for i in range(8)), "conf": 0.95,
            "lines": right_lines, "line_count": 8,
        }
        assert not can_merge_pair(b_left, b_right, 1000, 1000, image=img)
        merged = merge_adjacent_boxes([b_left, b_right], img_w=1000, img_h=1000, image=img)
        assert len(merged) == 2

    def test_tight_single_line_continuation_merges_with_multiline_block(self):
        # Simulate top-right 7-line block + flush-left bottom continuation orphan (1 line)
        b_top = {
            "xmin": 100, "ymin": 50, "xmax": 500, "ymax": 330,
            "text": "\n".join(f"Line{i}" for i in range(7)), "conf": 0.95,
            "lines": [[[100, 50 + i * 40], [500, 50 + i * 40], [500, 80 + i * 40], [100, 80 + i * 40]] for i in range(7)],
            "line_count": 7,
        }
        b_orphan = {
            "xmin": 120, "ymin": 335, "xmax": 460, "ymax": 365,
            "text": "OrphanTail", "conf": 0.95,
            "lines": [[[120, 335], [460, 335], [460, 365], [120, 365]]],
            "line_count": 1,
        }
        assert can_merge_pair(b_top, b_orphan, 1000, 1000)
        merged = merge_adjacent_boxes([b_top, b_orphan], img_w=1000, img_h=1000)
        assert len(merged) == 1
        assert merged[0]["line_count"] == 8

    def test_conjoined_double_bubble_vertical_stacked_not_merged(self):
        """
        Reproduces vertically-stacked conjoined double bubbles (连体气泡 / 葫芦气泡) with an
        open white neck (no black line between lobes, same connected component) containing
        two multi-column vertical Japanese bubbles. Both lobes must remain separate.
        """
        h, w = 1200, 900
        canvas = np.full((h, w, 3), 180, dtype=np.uint8)
        # Draw conjoined figure-8 double bubble: two overlapping white lobes with black outline
        cv2.ellipse(canvas, (450, 340), (190, 210), 0, 0, 360, (0, 0, 0), 5)
        cv2.ellipse(canvas, (450, 760), (190, 210), 0, 0, 360, (0, 0, 0), 5)
        # Open white interior connecting both lobes across a pinched waist
        cv2.ellipse(canvas, (450, 340), (185, 205), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(canvas, (450, 760), (185, 205), 0, 0, 360, (255, 255, 255), -1)
        cv2.rectangle(canvas, (405, 510), (495, 590), (255, 255, 255), -1)

        b_top = {
            "xmin": 330, "ymin": 200, "xmax": 570, "ymax": 470,
            "text": "ちょっとだけここに縛っておくから",
            "line_count": 3,
            "lines": [
                [[500, 210], [560, 210], [560, 460], [500, 460]],
                [[420, 205], [480, 205], [480, 465], [420, 465]],
                [[340, 220], [400, 220], [400, 450], [340, 450]],
            ],
            "conf": 0.96, "angle": 0.0, "bg_color": "#FFFFFF",
        }
        b_bot = {
            "xmin": 330, "ymin": 620, "xmax": 570, "ymax": 890,
            "text": "僕．．．おしっこしたくなっちゃってさ．．．",
            "line_count": 3,
            "lines": [
                [[500, 630], [560, 630], [560, 880], [500, 880]],
                [[420, 625], [480, 625], [480, 885], [420, 885]],
                [[340, 640], [400, 640], [400, 870], [340, 870]],
            ],
            "conf": 0.95, "angle": 0.0, "bg_color": "#FFFFFF",
        }

        assert not can_merge_pair(b_top, b_bot, w, h, image=canvas)
        merged = merge_adjacent_boxes([b_top, b_bot], img_w=w, img_h=h, image=canvas)
        assert len(merged) == 2

    def test_conjoined_double_bubble_side_by_side_and_diagonal_not_merged(self):
        """
        Reproduces side-by-side and diagonal conjoined double bubbles where two complete
        multi-column vertical Japanese bubbles share an open white neck.
        """
        # Case 1: Side-by-side conjoined peanut bubble
        h, w = 900, 1200
        canvas = np.full((h, w, 3), 180, dtype=np.uint8)
        cv2.ellipse(canvas, (350, 450), (190, 230), 0, 0, 360, (0, 0, 0), 5)
        cv2.ellipse(canvas, (760, 450), (190, 230), 0, 0, 360, (0, 0, 0), 5)
        cv2.ellipse(canvas, (350, 450), (185, 225), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(canvas, (760, 450), (185, 225), 0, 0, 360, (255, 255, 255), -1)
        cv2.rectangle(canvas, (510, 405), (600, 495), (255, 255, 255), -1)

        b_left = {
            "xmin": 240, "ymin": 310, "xmax": 460, "ymax": 590,
            "text": "誰も通らないってたしか．．．！",
            "line_count": 3,
            "lines": [
                [[400, 320], [450, 320], [450, 580], [400, 580]],
                [[325, 315], [375, 315], [375, 585], [325, 585]],
                [[250, 330], [300, 330], [300, 570], [250, 570]],
            ],
            "conf": 0.96, "angle": 0.0, "bg_color": "#FFFFFF",
        }
        b_right = {
            "xmin": 650, "ymin": 310, "xmax": 870, "ymax": 590,
            "text": "ええっ．．．！？な．．．なんで．．．",
            "line_count": 3,
            "lines": [
                [[810, 320], [860, 320], [860, 580], [810, 580]],
                [[735, 315], [785, 315], [785, 585], [735, 585]],
                [[660, 330], [710, 330], [710, 570], [660, 570]],
            ],
            "conf": 0.96, "angle": 0.0, "bg_color": "#FFFFFF",
        }
        assert not can_merge_pair(b_left, b_right, w, h, image=canvas)
        assert len(merge_adjacent_boxes([b_left, b_right], img_w=w, img_h=h, image=canvas)) == 2

        # Case 2: Diagonal overlapping-corner conjoined double bubble (even without image labels)
        b_ur = {
            "xmin": 520, "ymin": 200, "xmax": 760, "ymax": 520,
            "text": "ちょっとだけここに縛っておくから",
            "line_count": 3,
            "lines": [
                [[690, 210], [750, 210], [750, 510], [690, 510]],
                [[610, 205], [670, 205], [670, 515], [610, 515]],
                [[530, 220], [590, 220], [590, 500], [530, 500]],
            ],
            "conf": 0.96, "angle": 0.0,
        }
        b_ll = {
            "xmin": 340, "ymin": 440, "xmax": 560, "ymax": 760,
            "text": "僕．．．おしっこしたくなっちゃってさ．．．",
            "line_count": 3,
            "lines": [
                [[490, 450], [550, 450], [550, 750], [490, 750]],
                [[415, 445], [475, 445], [475, 755], [415, 755]],
                [[345, 460], [405, 460], [405, 740], [345, 740]],
            ],
            "conf": 0.95, "angle": 0.0,
        }
        assert not can_merge_pair(b_ur, b_ll, 1200, 1200)
        assert len(merge_adjacent_boxes([b_ur, b_ll], img_w=1200, img_h=1200)) == 2

    def test_touching_bubbles_with_thin_3px_border_stay_separate(self):
        """
        Two touching white bubbles separated only by a 3px dark outline (which a 7x7
        morphological closing used to erase) must produce distinct bubble labels and stay separate.
        """
        from app.core.ocr.base import compute_bubble_labels

        h, w = 800, 800
        canvas = np.full((h, w, 3), 180, dtype=np.uint8)
        # Bubble 1 and Bubble 2 touch cleanly across a 3px vertical black wall at x=400..402
        cv2.rectangle(canvas, (150, 150), (400, 600), (255, 255, 255), -1)
        cv2.rectangle(canvas, (403, 150), (650, 600), (255, 255, 255), -1)
        cv2.rectangle(canvas, (150, 150), (400, 600), (0, 0, 0), 2)
        cv2.rectangle(canvas, (403, 150), (650, 600), (0, 0, 0), 2)

        labels = compute_bubble_labels(canvas)
        assert labels is not None
        assert labels[350, 275] > 0 and labels[350, 525] > 0
        assert labels[350, 275] != labels[350, 525], "3px dark border must separate bubble connected components"

        b1 = {"xmin": 200, "ymin": 220, "xmax": 360, "ymax": 520, "text": "一つ目のセリフです", "line_count": 2}
        b2 = {"xmin": 440, "ymin": 220, "xmax": 600, "ymax": 520, "text": "二つ目のセリフです", "line_count": 2}
        assert not can_merge_pair(b1, b2, w, h, image=canvas, bubble_labels=labels)
        assert len(merge_adjacent_boxes([b1, b2], img_w=w, img_h=h, image=canvas)) == 2

    def test_gray_shaded_adjacent_bubbles_not_merged(self):
        """
        Reproduces shaded/screentone gray bubbles (#838383, lum ~131 < 150) separated by a
        dark ink outline or stacked as multi-column vertical Japanese bubbles (even with line_count=1).
        """
        from app.core.ocr.base import has_dark_boundary_barrier

        h, w = 1200, 900
        canvas = np.full((h, w, 3), 131, dtype=np.uint8)  # #838383 shaded tone
        # Dark black border separating top and bottom gray bubbles
        cv2.rectangle(canvas, (200, 150), (620, 500), (15, 15, 15), 4)
        cv2.rectangle(canvas, (180, 520), (600, 870), (15, 15, 15), 4)

        b_top = {
            "xmin": 240, "ymin": 180, "xmax": 580, "ymax": 470,
            "text": "まあ最初から仲良くなれるとは僕も思っていなかったし",
            "line_count": 1, "bg_color": "#838383",
        }
        b_bot = {
            "xmin": 220, "ymin": 550, "xmax": 560, "ymax": 840,
            "text": "こうなるのも予想通りというべきかな",
            "line_count": 1, "bg_color": "#838383",
        }

        assert has_dark_boundary_barrier(canvas, b_top, b_bot) is True
        assert not can_merge_pair(b_top, b_bot, w, h, image=canvas)
        # Even on a completely borderless uniform gray background, two implicit multi-column vertical
        # Japanese blocks stacked vertically must NOT merge via Criterion 3 or Criterion 4.
        borderless_gray = np.full((h, w, 3), 131, dtype=np.uint8)
        assert not can_merge_pair(b_top, b_bot, w, h, image=borderless_gray)
        assert len(merge_adjacent_boxes([b_top, b_bot], img_w=w, img_h=h, image=borderless_gray)) == 2

    def test_single_bubble_with_hollow_letter_strokes_still_merges(self):
        """
        Positive regression guard: removing (7, 7) closing must not break merging of
        single-column vertical Japanese lines inside one normal oval bubble even when
        enclosed black letter loops ('O'/'口') sit directly on the box centroids.
        """
        h, w = 600, 500
        canvas = np.full((h, w, 3), 200, dtype=np.uint8)
        cv2.ellipse(canvas, (250, 300), (160, 230), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(canvas, (250, 300), (160, 230), 0, 0, 360, (0, 0, 0), 3)
        # Draw hollow black boxes ('口') right over both centroids to verify dominant-label sampling
        cv2.rectangle(canvas, (297, 240), (313, 260), (0, 0, 0), 3)
        cv2.rectangle(canvas, (207, 240), (223, 260), (0, 0, 0), 3)

        b_right = {"xmin": 290, "ymin": 150, "xmax": 320, "ymax": 350, "text": "お前は", "conf": 0.98}
        b_left = {"xmin": 200, "ymin": 150, "xmax": 230, "ymax": 350, "text": "選ばれし者だ", "conf": 0.96}

        merged = merge_adjacent_boxes([b_left, b_right], img_w=w, img_h=h, image=canvas)
        assert len(merged) == 1
        assert merged[0]["text"] == "お前は\n選ばれし者だ"
        assert merged[0]["line_count"] == 2

    def test_single_oval_bubble_unequal_columns_not_split_by_corner_border_or_stray_dot(self):
        """
        Regression test: two vertical columns of different heights inside one white oval bubble
        must NOT be falsely split by has_dark_boundary_barrier when the curved oval border passes
        below the shorter column or a tiny stray dakuten dot sits in the inter-column gap.
        """
        from app.core.ocr.base import has_dark_boundary_barrier

        h, w = 500, 400
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        # Draw a tiny 3x3 dakuten dot inside the inter-column gap (x=198..204)
        canvas[160:163, 200:203] = 0
        # Draw oval bottom border ONLY below the shorter right column (y=320..340)
        cv2.line(canvas, (195, 325), (210, 325), (0, 0, 0), 3)

        b_right = {"xmin": 205, "ymin": 100, "xmax": 235, "ymax": 260, "text": "真くんマッサージ"}
        b_left = {"xmin": 150, "ymin": 100, "xmax": 195, "ymax": 335, "text": "上手すぎて前戯みたいに"}
        assert has_dark_boundary_barrier(canvas, b_left, b_right) is False
