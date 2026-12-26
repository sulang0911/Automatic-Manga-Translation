"""
app/core/ocr/base.py
Abstract base class and utility functions for OCR detection and recognition engines.
"""
import math
import cv2
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable, Tuple
import numpy as np
from app.core.models import TranslationBlock, BlockType
from app.core.inpaint.color_analyzer import get_background_color_hex


class BaseOCREngine(ABC):
    """
    Abstract interface for manga text detection and recognition backends.
    """

    @abstractmethod
    def detect_and_recognize(
        self,
        image: np.ndarray,
        lang: str = "japan",
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> List[TranslationBlock]:
        """
        Executes text detection and recognition on an OpenCV image (BGR).
        Returns a list of TranslationBlock objects with normalized coordinates [0.0, 100.0].
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if dependencies and weights for this engine are loaded."""
        pass

    @abstractmethod
    def get_device_info(self) -> Dict[str, Any]:
        """Returns backend engine details, device string, and hardware info."""
        pass


def is_solid_color_page(image: np.ndarray, std_thresh: float = 8.0) -> bool:
    """
    Fast bypass detector: returns True if image has near-zero pixel variance (e.g. blank spacer page).
    """
    if image is None or image.size == 0:
        return True
    std = float(np.std(image))
    return std < std_thresh


def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF or      # CJK Unified Ideographs
        0x3400 <= cp <= 0x4DBF or      # CJK Extension A
        0x20000 <= cp <= 0x2FA1F or    # CJK Extension B-F & Compatibility Ideographs
        0x3000 <= cp <= 0x303F or      # CJK Symbols and Punctuation (、。〈〉《》「」『』【】〜・ etc.)
        0x3040 <= cp <= 0x309F or      # Hiragana
        0x30A0 <= cp <= 0x30FF or      # Katakana
        0x31F0 <= cp <= 0x31FF or      # Katakana Phonetic Extensions
        0xAC00 <= cp <= 0xD7AF or      # Hangul Syllables
        0x1100 <= cp <= 0x11FF or      # Hangul Jamo
        0xFF00 <= cp <= 0xFFEF         # Halfwidth and Fullwidth Forms
    )


def _join_line_texts(texts: List[str]) -> str:
    cleaned = [t.strip() for t in texts if t and str(t).strip()]
    if not cleaned:
        return ""
    res = cleaned[0]
    for nxt in cleaned[1:]:
        if _is_cjk_char(res[-1]) or _is_cjk_char(nxt[0]):
            res += nxt
        else:
            res += " " + nxt
    return res


def calculate_polygon_angle(pts: Any, threshold: float = 15.0) -> float:
    """
    Calculates text line orientation angle in degrees in [-90.0, +90.0].
    Uses baseline vector arctan2 for 4-point quadrilaterals and
    oriented cv2.minAreaRect fallback for general polygons.
    Applies deadband threshold (|deg| < threshold returns 0.0, default 15.0).
    """
    if pts is None:
        return 0.0
    pts_arr = np.asarray(pts, dtype=np.float32)
    if len(pts_arr) < 2:
        return 0.0

    if len(pts_arr) == 4:
        v_top = pts_arr[1] - pts_arr[0]
        v_bot = pts_arr[2] - pts_arr[3]
        dx = float(v_top[0] + v_bot[0]) / 2.0
        dy = float(v_top[1] + v_bot[1]) / 2.0
    else:
        rect = cv2.minAreaRect(pts_arr)
        box = cv2.boxPoints(rect)
        e1 = box[1] - box[0]
        e2 = box[2] - box[1]
        long_e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        if long_e[0] < 0:
            long_e = -long_e
        dx, dy = float(long_e[0]), float(long_e[1])

    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return 0.0

    deg = math.degrees(math.atan2(dy, dx))
    while deg > 90.0:
        deg -= 180.0
    while deg < -90.0:
        deg += 180.0

    return round(deg, 1) if abs(deg) >= threshold else 0.0


def order_polygon_vertices(pts: Any, angle_deg: float) -> List[List[int]]:
    """
    Canonically orders 4 vertices [TL, TR, BR, BL] aligned with angle_deg:
    - TL -> TR: baseline vector along angle_deg (reading direction)
    - TR -> BR: height vector downwards (angle_deg + 90 deg)
    - BR -> BL: baseline vector reversed
    - BL -> TL: height vector upwards
    """
    if pts is None:
        return []
    pts_arr = np.asarray(pts, dtype=np.float32)
    if len(pts_arr) != 4:
        return [[int(round(p[0])), int(round(p[1]))] for p in pts_arr]

    center = np.mean(pts_arr, axis=0)
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    u = np.array([cos_a, sin_a], dtype=np.float32)
    v = np.array([-sin_a, cos_a], dtype=np.float32)

    rel = pts_arr - center
    proj_u = rel @ u
    proj_v = rel @ v

    tl_idx = int(np.argmin(proj_u + proj_v))
    tr_idx = int(np.argmax(proj_u - proj_v))
    br_idx = int(np.argmax(proj_u + proj_v))
    bl_idx = int(np.argmin(proj_u - proj_v))

    indices = [tl_idx, tr_idx, br_idx, bl_idx]
    if len(set(indices)) == 4:
        ordered = pts_arr[indices]
    else:
        tl = int(min(range(4), key=lambda i: (proj_u[i] + proj_v[i])))
        br = int(max(range(4), key=lambda i: (proj_u[i] + proj_v[i])))
        rem = [i for i in range(4) if i not in (tl, br)]
        if proj_u[rem[0]] - proj_v[rem[0]] > proj_u[rem[1]] - proj_v[rem[1]]:
            tr, bl = rem[0], rem[1]
        else:
            tr, bl = rem[1], rem[0]
        ordered = pts_arr[[tl, tr, br, bl]]

    return [[int(round(p[0])), int(round(p[1]))] for p in ordered]


def estimate_line_height(box: Dict[str, Any], has_cjk: bool) -> float:
    """
    Estimates the effective line height of a text box.
    If explicit line_count or splitlines() > 1 exists, derives line_h from that.
    Otherwise, for horizontal multi-word paragraph boxes, estimates line count to prevent
    the line height from exploding to the full paragraph height and falsely inflating merge gaps.
    """
    h = max(1.0, float(max(box["ymin"], box["ymax"]) - min(box["ymin"], box["ymax"])))
    w = max(1.0, float(max(box["xmin"], box["xmax"]) - min(box["xmin"], box["xmax"])))

    explicit_lines = box.get("line_count")
    if explicit_lines and explicit_lines > 1:
        return h / float(explicit_lines)

    text = str(box.get("text", "")).strip()
    split_lines = text.splitlines()
    if len(split_lines) > 1:
        return h / float(len(split_lines))

    if not has_cjk and text:
        words = text.split()
        num_words = len(words)
        if num_words >= 4 or (h >= 50.0 and h >= w * 0.40):
            avg_char_w = max(6.0, min(16.0, w / 15.0))
            chars_per_line = max(8.0, w / avg_char_w)
            est_lines = max(1.0, math.ceil(len(text) / chars_per_line))
            clamped_lines = max(est_lines, h / 45.0)
            return h / float(clamped_lines)
    elif has_cjk and text and h >= 40.0:
        cjk_len = sum(1 for ch in text if _is_cjk_char(ch))
        if cjk_len >= 6 and cjk_len > max(4.0, (w / h) * 1.8):
            est_lines = max(2.0, math.sqrt((cjk_len * h) / max(1.0, w)))
            return h / float(est_lines)

    return h


def compute_bubble_labels(image: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Computes connected-component labels for continuous light speech bubble closures.
    Uses binary thresholding (>= 215) directly without morphological closing so thin
    1-6px dark outlines separating touching adjacent bubbles remain strictly intact.
    Excludes large page backgrounds and margins spanning across the outer borders of the page.
    Returns an integer label matrix of shape (H, W), or None if image is None or invalid.
    """
    if image is None or not hasattr(image, "size") or image.size == 0:
        return None
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # In manga, dialogue bubbles typically have white/light interior (>= 215)
        # surrounded by dark outlines. Avoid morphological closing here because a
        # (7, 7) closing kernel erases thin 1-6px dark outlines between touching
        # bubbles and fuses them into one connected component; text strokes inside
        # a bubble are interior islands that do not disconnect the white background.
        _, binary = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        if num_labels <= 1:
            return labels

        total_pixels = float(labels.shape[0] * labels.shape[1])
        H_lbl, W_lbl = labels.shape[:2]

        # In manga, page margins, white panel backgrounds, and inter-panel gutters
        # often form giant connected components spanning across the entire page.
        # A single dialogue bubble never spans the entire page or covers > 35% of the page area.
        for lbl_idx in range(1, num_labels):
            area = stats[lbl_idx, cv2.CC_STAT_AREA]
            area_ratio = area / total_pixels
            left = stats[lbl_idx, cv2.CC_STAT_LEFT]
            top = stats[lbl_idx, cv2.CC_STAT_TOP]
            width = stats[lbl_idx, cv2.CC_STAT_WIDTH]
            height = stats[lbl_idx, cv2.CC_STAT_HEIGHT]

            touches = [
                left <= 2,
                top <= 2,
                left + width >= W_lbl - 2,
                top + height >= H_lbl - 2
            ]
            border_touch_count = sum(touches)

            is_page_bg = False
            if border_touch_count >= 3 and area_ratio > 0.10:
                is_page_bg = True
            elif border_touch_count >= 2 and area_ratio > 0.15:
                is_page_bg = True
            elif border_touch_count >= 1 and area_ratio > 0.45:
                is_page_bg = True

            if is_page_bg:
                labels[labels == lbl_idx] = 0

        return labels
    except Exception:
        return None


def has_dark_boundary_barrier(
    image: Optional[np.ndarray],
    b1: Dict[str, Any],
    b2: Dict[str, Any],
    luminance_threshold: float = 90.0,
) -> bool:
    """
    Direct ray-casting dark boundary barrier detection between bounding boxes/centroids.
    Returns True if a dark border (e.g. pixel luminance < 90) exists along the line segment
    or inter-box gap connecting the two boxes, indicating an outline barrier separating them.
    """
    if image is None or not hasattr(image, "shape") or image.size == 0:
        return False
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h_img, w_img = gray.shape[:2]

        x1_min = max(0, min(int(round(min(b1["xmin"], b1["xmax"]))), w_img - 1))
        x1_max = max(x1_min + 1, min(int(round(max(b1["xmin"], b1["xmax"]))), w_img))
        y1_min = max(0, min(int(round(min(b1["ymin"], b1["ymax"]))), h_img - 1))
        y1_max = max(y1_min + 1, min(int(round(max(b1["ymin"], b1["ymax"]))), h_img))

        x2_min = max(0, min(int(round(min(b2["xmin"], b2["xmax"]))), w_img - 1))
        x2_max = max(x2_min + 1, min(int(round(max(b2["xmin"], b2["xmax"]))), w_img))
        y2_min = max(0, min(int(round(min(b2["ymin"], b2["ymax"]))), h_img - 1))
        y2_max = max(y2_min + 1, min(int(round(max(b2["ymin"], b2["ymax"]))), h_img))

        # Check if boxes are on dark/inverted backgrounds (where < 90 in the gap is the background itself, not a bubble border)
        def _box_lum(bx_dict, x0, y0, x1, y1):
            col = bx_dict.get("bg_color")
            if isinstance(col, str) and col.startswith("#") and len(col) >= 7:
                try:
                    r_v = int(col[1:3], 16)
                    g_v = int(col[3:5], 16)
                    b_v = int(col[5:7], 16)
                    return 0.299 * r_v + 0.587 * g_v + 0.114 * b_v
                except Exception:
                    pass
            sub_g = gray[y0:y1, x0:x1]
            return float(np.median(sub_g)) if sub_g.size > 0 else 255.0

        lum1 = _box_lum(b1, x1_min, y1_min, x1_max, y1_max)
        lum2 = _box_lum(b2, x2_min, y2_min, x2_max, y2_max)
        if lum1 < 150.0 and lum2 < 150.0:
            # On dark/mid-tone scenes (e.g. CG comics), dark backgrounds aren't bubble borders,
            # EXCEPT a bright white panel gutter/divider (>= 4 consecutive >= 225 samples) separating panels,
            # OR a continuous dark ink outline separating two mid-tone gray/screentone bubbles (lum >= 85).
            cx1 = (x1_min + x1_max) / 2.0
            cy1 = (y1_min + y1_max) / 2.0
            cx2 = (x2_min + x2_max) / 2.0
            cy2 = (y2_min + y2_max) / 2.0
            dist = math.hypot(cx2 - cx1, cy2 - cy1)
            if dist > 2.0:
                num_samples = max(10, int(dist))
                bright_run = 0
                for x, y in zip(np.linspace(cx1, cx2, num_samples), np.linspace(cy1, cy2, num_samples)):
                    in_b1 = (x1_min <= x <= x1_max) and (y1_min <= y <= y1_max)
                    in_b2 = (x2_min <= x <= x2_max) and (y2_min <= y <= y2_max)
                    if not in_b1 and not in_b2:
                        ix, iy = int(round(x)), int(round(y))
                        if 0 <= iy < h_img and 0 <= ix < w_img and float(gray[iy, ix]) >= 225.0:
                            bright_run += 1
                            if bright_run >= 4:
                                return True
                            continue
                    bright_run = 0
            min_gray_lum = min(lum1, lum2)
            if min_gray_lum >= 85.0:
                dark_outline_thresh = min(55.0, min_gray_lum - 55.0)
                if dark_outline_thresh >= 15.0:
                    def _gray_strip_has_outline(strip_arr: np.ndarray, axis: int) -> bool:
                        if strip_arr.size == 0 or float(strip_arr.min()) >= dark_outline_thresh:
                            return False
                        return float(np.mean(np.min(strip_arr, axis=axis) < dark_outline_thresh)) >= 0.70

                    if y2_min > y1_max or y1_min > y2_max:
                        ys, ye = (y1_max, y2_min) if y2_min > y1_max else (y2_max, y1_min)
                        xs_g, xe_g = max(x1_min, x2_min), min(x1_max, x2_max)
                        if xe_g <= xs_g:
                            xs_g, xe_g = min(x1_min, x2_min), max(x1_max, x2_max)
                        if ye > ys and xe_g > xs_g and _gray_strip_has_outline(gray[ys:ye, xs_g:xe_g], axis=0):
                            return True
                    if x2_min > x1_max or x1_min > x2_max:
                        xs_g, xe_g = (x1_max, x2_min) if x2_min > x1_max else (x2_max, x1_min)
                        ys, ye = max(y1_min, y2_min), min(y1_max, y2_max)
                        if ye <= ys:
                            ys, ye = min(y1_min, y2_min), max(y1_max, y2_max)
                        if xe_g > xs_g and ye > ys and _gray_strip_has_outline(gray[ys:ye, xs_g:xe_g], axis=1):
                            return True
            return False

        is_light_pair = (max(lum1, lum2) >= 190.0)

        # Ray-casting between centroids
        cx1 = (x1_min + x1_max) / 2.0
        cy1 = (y1_min + y1_max) / 2.0
        cx2 = (x2_min + x2_max) / 2.0
        cy2 = (y2_min + y2_max) / 2.0

        dist = math.hypot(cx2 - cx1, cy2 - cy1)
        if dist > 2.0:
            num_samples = max(10, int(dist))
            xs = np.linspace(cx1, cx2, num_samples)
            ys = np.linspace(cy1, cy2, num_samples)
            for x, y in zip(xs, ys):
                in_b1 = (x1_min <= x <= x1_max) and (y1_min <= y <= y1_max)
                in_b2 = (x2_min <= x <= x2_max) and (y2_min <= y <= y2_max)
                if not in_b1 and not in_b2:
                    ix = int(round(x))
                    iy = int(round(y))
                    if 0 <= iy < h_img and 0 <= ix < w_img:
                        if float(gray[iy, ix]) < luminance_threshold and is_light_pair:
                            return True

        # Gap strip check for vertically stacked boxes
        def _strip_has_dark_barrier(strip_arr: np.ndarray, axis: int) -> bool:
            if strip_arr.size == 0 or float(strip_arr.min()) >= luminance_threshold:
                return False
            # Require a meaningful dark border segment along the shared gap (35%+ on light bubbles,
            # 70%+ on shaded CG scenes) so stray dakuten/corner ink dots never split one oval bubble.
            col_dark = np.min(strip_arr, axis=axis) < luminance_threshold
            thresh_frac = 0.35 if is_light_pair else 0.70
            return float(np.mean(col_dark)) >= thresh_frac

        if y2_min > y1_max or y1_min > y2_max:
            y_start, y_end = (y1_max, y2_min) if y2_min > y1_max else (y2_max, y1_min)
            x_start, x_end = max(x1_min, x2_min), min(x1_max, x2_max)
            if x_end <= x_start:
                x_start, x_end = min(x1_min, x2_min), max(x1_max, x2_max)
            if y_end > y_start and x_end > x_start:
                if _strip_has_dark_barrier(gray[y_start:y_end, x_start:x_end], axis=0):
                    return True

        # Gap strip check for horizontally adjacent boxes
        if x2_min > x1_max or x1_min > x2_max:
            x_start, x_end = (x1_max, x2_min) if x2_min > x1_max else (x2_max, x1_min)
            y_start, y_end = max(y1_min, y2_min), min(y1_max, y2_max)
            if y_end <= y_start:
                y_start, y_end = min(y1_min, y2_min), max(y1_max, y2_max)
            if x_end > x_start and y_end > y_start:
                if _strip_has_dark_barrier(gray[y_start:y_end, x_start:x_end], axis=1):
                    return True

        return False
    except Exception:
        return False



def _has_bubble_waist_pinch(
    bubble_labels: np.ndarray,
    lbl: int,
    x1_min: int,
    y1_min: int,
    x1_max: int,
    y1_max: int,
    x2_min: int,
    y2_min: int,
    x2_max: int,
    y2_max: int,
    is_norm: bool,
) -> bool:
    """
    Detects whether two boxes sharing a single white connected component (`lbl`) actually sit
    in separate lobes of a conjoined double/peanut speech bubble (连体气泡 / 葫芦气泡).
    By Brunn-Minkowski convexity, the perpendicular cross-section width inside a single convex
    bubble cannot pinch sharply below min(lobe1_width, lobe2_width), whereas a conjoined bubble's
    neck constricts strongly (< 65% of the narrower lobe width) or exits the contour.
    """
    try:
        H_lbl, W_lbl = bubble_labels.shape[:2]
        if is_norm:
            bx1 = (x1_min / 100.0) * W_lbl
            by1 = (y1_min / 100.0) * H_lbl
            bx1_e = (x1_max / 100.0) * W_lbl
            by1_e = (y1_max / 100.0) * H_lbl
            bx2 = (x2_min / 100.0) * W_lbl
            by2 = (y2_min / 100.0) * H_lbl
            bx2_e = (x2_max / 100.0) * W_lbl
            by2_e = (y2_max / 100.0) * H_lbl
        else:
            bx1, by1, bx1_e, by1_e = float(x1_min), float(y1_min), float(x1_max), float(y1_max)
            bx2, by2, bx2_e, by2_e = float(x2_min), float(y2_min), float(x2_max), float(y2_max)

        cx1, cy1 = (bx1 + bx1_e) / 2.0, (by1 + by1_e) / 2.0
        cx2, cy2 = (bx2 + bx2_e) / 2.0, (by2 + by2_e) / 2.0
        dx, dy = cx2 - cx1, cy2 - cy1
        dist = math.hypot(dx, dy)
        if dist < 12.0:
            return False

        span = max(bx1_e - bx1, by1_e - by1, bx2_e - bx2, by2_e - by2, dist)
        pad = int(round(span * 0.65)) + 16
        rx0 = max(0, int(math.floor(min(bx1, bx2))) - pad)
        ry0 = max(0, int(math.floor(min(by1, by2))) - pad)
        rx1 = min(W_lbl, int(math.ceil(max(bx1_e, bx2_e))) + pad)
        ry1 = min(H_lbl, int(math.ceil(max(by1_e, by2_e))) + pad)
        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            return False

        sub = np.where(bubble_labels[ry0:ry1, rx0:rx1] == lbl, 255, 0).astype(np.uint8)
        scale = 1.0
        max_dim = max(sub.shape[0], sub.shape[1])
        if max_dim > 400:
            scale = 400.0 / float(max_dim)
            new_w = max(8, int(round(sub.shape[1] * scale)))
            new_h = max(8, int(round(sub.shape[0] * scale)))
            sub = cv2.resize(sub, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False
        filled = np.zeros_like(sub)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

        fh, fw = filled.shape[:2]
        q1x, q1y = (cx1 - rx0) * scale, (cy1 - ry0) * scale
        q2x, q2y = (cx2 - rx0) * scale, (cy2 - ry0) * scale
        qdx, qdy = q2x - q1x, q2y - q1y
        qdist = math.hypot(qdx, qdy)
        if qdist < 4.0:
            return False

        nx, ny = -qdy / qdist, qdx / qdist
        max_scan = max(fh, fw)
        widths = []
        for t in np.linspace(0.0, 1.0, 25):
            px = q1x + t * qdx
            py = q1y + t * qdy
            ix, iy = int(round(px)), int(round(py))
            if not (0 <= iy < fh and 0 <= ix < fw) or filled[iy, ix] == 0:
                widths.append(0.0)
                continue
            pos_s = 0
            for s in range(1, max_scan):
                sx = int(round(px + s * nx))
                sy = int(round(py + s * ny))
                if not (0 <= sy < fh and 0 <= sx < fw) or filled[sy, sx] == 0:
                    break
                pos_s = s
            neg_s = 0
            for s in range(1, max_scan):
                sx = int(round(px - s * nx))
                sy = int(round(py - s * ny))
                if not (0 <= sy < fh and 0 <= sx < fw) or filled[sy, sx] == 0:
                    break
                neg_s = s
            widths.append(float(pos_s + neg_s + 1))

        w_lobe1 = float(np.median(widths[:4]))
        w_lobe2 = float(np.median(widths[-4:]))
        ref_w = min(w_lobe1, w_lobe2)
        min_neck = float(np.min(widths[3:-3]))
        if min_neck <= 0.0:
            return True
        if ref_w >= 8.0 and min_neck < 0.65 * ref_w:
            return True
        return False
    except Exception:
        return False


def can_merge_pair(
    b1: Dict[str, Any],
    b2: Dict[str, Any],
    img_w: int,
    img_h: int,
    v_thresh_ratio: float = 0.025,
    h_thresh_ratio: float = 0.035,
    image: Optional[np.ndarray] = None,
    bubble_labels: Optional[np.ndarray] = None,
    adaptive_spacing: bool = False,
    qr_regions: Optional[List[Any]] = None
) -> bool:
    """
    Evaluates whether two detected text boxes belong to the same dialogue bubble / text region.
    Prevents merging adjacent independent speech bubbles or cross-QR bridges while correctly
    aggregating multi-line text and same-line / same-column fragments with adaptive spacing.
    """
    # Angle compatibility guard & vector collinearity fallback
    is_collinear_slanted = False
    slanted_ang = None
    if "angle" in b1 and "angle" in b2 and b1["angle"] is not None and b2["angle"] is not None:
        try:
            a1 = float(b1["angle"])
            a2 = float(b2["angle"])
            ang_diff = abs(a1 - a2)
            if ang_diff > 90.0:
                ang_diff = abs(ang_diff - 180.0)

            # Check vector collinearity fallback for short slanted words
            # (e.g. "his", "~maidl") where low aspect ratio caused angle dropout to ~0°
            t1 = str(b1.get("text", "")).strip()
            t2 = str(b2.get("text", "")).strip()
            w1_box = abs(b1["xmax"] - b1["xmin"])
            w2_box = abs(b2["xmax"] - b2["xmin"])
            h1_box = max(1.0, abs(b1["ymax"] - b1["ymin"]))
            h2_box = max(1.0, abs(b2["ymax"] - b2["ymin"]))
            is_short1 = (len(t1) <= 6 or w1_box <= 60 or (w1_box / h1_box <= 1.8 and w1_box <= 80))
            is_short2 = (len(t2) <= 6 or w2_box <= 60 or (w2_box / h2_box <= 1.8 and w2_box <= 80))

            if (is_short1 and abs(a1) < 5.0 and abs(a2) >= 8.0) or (is_short2 and abs(a2) < 5.0 and abs(a1) >= 8.0):
                target_ang = a2 if (is_short1 and abs(a1) < 5.0) else a1
                cx1_c = (b1["xmin"] + b1["xmax"]) / 2.0
                cy1_c = (b1["ymin"] + b1["ymax"]) / 2.0
                cx2_c = (b2["xmin"] + b2["xmax"]) / 2.0
                cy2_c = (b2["ymin"] + b2["ymax"]) / 2.0
                v_dx = cx2_c - cx1_c
                v_dy = cy2_c - cy1_c
                if v_dx < 0:
                    v_dx, v_dy = -v_dx, -v_dy
                vec_ang = math.degrees(math.atan2(v_dy, v_dx))
                v_diff = abs(vec_ang - target_ang)
                if v_diff > 90.0:
                    v_diff = abs(v_diff - 180.0)
                if v_diff <= 8.0:
                    is_collinear_slanted = True
                    slanted_ang = target_ang

            if not is_collinear_slanted:
                if ang_diff > 10.0:
                    return False
                # Off-bubble slanted text guard: reject if one is clearly slanted and the other is horizontal dialogue
                if min(abs(a1), abs(a2)) < 3.0 and max(abs(a1), abs(a2)) >= 8.0 and ang_diff >= 8.0:
                    return False
        except (ValueError, TypeError):
            pass

    # Visual background color difference guard: reject if high contrast between candidate boxes
    c1 = b1.get("bg_color")
    c2 = b2.get("bg_color")
    if image is not None and (c1 is None or c2 is None):
        try:
            bx1 = max(0, min(int(round(b1["xmin"])), img_w - 1))
            by1 = max(0, min(int(round(b1["ymin"])), img_h - 1))
            bx2 = max(bx1 + 1, min(int(round(b1["xmax"])), img_w))
            by2 = max(by1 + 1, min(int(round(b1["ymax"])), img_h))
            if c1 is None and by2 > by1 and bx2 > bx1:
                c1 = get_background_color_hex(image[by1:by2, bx1:bx2])
                b1["bg_color"] = c1

            bx1_2 = max(0, min(int(round(b2["xmin"])), img_w - 1))
            by1_2 = max(0, min(int(round(b2["ymin"])), img_h - 1))
            bx2_2 = max(bx1_2 + 1, min(int(round(b2["xmax"])), img_w))
            by2_2 = max(by1_2 + 1, min(int(round(b2["ymax"])), img_h))
            if c2 is None and by2_2 > by1_2 and bx2_2 > bx1_2:
                c2 = get_background_color_hex(image[by1_2:by2_2, bx1_2:bx2_2])
                b2["bg_color"] = c2
        except Exception:
            pass

    if c1 and c2:
        try:
            def _parse_color(c):
                if isinstance(c, str):
                    c = c.lstrip("#")
                    if len(c) == 6:
                        return tuple(int(c[k:k+2], 16) for k in (0, 2, 4))
                elif isinstance(c, (list, tuple)) and len(c) >= 3:
                    return tuple(int(x) for x in c[:3])
                return None
            rgb1 = _parse_color(c1)
            rgb2 = _parse_color(c2)
            if rgb1 and rgb2:
                dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(rgb1, rgb2)))
                lum_c1 = 0.299 * rgb1[0] + 0.587 * rgb1[1] + 0.114 * rgb1[2]
                lum_c2 = 0.299 * rgb2[0] + 0.587 * rgb2[1] + 0.114 * rgb2[2]

                # For tall multi-line CG/overlay blocks spanning a background lighting gradient,
                # refine comparison using the facing height-matched edge strip toward the neighbor.
                if image is not None and dist > 60.0 and max(lum_c1, lum_c2) < 190.0 and min(lum_c1, lum_c2) >= 45.0:
                    ey1_min = max(0, min(int(round(min(b1["ymin"], b1["ymax"]))), img_h - 1))
                    ey1_max = max(ey1_min + 1, min(int(round(max(b1["ymin"], b1["ymax"]))), img_h))
                    ex1_min = max(0, min(int(round(min(b1["xmin"], b1["xmax"]))), img_w - 1))
                    ex1_max = max(ex1_min + 1, min(int(round(max(b1["xmin"], b1["xmax"]))), img_w))
                    ey2_min = max(0, min(int(round(min(b2["ymin"], b2["ymax"]))), img_h - 1))
                    ey2_max = max(ey2_min + 1, min(int(round(max(b2["ymin"], b2["ymax"]))), img_h))
                    ex2_min = max(0, min(int(round(min(b2["xmin"], b2["xmax"]))), img_w - 1))
                    ex2_max = max(ex2_min + 1, min(int(round(max(b2["xmin"], b2["xmax"]))), img_w))
                    eh1, eh2 = ey1_max - ey1_min, ey2_max - ey2_min
                    if max(eh1, eh2) > 2.0 * min(eh1, eh2) and (ey1_max <= ey2_min or ey2_max <= ey1_min):
                        strip_h = max(16, min(eh1, eh2, 80))
                        ov_x1 = max(ex1_min, ex2_min)
                        ov_x2 = min(ex1_max, ex2_max)
                        if ov_x2 > ov_x1:
                            if eh1 > eh2:
                                sy1, sy2 = (ey1_max - strip_h, ey1_max) if ey1_max <= ey2_min else (ey1_min, ey1_min + strip_h)
                                rgb1 = _parse_color(get_background_color_hex(image[max(0, sy1):min(img_h, sy2), ov_x1:ov_x2])) or rgb1
                            else:
                                sy1, sy2 = (ey2_max - strip_h, ey2_max) if ey2_max <= ey1_min else (ey2_min, ey2_min + strip_h)
                                rgb2 = _parse_color(get_background_color_hex(image[max(0, sy1):min(img_h, sy2), ov_x1:ov_x2])) or rgb2
                            dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(rgb1, rgb2)))
                            lum_c1 = 0.299 * rgb1[0] + 0.587 * rgb1[1] + 0.114 * rgb1[2]
                            lum_c2 = 0.299 * rgb2[0] + 0.587 * rgb2[1] + 0.114 * rgb2[2]

                both_dark = (lum_c1 < 115.0 and lum_c2 < 115.0)
                both_cg_grad = (lum_c1 < 185.0 and lum_c2 < 185.0 and min(lum_c1, lum_c2) >= 45.0)
                max_color_dist = 150.0 if is_collinear_slanted else (115.0 if both_dark else (95.0 if both_cg_grad else 60.0))
                if dist > max_color_dist:
                    return False
        except Exception:
            pass

    x1_min = int(round(min(b1["xmin"], b1["xmax"])))
    x1_max = int(round(max(b1["xmin"], b1["xmax"])))
    y1_min = int(round(min(b1["ymin"], b1["ymax"])))
    y1_max = int(round(max(b1["ymin"], b1["ymax"])))

    x2_min = int(round(min(b2["xmin"], b2["xmax"])))
    x2_max = int(round(max(b2["xmin"], b2["xmax"])))
    y2_min = int(round(min(b2["ymin"], b2["ymax"])))
    y2_max = int(round(max(b2["ymin"], b2["ymax"])))

    w1, h1 = max(1, x1_max - x1_min), max(1, y1_max - y1_min)
    w2, h2 = max(1, x2_max - x2_min), max(1, y2_max - y2_min)

    min_w, max_w = min(w1, w2), max(w1, w2)
    min_h, max_h = min(h1, h2), max(h1, h2)

    x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
    y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))

    x_gap = max(0, max(x1_min, x2_min) - min(x1_max, x2_max))
    y_gap = max(0, max(y1_min, y2_min) - min(y1_max, y2_max))

    x_overlap_ratio = x_overlap / min_w
    y_overlap_ratio = y_overlap / min_h

    mid_x1 = (x1_min + x1_max) / 2.0
    mid_x2 = (x2_min + x2_max) / 2.0
    mid_y1 = (y1_min + y1_max) / 2.0
    mid_y2 = (y2_min + y2_max) / 2.0

    # QR Barrier Guard: reject if combined bounding box spans or intersects any QR code
    if qr_regions is None and image is not None:
        try:
            from app.core.ocr.qr_filter import QRCodeFilter
            qr_regions = QRCodeFilter().detect_regions(image)
        except Exception:
            qr_regions = None

    if qr_regions:
        is_norm = (max(x1_max, x2_max) <= 100.0 and max(y1_max, y2_max) <= 100.0 and img_w > 100)
        if is_norm:
            c_xmin_px = (min(x1_min, x2_min) / 100.0) * img_w
            c_ymin_px = (min(y1_min, y2_min) / 100.0) * img_h
            c_xmax_px = (max(x1_max, x2_max) / 100.0) * img_w
            c_ymax_px = (max(y1_max, y2_max) / 100.0) * img_h
        else:
            c_xmin_px = min(x1_min, x2_min)
            c_ymin_px = min(y1_min, y2_min)
            c_xmax_px = max(x1_max, x2_max)
            c_ymax_px = max(y1_max, y2_max)

        for reg in qr_regions:
            if hasattr(reg, "bbox"):
                qx1, qy1, qx2, qy2 = reg.bbox
            elif isinstance(reg, dict) and "bbox" in reg:
                qx1, qy1, qx2, qy2 = reg["bbox"]
            elif isinstance(reg, dict) and "xmin" in reg:
                qx1, qy1, qx2, qy2 = reg["xmin"], reg["ymin"], reg["xmax"], reg["ymax"]
            elif isinstance(reg, (tuple, list)) and len(reg) == 4:
                qx1, qy1, qx2, qy2 = reg
            else:
                continue

            pad = 8
            inter_w = max(0, min(c_xmax_px, qx2 + pad) - max(c_xmin_px, qx1 - pad))
            inter_h = max(0, min(c_ymax_px, qy2 + pad) - max(c_ymin_px, qy1 - pad))
            if inter_w > 0 and inter_h > 0:
                return False

    # Dark Boundary Barrier Guard: direct ray-casting to reject cross-border merges
    if image is not None:
        if has_dark_boundary_barrier(image, b1, b2, luminance_threshold=90.0):
            return False

    # Connected component / Bubble Closure Awareness
    if bubble_labels is None and image is not None:
        bubble_labels = compute_bubble_labels(image)

    same_bubble = False
    if bubble_labels is not None:
        H_lbl, W_lbl = bubble_labels.shape[:2]
        is_norm = (max(x1_max, x2_max) <= 100.0 and max(y1_max, y2_max) <= 100.0 and img_w > 100)

        def _sample_label(xmin_c, ymin_c, xmax_c, ymax_c, mid_x_c, mid_y_c):
            if is_norm:
                px_x = int(round((mid_x_c / 100.0) * W_lbl))
                px_y = int(round((mid_y_c / 100.0) * H_lbl))
                x1_p = int(round((xmin_c / 100.0) * W_lbl))
                y1_p = int(round((ymin_c / 100.0) * H_lbl))
                x2_p = int(round((xmax_c / 100.0) * W_lbl))
                y2_p = int(round((ymax_c / 100.0) * H_lbl))
            else:
                px_x = int(round(mid_x_c))
                px_y = int(round(mid_y_c))
                x1_p = int(round(xmin_c))
                y1_p = int(round(ymin_c))
                x2_p = int(round(xmax_c))
                y2_p = int(round(ymax_c))

            px_x = max(0, min(W_lbl - 1, px_x))
            px_y = max(0, min(H_lbl - 1, px_y))
            lbl = int(bubble_labels[px_y, px_x])
            x1_cl = max(0, min(W_lbl - 1, x1_p))
            y1_cl = max(0, min(H_lbl - 1, y1_p))
            x2_cl = max(x1_cl + 1, min(W_lbl, x2_p))
            y2_cl = max(y1_cl + 1, min(H_lbl, y2_p))
            patch = bubble_labels[y1_cl:y2_cl, x1_cl:x2_cl]
            pos = patch[patch > 0]
            # Only treat as a light speech bubble closure if >= 45% of the box area is light (>= 215).
            # White-stroked text on a dark background has < 35% light pixels and is NOT a white bubble closure!
            if patch.size > 0 and (pos.size / float(patch.size)) < 0.45:
                return 0
            if pos.size > 0:
                # Always pick the dominant connected component inside the box patch so enclosed
                # letter counters (e.g. 'O', '口') at the center pixel cannot hijack the bubble label.
                return int(np.bincount(pos).argmax())
            return lbl

        lbl1 = _sample_label(x1_min, y1_min, x1_max, y1_max, mid_x1, mid_y1)
        lbl2 = _sample_label(x2_min, y2_min, x2_max, y2_max, mid_x2, mid_y2)

        if lbl1 > 0 and lbl2 > 0:
            if lbl1 == lbl2:
                inter_area_pre = x_overlap * y_overlap
                min_area_pre = min_w * min_h
                is_nested_pre = (min_area_pre > 0 and (inter_area_pre / min_area_pre) >= 0.50)
                if not is_nested_pre and _has_bubble_waist_pinch(
                    bubble_labels, lbl1,
                    x1_min, y1_min, x1_max, y1_max,
                    x2_min, y2_min, x2_max, y2_max,
                    is_norm=is_norm,
                ):
                    return False
                same_bubble = True
            else:
                # Distinct bubbles separated by borders: strictly reject merging
                return False

    # Sensitivity scales derived from threshold ratios
    v_scale = max(0.2, float(v_thresh_ratio) / 0.025)
    h_scale = max(0.2, float(h_thresh_ratio) / 0.035)

    def _is_cjk_block(t: str) -> bool:
        if not t:
            return False
        cjk_cnt = sum(1 for c in t if _is_cjk_char(c))
        if cjk_cnt == 0:
            return False
        latin_cnt = sum(1 for c in t if ('a' <= c <= 'z' or 'A' <= c <= 'Z'))
        if latin_cnt > 0 and (cjk_cnt / float(cjk_cnt + latin_cnt)) < 0.35:
            return False
        return True

    has_cjk = _is_cjk_block(str(b1.get("text", ""))) or _is_cjk_block(str(b2.get("text", "")))

    # Criterion 1: Significant 2D overlap / Inclusion (>= 50% area of smaller box)
    inter_area = x_overlap * y_overlap
    min_area = min_w * min_h
    if min_area > 0 and (inter_area / min_area) >= 0.50:
        return True

    # Rotated coordinate frame (u, v) evaluation for slanted text
    eff_slant_ang = slanted_ang if is_collinear_slanted else (
        float(b1.get("angle", 0.0) or 0.0) if abs(float(b1.get("angle", 0.0) or 0.0)) >= 8.0
        else float(b2.get("angle", 0.0) or 0.0)
    )
    if abs(eff_slant_ang) >= 8.0:
        rad_s = math.radians(eff_slant_ang)
        cos_s, sin_s = math.cos(rad_s), math.sin(rad_s)
        u_axis = np.array([cos_s, sin_s], dtype=np.float32)
        v_axis = np.array([-sin_s, cos_s], dtype=np.float32)

        def _get_box_pts(b_dict):
            if b_dict.get("polygon") and len(b_dict["polygon"]) >= 4:
                return np.asarray(b_dict["polygon"], dtype=np.float32)
            bx1_l = min(b_dict["xmin"], b_dict["xmax"])
            by1_l = min(b_dict["ymin"], b_dict["ymax"])
            bx2_l = max(b_dict["xmin"], b_dict["xmax"])
            by2_l = max(b_dict["ymin"], b_dict["ymax"])
            return np.array([[bx1_l, by1_l], [bx2_l, by1_l], [bx2_l, by2_l], [bx1_l, by2_l]], dtype=np.float32)

        pts1_s = _get_box_pts(b1)
        pts2_s = _get_box_pts(b2)

        u1_proj = pts1_s @ u_axis
        v1_proj = pts1_s @ v_axis
        u2_proj = pts2_s @ u_axis
        v2_proj = pts2_s @ v_axis

        u1_min, u1_max = float(u1_proj.min()), float(u1_proj.max())
        v1_min, v1_max = float(v1_proj.min()), float(v1_proj.max())
        u2_min, u2_max = float(u2_proj.min()), float(u2_proj.max())
        v2_min, v2_max = float(v2_proj.min()), float(v2_proj.max())

        w1_rot = max(1.0, u1_max - u1_min)
        h1_rot = max(1.0, v1_max - v1_min)
        w2_rot = max(1.0, u2_max - u2_min)
        h2_rot = max(1.0, v2_max - v2_min)

        min_w_rot, max_w_rot = min(w1_rot, w2_rot), max(w1_rot, w2_rot)
        min_h_rot, max_h_rot = min(h1_rot, h2_rot), max(h1_rot, h2_rot)

        u_ov = max(0.0, min(u1_max, u2_max) - max(u1_min, u2_min))
        v_ov = max(0.0, min(v1_max, v2_max) - max(v1_min, v2_min))

        u_g = max(0.0, max(u1_min, u2_min) - min(u1_max, u2_max))
        v_g = max(0.0, max(v1_min, v2_min) - min(v1_max, v2_max))

        u_mid1 = (u1_min + u1_max) / 2.0
        u_mid2 = (u2_min + u2_max) / 2.0
        v_mid1 = (v1_min + v1_max) / 2.0
        v_mid2 = (v2_min + v2_max) / 2.0

        # Sub-case A: Same-line slanted words / fragments
        is_same_slanted_line = (v_ov >= 0.40 * min_h_rot or abs(v_mid1 - v_mid2) <= max_h_rot * 0.45)
        if is_same_slanted_line:
            max_word_gap_rot = max(10, int((1.30 if (same_bubble or is_collinear_slanted) else 0.85) * max_h_rot * h_scale))
            if u_g <= max_word_gap_rot:
                return True

        # Sub-case B: Multi-line slanted text (stacked lines in slanted paragraph)
        if v1_min <= v2_min:
            t_vmin, t_vmax = v1_min, v1_max
            b_vmin, b_vmax = v2_min, v2_max
        else:
            t_vmin, t_vmax = v2_min, v2_max
            b_vmin, b_vmax = v1_min, v1_max

        curr_vg = b_vmin - t_vmax
        if curr_vg < 0:
            vg_ok = (-curr_vg) <= max(6, int(0.60 * min_h_rot))
        else:
            vg_mult = 2.2 if (same_bubble or adaptive_spacing) else 0.80
            vg_ok = curr_vg <= max(6, int(vg_mult * min_h_rot * v_scale))

        if vg_ok:
            u_aligned = (
                (u_ov / max_w_rot >= 0.25)
                or (abs(u_mid1 - u_mid2) <= max_w_rot * 0.45)
                or (abs(u1_min - u2_min) <= max(14, int(0.25 * max_w_rot)))
                or (same_bubble and (u_ov > 0 or abs(u_mid1 - u_mid2) <= max_w_rot * 0.55))
            )
            if u_aligned:
                return True

    line_h1 = estimate_line_height(b1, has_cjk)
    line_h2 = estimate_line_height(b2, has_cjk)
    min_line_h = min(line_h1, line_h2)
    max_line_h = max(line_h1, line_h2)

    is_multiline_block1 = (b1.get("line_count", 1) > 1 or len(b1.get("lines", [])) > 1 or len(str(b1.get("text", "")).splitlines()) > 1)
    is_multiline_block2 = (b2.get("line_count", 1) > 1 or len(b2.get("lines", [])) > 1 or len(str(b2.get("text", "")).splitlines()) > 1)
    is_stacked_multi1 = is_multiline_block1 or (not has_cjk and h1 > line_h1 * 1.45)
    is_stacked_multi2 = is_multiline_block2 or (not has_cjk and h2 > line_h2 * 1.45)

    def _box_line_orient(bx: Dict[str, Any], bw: float, bh: float, is_cjk_blk: bool) -> str:
        lns = bx.get("lines") or []
        v_cnt, h_cnt = 0, 0
        for ln in lns:
            try:
                pts_l = np.asarray(ln, dtype=np.float32)
                if len(pts_l) >= 3:
                    lw_l = float(np.max(pts_l[:, 0]) - np.min(pts_l[:, 0]))
                    lh_l = float(np.max(pts_l[:, 1]) - np.min(pts_l[:, 1]))
                    if lh_l >= lw_l * 1.25:
                        v_cnt += 1
                    elif lw_l >= lh_l * 1.25:
                        h_cnt += 1
            except Exception:
                continue
        if v_cnt > h_cnt:
            return "vertical"
        if h_cnt > v_cnt:
            return "horizontal"
        if is_cjk_blk:
            txt_b = str(bx.get("text", "")).strip()
            has_hangul_only = any('\uac00' <= c <= '\ud7af' for c in txt_b) and not any(
                ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u30ff') for c in txt_b
            )
            if not has_hangul_only and len(txt_b) >= 2:
                if bh >= bw * 1.35:
                    return "vertical"
                if bw >= bh * 1.35:
                    return "horizontal"
        return "unknown"

    def _est_vert_cols(bx: Dict[str, Any], bw: float, bh: float) -> int:
        txt_b = str(bx.get("text", "")).strip()
        c = max(1, int(bx.get("line_count", 1) or 1), len(bx.get("lines", []) or []), len(txt_b.splitlines()))
        if c == 1 and bh > 0 and bw > 0 and not (bw >= bh * 1.35):
            cjk_len = sum(1 for ch in txt_b if _is_cjk_char(ch))
            if cjk_len >= 6 and cjk_len > max(4.0, (bh / bw) * 1.8):
                est_k = max(2, int(round(math.sqrt((cjk_len * bw) / max(1.0, bh)))))
                c = max(c, est_k)
        return c

    def _is_hangul_only(txt_b: str) -> bool:
        return any('\uac00' <= c <= '\ud7af' for c in txt_b) and not any(
            ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u30ff') for c in txt_b
        )

    is_cjk1 = _is_cjk_block(str(b1.get("text", "")))
    is_cjk2 = _is_cjk_block(str(b2.get("text", "")))
    is_ko1 = _is_hangul_only(str(b1.get("text", "")))
    is_ko2 = _is_hangul_only(str(b2.get("text", "")))
    orient1 = _box_line_orient(b1, w1, h1, is_cjk1)
    orient2 = _box_line_orient(b2, w2, h2, is_cjk2)
    cols1 = _est_vert_cols(b1, w1, h1) if (has_cjk and not is_ko1) else 1
    cols2 = _est_vert_cols(b2, w2, h2) if (has_cjk and not is_ko2) else 1
    is_vert_cjk1 = has_cjk and not is_ko1 and (
        orient1 == "vertical"
        or (orient1 != "horizontal" and cols1 >= 2 and "\n" not in str(b1.get("text", "")) and h1 >= w1 * 0.70)
    )
    is_vert_cjk2 = has_cjk and not is_ko2 and (
        orient2 == "vertical"
        or (orient2 != "horizontal" and cols2 >= 2 and "\n" not in str(b2.get("text", "")) and h2 >= w2 * 0.70)
    )

    # Criterion 2: Same-line fragments (horizontal text collinear fragments / words)
    # Reject horizontally separated multi-line columns (e.g. side-by-side comic panels)
    # and scale word-gap tolerance by single-line height instead of full block height.
    is_not_vert_columns = not (is_vert_cjk1 or is_vert_cjk2 or (has_cjk and h1 >= w1 * 1.20 and h2 >= w2 * 1.20))
    allow_same_line = is_not_vert_columns and not (
        (is_stacked_multi1 or is_stacked_multi2)
        and (not same_bubble or x_gap > 0 or abs(y1_min - y2_min) > max_line_h * 0.70)
    )
    if allow_same_line:
        a1 = float(b1.get("angle", 0.0) or 0.0)
        a2 = float(b2.get("angle", 0.0) or 0.0)
        eff_ang = a1 if abs(a1) >= 15.0 else a2
        if abs(eff_ang) >= 15.0:
            # Slanted collinearity check along slant line
            dx_mid = mid_x2 - mid_x1
            expected_y_diff = dx_mid * math.tan(math.radians(eff_ang))
            actual_y_diff = mid_y2 - mid_y1
            y_deviation = abs(actual_y_diff - expected_y_diff)
            slant_gap = math.hypot(x_gap, y_gap)
            max_word_gap = max(10, int(1.2 * max_line_h * h_scale))
            if y_deviation <= max_line_h * 0.50 and (slant_gap <= max_word_gap or x_gap <= max_word_gap):
                return True
        else:
            if (y_overlap_ratio >= 0.45 or abs(mid_y1 - mid_y2) <= max_line_h * 0.40) and (min_line_h / max_line_h) >= 0.40:
                max_word_gap = max(8, int((1.20 if same_bubble else 0.75) * max_line_h * h_scale))
                if x_gap <= max_word_gap:
                    return True

    # Criterion 3: Same-column fragments (single-column vertical text collinear fragments, CJK only)
    # Never fire on already multi-column vertical bubbles (stacked multi-column bubbles are distinct).
    if has_cjk and cols1 == 1 and cols2 == 1 and orient1 != "horizontal" and orient2 != "horizontal":
        is_not_horiz_lines = not (w1 >= h1 * 1.35 and w2 >= h2 * 1.35)
        if is_not_horiz_lines and (min_w / max_w) >= 0.40:
            if (x_overlap_ratio >= 0.45 or abs(mid_x1 - mid_x2) <= max_w * 0.40):
                max_char_gap = max(8, int((1.20 if same_bubble else 0.85) * max_w * v_scale))
                if y_gap <= max_char_gap:
                    return True

    # Criterion 4: Horizontal multi-line text (lines stacked vertically within bubble/dialogue block)
    is_incompatible_multiline = False
    if (is_multiline_block1 or is_multiline_block2) and not same_bubble:
        is_width_left_aligned = (min_w / max_w >= 0.65) and (abs(x1_min - x2_min) <= max(16, int(0.15 * max_w)))
        is_tight_continuation = (
            (y1_max <= y2_min or y2_max <= y1_min)
            and is_width_left_aligned
            and y_gap <= max(6, int(0.45 * min_line_h))
        )
        if is_multiline_block1 and is_multiline_block2 and (min_w / max_w >= 0.75) and abs(x1_min - x2_min) <= max(16, int(0.15 * max_w)):
            if y_gap > max(20, int(1.2 * min_line_h)):
                is_incompatible_multiline = True
            else:
                is_incompatible_multiline = False
        elif is_tight_continuation:
            is_incompatible_multiline = False
        else:
            is_incompatible_multiline = True

    is_horiz_candidate = (
        (not has_cjk)
        or (h1 <= w1 * 1.50 and h2 <= w2 * 1.50)
        or (max(w1, w2) >= max_line_h * 1.5)
    ) and not is_incompatible_multiline and not (is_vert_cjk1 or is_vert_cjk2)
    if is_horiz_candidate and (min_line_h / max_line_h) >= 0.30:
        if y1_min <= y2_min:
            t_ymin, t_ymax = y1_min, y1_max
            b_ymin, b_ymax = y2_min, y2_max
            t_line_h, b_line_h = line_h1, line_h2
        else:
            t_ymin, t_ymax = y2_min, y2_max
            b_ymin, b_ymax = y1_min, y1_max
            t_line_h, b_line_h = line_h2, line_h1

        if b_ymin >= t_ymin and b_ymax >= t_ymax:
            curr_y_gap = b_ymin - t_ymax
            est_line_h = (t_line_h + b_line_h) / 2.0
            if curr_y_gap < 0:
                y_overlap_len = -curr_y_gap
                y_gap_ok = y_overlap_len <= max(6, int((0.70 if same_bubble else 0.50) * est_line_h))
                if not same_bubble:
                    # Enforce strict paragraph integrity when bounding boxes overlap vertically in Y:
                    # 1) An already multi-line block cannot swallow an outside box encroaching on its corners
                    if b1.get("line_count", 1) > 1 or b2.get("line_count", 1) > 1 or len(b1.get("lines", [])) > 1 or len(b2.get("lines", [])) > 1:
                        y_gap_ok = False
                    # 2) Reject if horizontally staggered/offset (not aligned in center or edges)
                    elif abs(mid_x1 - mid_x2) > max_w * 0.25 and abs(x1_min - x2_min) > max_w * 0.20 and abs(x1_max - x2_max) > max_w * 0.20:
                        y_gap_ok = False
            else:
                strong_h_align = (x_overlap_ratio >= 0.70 and abs(mid_x1 - mid_x2) <= max_w * 0.25)
                is_coord_only_default = (image is None and bubble_labels is None and not adaptive_spacing)

                if not is_coord_only_default:
                    if same_bubble:
                        gap_mult = 2.2
                    elif adaptive_spacing:
                        gap_mult = 2.2 if strong_h_align else 1.8
                    else:
                        gap_mult = 0.70
                else:
                    gap_mult = 0.70

                max_line_gap = max(4, int(gap_mult * min_line_h * v_scale))
                y_gap_ok = curr_y_gap <= max_line_gap

            if y_gap_ok:
                x_aligned = (
                    (x_overlap_ratio >= 0.35 and abs(mid_x1 - mid_x2) <= max_w * 0.65)
                    or (x_overlap > 0 and (x_overlap / max_w >= 0.30) and abs(mid_x1 - mid_x2) <= max_w * 0.40)
                    or (abs(x1_min - x2_min) <= max(12, int(0.20 * max_w)) and x_overlap > 0)
                    or (abs(x1_max - x2_max) <= max(12, int(0.20 * max_w)) and x_overlap > 0)
                    or (abs(mid_x1 - mid_x2) <= max(12, int(0.20 * max_w)) and x_overlap > 0)
                    or (same_bubble and (x_overlap > 0 or abs(mid_x1 - mid_x2) <= max_w * 0.50))
                )
                if x_aligned:
                    return True

    # Criterion 5: Vertical multi-column text (columns side-by-side in same bubble, CJK only)
    if has_cjk and orient1 != "horizontal" and orient2 != "horizontal":
        col_w1 = w1 / float(cols1)
        col_w2 = w2 / float(cols2)
        min_col_w = min(col_w1, col_w2)
        max_col_w = max(col_w1, col_w2)

        is_multicolumn1 = cols1 > 1
        is_multicolumn2 = cols2 > 1
        is_incompatible_multicolumn = False
        if is_multicolumn1 and is_multicolumn2:
            # Two already-complete multi-column vertical blocks (e.g. separate CTD bubbles)
            # must only merge if tightly height- and top-aligned on the exact same horizontal row.
            aligned_multi = (
                (min_h / max_h >= 0.75)
                and (y_overlap_ratio >= 0.65)
                and abs(y1_min - y2_min) <= max(16, int(0.18 * max_h))
            )
            if not aligned_multi:
                is_incompatible_multicolumn = True
        elif (is_multicolumn1 or is_multicolumn2) and not same_bubble:
            is_incompatible_multicolumn = True

        is_vert_candidate = (
            not (w1 >= h1 * 1.50 and w2 >= h2 * 1.50)
            and (min_col_w / max_col_w) >= 0.30
            and max(h1, h2) >= max_col_w * 0.8
            and not is_incompatible_multicolumn
        )
        if is_vert_candidate:
            if x1_min >= x2_min:
                r_xmin, r_xmax = x1_min, x1_max
                l_xmin, l_xmax = x2_min, x2_max
                r_col_w, l_col_w = col_w1, col_w2
            else:
                r_xmin, r_xmax = x2_min, x2_max
                l_xmin, l_xmax = x1_min, x1_max
                r_col_w, l_col_w = col_w2, col_w1

            if r_xmin >= l_xmin and r_xmax >= l_xmax:
                curr_x_gap = r_xmin - l_xmax
                est_col_w = (r_col_w + l_col_w) / 2.0
                if curr_x_gap < 0:
                    x_overlap_len = -curr_x_gap
                    x_gap_ok = x_overlap_len <= max(6, int((0.70 if same_bubble else 0.50) * est_col_w))
                else:
                    is_coord_only_default = (image is None and bubble_labels is None and not adaptive_spacing)
                    if is_multicolumn1 and is_multicolumn2:
                        col_gap_mult = 0.85 if same_bubble else 0.55
                    elif is_multicolumn1 or is_multicolumn2:
                        col_gap_mult = 1.25 if same_bubble else 0.70
                    elif not is_coord_only_default:
                        if same_bubble:
                            col_gap_mult = 2.0
                        elif adaptive_spacing:
                            col_gap_mult = 1.9
                        else:
                            col_gap_mult = 0.70
                    else:
                        col_gap_mult = 0.70

                    max_col_gap = max(4, int(col_gap_mult * min_col_w * h_scale))
                    x_gap_ok = curr_x_gap <= max_col_gap

                if x_gap_ok:
                    if is_multicolumn1 or is_multicolumn2:
                        y_aligned = (
                            y_overlap > 0
                            and (y_overlap_ratio >= 0.50)
                            and (abs(mid_y1 - mid_y2) <= max_h * 0.35 or abs(y1_min - y2_min) <= max(12, int(0.20 * max_h)))
                        )
                    else:
                        y_aligned = (
                            (y_overlap_ratio >= 0.35 and abs(mid_y1 - mid_y2) <= max_h * 0.65)
                            or (y_overlap > 0 and (y_overlap / max_h >= 0.30 or y_overlap / min_h >= 0.50))
                            or (y_overlap > 0 and abs(y1_min - y2_min) <= max_col_w * 2.0)
                            or (abs(y1_min - y2_min) <= max(12, int(0.20 * max_h)) and y_overlap > 0)
                            or (abs(y1_max - y2_max) <= max(12, int(0.20 * max_h)) and y_overlap > 0)
                            or (same_bubble and y_overlap > 0 and abs(mid_y1 - mid_y2) <= max_h * 0.55)
                        )
                    if y_aligned:
                        return True

    return False


def _box_bounds_and_area(b: Dict[str, Any]) -> Tuple[int, int, int, int, float]:
    bx1 = int(round(min(b["xmin"], b["xmax"])))
    by1 = int(round(min(b["ymin"], b["ymax"])))
    bx2 = int(round(max(b["xmin"], b["xmax"])))
    by2 = int(round(max(b["ymin"], b["ymax"])))
    return bx1, by1, bx2, by2, float(max(1, bx2 - bx1) * max(1, by2 - by1))


def _prefer_box_text(cand: Dict[str, Any], prev: Dict[str, Any]) -> bool:
    """Prefer fuller/enclosing OCR text over a smaller or partial fragment even if fragment conf is higher."""
    t_curr = str(cand.get("text", "")).strip()
    t_prev = str(prev.get("text", "")).strip()
    if not t_curr:
        return False
    if not t_prev:
        return True
    _, _, _, _, a_curr = _box_bounds_and_area(cand)
    _, _, _, _, a_prev = _box_bounds_and_area(prev)
    c_curr = float(cand.get("conf", 0.0) or 0.0)
    c_prev = float(prev.get("conf", 0.0) or 0.0)
    if a_prev >= a_curr * 1.5 and (len(t_prev) >= len(t_curr) * 0.75 or len(t_prev.splitlines()) > len(t_curr.splitlines())):
        return False
    if a_curr >= a_prev * 1.5 and (len(t_curr) >= len(t_prev) * 0.75 or len(t_curr.splitlines()) > len(t_prev.splitlines())):
        return True
    if len(t_curr) > len(t_prev) * 1.35 + 3 and c_curr >= 0.25:
        return True
    if len(t_prev) > len(t_curr) * 1.35 + 3 and c_prev >= 0.25:
        return False
    return c_curr > c_prev


def _prune_subsumed_boxes(boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop smaller nested duplicate detections already enclosed and covered by a larger parent box."""
    if len(boxes) <= 1:
        return [dict(b) for b in boxes]
    ranked = sorted(range(len(boxes)), key=lambda i: _box_bounds_and_area(boxes[i])[4], reverse=True)
    kept: List[Dict[str, Any]] = []
    for idx in ranked:
        cand = dict(boxes[idx])
        cx1, cy1, cx2, cy2, c_area = _box_bounds_and_area(cand)
        subsumed = False
        for parent in kept:
            px1, py1, px2, py2, p_area = _box_bounds_and_area(parent)
            if p_area < c_area * 1.5:
                continue
            inter = max(0, min(px2, cx2) - max(px1, cx1)) * max(0, min(py2, cy2) - max(py1, cy1))
            if inter >= 0.70 * c_area and not _prefer_box_text(cand, parent):
                subsumed = True
                break
        if not subsumed:
            kept.append(cand)
    return kept


def _dedup_overlapping_boxes(
    boxes_sorted: List[Dict[str, Any]],
    min_x_ov: float = 0.60,
    min_y_ov: float = 0.40,
) -> List[Dict[str, Any]]:
    """Deduplicates heavily overlapping 2D duplicate detections within a single row or column."""
    deduped: List[Dict[str, Any]] = []
    for b in boxes_sorted:
        t_curr = str(b.get("text", "")).strip()
        is_dup = False
        for prev_b in deduped:
            t_prev = str(prev_b.get("text", "")).strip()
            ov_x = max(0, min(b["xmax"], prev_b["xmax"]) - max(b["xmin"], prev_b["xmin"]))
            ov_y = max(0, min(b["ymax"], prev_b["ymax"]) - max(b["ymin"], prev_b["ymin"]))
            min_w_b = min(b["xmax"] - b["xmin"], prev_b["xmax"] - prev_b["xmin"])
            min_h_b = min(b["ymax"] - b["ymin"], prev_b["ymax"] - prev_b["ymin"])
            if (
                min_w_b > 0 and (ov_x / float(min_w_b)) >= min_x_ov
                and min_h_b > 0 and (ov_y / float(min_h_b)) >= min_y_ov
            ):
                if t_curr == t_prev or not t_curr:
                    is_dup = True
                    break
                if _prefer_box_text(b, prev_b) or (
                    abs(float(b.get("conf", 0.0) or 0.0) - float(prev_b.get("conf", 0.0) or 0.0)) <= 0.05
                    and len(t_curr) > len(t_prev)
                ):
                    prev_b["text"] = t_curr
                    prev_b["conf"] = b.get("conf")
                is_dup = True
                break
        if not is_dup and t_curr:
            deduped.append(b)
    return deduped


def merge_adjacent_boxes(
    raw_boxes: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
    v_thresh_ratio: float = 0.025,
    h_thresh_ratio: float = 0.035,
    image: Optional[np.ndarray] = None,
    adaptive_spacing: bool = False,
    qr_regions: Optional[List[Any]] = None
) -> List[Dict[str, Any]]:
    """
    Merges closely adjacent or overlapping text lines within speech bubbles.
    Effectively prevents merging adjacent independent dialogue bubbles or cross-QR bridges
    while preserving multi-line text aggregation for both horizontal and vertical text layouts.
    """
    if not raw_boxes:
        return []

    img_w = max(1, int(img_w))
    img_h = max(1, int(img_h))

    bubble_labels = None
    if image is not None:
        bubble_labels = compute_bubble_labels(image)
        if qr_regions is None:
            try:
                from app.core.ocr.qr_filter import QRCodeFilter
                qr_regions = QRCodeFilter().detect_regions(image)
            except Exception:
                qr_regions = None

        for b in raw_boxes:
            if not b.get("bg_color"):
                bx1 = max(0, min(int(round(b["xmin"])), img_w - 1))
                by1 = max(0, min(int(round(b["ymin"])), img_h - 1))
                bx2 = max(bx1 + 1, min(int(round(b["xmax"])), img_w))
                by2 = max(by1 + 1, min(int(round(b["ymax"])), img_h))
                crop = image[by1:by2, bx1:bx2]
                if crop.size > 0:
                    b["bg_color"] = get_background_color_hex(crop)

    n = len(raw_boxes)
    if n == 1:
        b = raw_boxes[0]
        ang = float(b.get("angle", 0.0) or 0.0)
        bx1 = int(round(min(b["xmin"], b["xmax"])))
        by1 = int(round(min(b["ymin"], b["ymax"])))
        bx2 = int(round(max(b["xmin"], b["xmax"])))
        by2 = int(round(max(b["ymin"], b["ymax"])))
        poly = b.get("polygon")
        if poly is None:
            poly = [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]
        single_text = str(b.get("text", "")).strip()
        return [{
            "xmin": bx1,
            "ymin": by1,
            "xmax": bx2,
            "ymax": by2,
            "text": single_text,
            "conf": float(b.get("conf", 1.0) if b.get("conf") is not None else 1.0),
            "line_count": max(1, int(b.get("line_count", 1) or 1), len(single_text.splitlines())),
            "angle": ang,
            "polygon": poly,
            "bg_color": b.get("bg_color")
        }]

    # Build adjacency graph based on precise pairing criteria
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if can_merge_pair(
                raw_boxes[i],
                raw_boxes[j],
                img_w,
                img_h,
                v_thresh_ratio=v_thresh_ratio,
                h_thresh_ratio=h_thresh_ratio,
                image=image,
                bubble_labels=bubble_labels,
                adaptive_spacing=adaptive_spacing,
                qr_regions=qr_regions
            ):
                adj[i].append(j)
                adj[j].append(i)

    # Find connected components (bubble clusters)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if not visited[i]:
            component = []
            queue = [i]
            visited[i] = True
            while queue:
                curr = queue.pop(0)
                component.append(curr)
                for neighbor in adj[curr]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            clusters.append(component)

    # Preserve natural document reading order by earliest appearance
    clusters.sort(key=lambda comp: min(comp))

    merged = []
    for comp in clusters:
        raw_comp_boxes = [raw_boxes[idx] for idx in comp]
        c_xmin = min(min(b["xmin"], b["xmax"]) for b in raw_comp_boxes)
        c_ymin = min(min(b["ymin"], b["ymax"]) for b in raw_comp_boxes)
        c_xmax = max(max(b["xmin"], b["xmax"]) for b in raw_comp_boxes)
        c_ymax = max(max(b["ymin"], b["ymax"]) for b in raw_comp_boxes)
        comp_boxes = _prune_subsumed_boxes(raw_comp_boxes)

        all_text = "".join(str(b.get("text", "")) for b in comp_boxes)
        has_cjk = any(_is_cjk_char(c) for c in all_text)
        has_hangul = any('\uac00' <= c <= '\ud7af' for c in all_text)
        has_kana_or_han = any(('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u30ff') for c in all_text)
        if not has_cjk or (has_hangul and not has_kana_or_han):
            is_vertical_cluster = False
        else:
            cluster_w = max(1, c_xmax - c_xmin)
            cluster_h = max(1, c_ymax - c_ymin)
            # Only count genuine vertical text columns (tall aspect >= 1.8 and min height/width)
            # so a narrow digit like '1' inside horizontal '第1話' never votes as a vertical column.
            vert_cols = sum(
                1 for b in comp_boxes
                if abs(b["ymax"] - b["ymin"]) >= abs(b["xmax"] - b["xmin"]) * 1.80
                and abs(b["ymax"] - b["ymin"]) >= 32
                and abs(b["xmax"] - b["xmin"]) >= 10
            )
            vert_boxes = sum(1 for b in comp_boxes if abs(b["ymax"] - b["ymin"]) >= abs(b["xmax"] - b["xmin"]) * 1.30 and abs(b["xmax"] - b["xmin"]) >= 14)
            horiz_boxes = sum(1 for b in comp_boxes if abs(b["xmax"] - b["xmin"]) >= abs(b["ymax"] - b["ymin"]) * 1.30 and abs(b["ymax"] - b["ymin"]) >= 14)
            if cluster_h >= cluster_w * 1.20:
                is_vertical_cluster = True
            elif vert_cols >= 2 and vert_cols > horiz_boxes:
                # 3-4 packed vertical Japanese columns whose combined bubble is wider than tall
                is_vertical_cluster = True
            elif cluster_w >= cluster_h * 1.20:
                is_vertical_cluster = False
            elif vert_boxes > horiz_boxes:
                is_vertical_cluster = True
            elif horiz_boxes > vert_boxes:
                is_vertical_cluster = False
            else:
                is_vertical_cluster = cluster_h > cluster_w

        confs = [float(b.get("conf", 1.0) if b.get("conf") is not None else 1.0) for b in comp_boxes]

        if is_vertical_cluster:
            # Group into vertical columns (Japanese text: columns from Right to Left)
            sorted_boxes = sorted(
                comp_boxes,
                key=lambda b: (-max(b["xmin"], b["xmax"]), min(b["ymin"], b["ymax"]))
            )
            columns: List[List[Dict[str, Any]]] = []
            for b in sorted_boxes:
                b_xmin = min(b["xmin"], b["xmax"])
                b_xmax = max(b["xmin"], b["xmax"])
                b_w = max(1, b_xmax - b_xmin)
                matched_col = None
                for col in columns:
                    col_xmin = min(min(x["xmin"], x["xmax"]) for x in col)
                    col_xmax = max(max(x["xmin"], x["xmax"]) for x in col)
                    col_w = max(1, col_xmax - col_xmin)
                    x_ov = max(0, min(b_xmax, col_xmax) - max(b_xmin, col_xmin))
                    if x_ov >= 0.40 * min(b_w, col_w):
                        matched_col = col
                        break
                if matched_col is not None:
                    matched_col.append(b)
                else:
                    columns.append([b])

            # Ensure columns are ordered strictly from Right to Left
            columns.sort(key=lambda col: -max(max(b["xmin"], b["xmax"]) for b in col))

            column_texts = []
            col_line_counts = []
            for col in columns:
                col_sorted = sorted(col, key=lambda b: min(b["ymin"], b["ymax"]))
                deduped_col = _dedup_overlapping_boxes(col_sorted, min_x_ov=0.50, min_y_ov=0.60)
                col_text = _join_line_texts([str(b.get("text", "")).strip() for b in deduped_col])
                if col_text:
                    column_texts.append(col_text)
                    col_line_counts.append(max([1] + [int(b.get("line_count", 1) or 1) for b in deduped_col]))

            final_text = "\n".join(column_texts)
            line_count = max(len(column_texts), sum(col_line_counts)) if column_texts else max(
                [1] + [int(b.get("line_count", 1) or 1) for b in comp_boxes]
            )
        else:
            # Group into horizontal lines/rows (Top to Bottom)
            sorted_boxes = sorted(
                comp_boxes,
                key=lambda b: (min(b["ymin"], b["ymax"]), min(b["xmin"], b["xmax"]))
            )
            rows: List[List[Dict[str, Any]]] = []
            for b in sorted_boxes:
                b_ymin = min(b["ymin"], b["ymax"])
                b_ymax = max(b["ymin"], b["ymax"])
                b_h = max(1, b_ymax - b_ymin)
                matched_row = None
                for row in rows:
                    row_ymin = min(min(x["ymin"], x["ymax"]) for x in row)
                    row_ymax = max(max(x["ymin"], x["ymax"]) for x in row)
                    row_h = max(1, row_ymax - row_ymin)
                    y_ov = max(0, min(b_ymax, row_ymax) - max(b_ymin, row_ymin))
                    if y_ov >= 0.40 * min(b_h, row_h):
                        matched_row = row
                        break
                if matched_row is not None:
                    matched_row.append(b)
                else:
                    rows.append([b])

            # Ensure rows are ordered strictly from Top to Bottom
            rows.sort(key=lambda row: min(min(b["ymin"], b["ymax"]) for b in row))

            row_texts = []
            row_line_counts = []
            for row in rows:
                row_sorted = sorted(row, key=lambda b: min(b["xmin"], b["xmax"]))
                deduped_row = _dedup_overlapping_boxes(row_sorted, min_x_ov=0.60, min_y_ov=0.40)
                row_text = _join_line_texts([str(b.get("text", "")).strip() for b in deduped_row])
                if row_text:
                    row_texts.append(row_text)
                    row_line_counts.append(max([1] + [int(b.get("line_count", 1) or 1) for b in deduped_row]))

            final_text = "\n".join(row_texts)
            line_count = max(len(row_texts), len(final_text.splitlines()), sum(row_line_counts)) if row_texts else max(
                [1] + [int(b.get("line_count", 1) or 1) for b in comp_boxes]
            )

        angles = [float(b.get("angle", 0.0)) for b in raw_comp_boxes if "angle" in b and b.get("angle") is not None]
        avg_angle = float(np.median(angles)) if angles else 0.0

        all_pts = []
        for b in raw_comp_boxes:
            if b.get("polygon"):
                all_pts.extend(b["polygon"])
            else:
                bx1 = int(round(min(b["xmin"], b["xmax"])))
                by1 = int(round(min(b["ymin"], b["ymax"])))
                bx2 = int(round(max(b["xmin"], b["xmax"])))
                by2 = int(round(max(b["ymin"], b["ymax"])))
                all_pts.extend([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]])

        if len(comp_boxes) == 1 and comp_boxes[0].get("polygon"):
            single_poly = comp_boxes[0]["polygon"]
            merged_poly = order_polygon_vertices(single_poly, avg_angle) if abs(avg_angle) >= 2.5 and len(single_poly) == 4 else single_poly
        elif abs(avg_angle) >= 2.5 and len(all_pts) >= 3:
            pts_arr = np.asarray(all_pts, dtype=np.float32)
            rad = math.radians(avg_angle)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            u = np.array([cos_a, sin_a], dtype=np.float32)
            v = np.array([-sin_a, cos_a], dtype=np.float32)
            proj_u = pts_arr @ u
            proj_v = pts_arr @ v
            u_min, u_max = float(np.min(proj_u)), float(np.max(proj_u))
            v_min, v_max = float(np.min(proj_v)), float(np.max(proj_v))
            tl = u_min * u + v_min * v
            tr = u_max * u + v_min * v
            br = u_max * u + v_max * v
            bl = u_min * u + v_max * v
            merged_poly = [[int(round(p[0])), int(round(p[1]))] for p in [tl, tr, br, bl]]
            c_xmin = min(c_xmin, min(p[0] for p in merged_poly))
            c_ymin = min(c_ymin, min(p[1] for p in merged_poly))
            c_xmax = max(c_xmax, max(p[0] for p in merged_poly))
            c_ymax = max(c_ymax, max(p[1] for p in merged_poly))
        else:
            merged_poly = [
                [int(round(c_xmin)), int(round(c_ymin))],
                [int(round(c_xmax)), int(round(c_ymin))],
                [int(round(c_xmax)), int(round(c_ymax))],
                [int(round(c_xmin)), int(round(c_ymax))]
            ]

        merged.append({
            "xmin": int(round(c_xmin)),
            "ymin": int(round(c_ymin)),
            "xmax": int(round(c_xmax)),
            "ymax": int(round(c_ymax)),
            "text": final_text,
            "conf": float(np.mean(confs)) if confs else 1.0,
            "line_count": line_count,
            "angle": avg_angle,
            "polygon": merged_poly,
            "bg_color": comp_boxes[0].get("bg_color")
        })

    return merged


def classify_ocr_block_type(
    crop: Optional[np.ndarray],
    text: str,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
) -> str:
    """
    Classifies an OCR box as 'bubble' or 'onomatopoeia'.
    Floating subtitles/dialogue over textured art keep 'bubble'; only extreme-aspect
    non-uniform regions whose text does not match dialogue prose become 'onomatopoeia'.
    """
    from app.core.pipeline.utils import is_likely_dialogue_prose

    if is_likely_dialogue_prose(text):
        return BlockType.BUBBLE.value

    aspect = (xmax - xmin) / max(1, (ymax - ymin))
    if aspect > 4.0 or aspect < 0.15:
        is_uniform_banner = False
        if crop is not None and crop.size > 0:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            h_c, w_c = gray.shape[:2]
            if h_c >= 4 and w_c >= 4:
                border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
                border_std = float(np.std(border_pixels))
                med_lum = float(np.median(border_pixels))
                if border_std < 25.0 or med_lum > 220 or med_lum < 35:
                    is_uniform_banner = True
        if not is_uniform_banner:
            return BlockType.ONOMATOPOEIA.value
    return BlockType.BUBBLE.value
