import os
import re
import sys
import math
try:
    import torch
except ImportError:
    torch = None
import uuid
import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Tuple, Sequence

try:
    from app.core.ocr.base import merge_adjacent_boxes, calculate_polygon_angle, classify_ocr_block_type
    from app.core.ocr.reading_order import sort_reading_order
    from app.core.models import TranslationBlock, ReadingOrderMode, TextDirection
except ImportError:
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from app.core.ocr.base import merge_adjacent_boxes, calculate_polygon_angle, classify_ocr_block_type
    from app.core.ocr.reading_order import sort_reading_order
    from app.core.models import TranslationBlock, ReadingOrderMode, TextDirection

try:
    from app.core.pipeline import (
        clean_ocr_syntax, clean_translation_syntax, normalize_domain_slang,
        prioritize_english_routing, normalize_source_lang, is_auto_source_lang
    )
except Exception:
    import re
    def clean_ocr_syntax(t: str) -> str:
        if not t: return ""
        t = re.sub(r'(\b\w+)\s*[:;]\s*([a-zA-Z]+)\b', r'\1 \2', t.strip())
        t = re.sub(r'[:;]\s*$', '', t)
        t = t.replace('》', '!').replace('《', '').replace('「', '"').replace('」', '"')
        return re.sub(r'\s{2,}', ' ', t).strip()
    def clean_translation_syntax(t: str, o: str = "") -> str:
        if not t: return ""
        t = re.sub(r'[：:]\s*[\u4e00-\u9fa5a-zA-Z]{1,4}\s*$', '', t.strip())
        return re.sub(r'[：:;；\-_]\s*$', '', t).strip()
    def normalize_domain_slang(t: str) -> str:
        if not t: return ""
        t = re.sub(r'\bGF\b', 'girlfriend', t)
        t = re.sub(r"\bBF['’]s\b", "boyfriend's", t)
        t = re.sub(r'\bBF\b', 'boyfriend', t)
        return re.sub(r'\b(no[-_ ]?fap)\b', 'no-fap', t, flags=re.IGNORECASE)
    def normalize_source_lang(lang: Optional[str]) -> str:
        if not lang: return "auto"
        l = str(lang).strip().lower()
        if l in ("auto", "自动识别", "自动", "unknown", "none", ""): return "auto"
        if any(w in l for w in ["japan", "ja", "日"]): return "ja"
        if any(w in l for w in ["en", "eng", "english", "latin", "英"]): return "en"
        if any(w in l for w in ["korean", "ko", "hangul", "韩"]): return "ko"
        if any(w in l for w in ["cht", "zh-tw", "chinese_cht", "ch_tra", "繁"]): return "cht"
        if any(w in l for w in ["chinese", "chs", "ch", "zh", "zh-cn", "ch_sim", "中"]): return "chs"
        return l
    def is_auto_source_lang(lang: Optional[str]) -> bool:
        return normalize_source_lang(lang) == "auto"
    def prioritize_english_routing(lang=None, image=None, text=None) -> bool:
        return bool(lang and normalize_source_lang(lang) == "en")



_CPT_FLEX_NULL_PRIORS = (
    "タクシー運転手さん一番うまい店に連れてって",
    "私のフォントを使うことを",
)


def compute_box_iou(b1: Dict[str, Any], b2: Dict[str, Any]) -> Tuple[float, float]:
    """
    Computes Intersection over Union (IoU) and Coverage ratio between two bounding boxes.
    Coverage is defined as inter_area / min(area1, area2).
    """
    x1 = max(float(b1.get('xmin', 0)), float(b2.get('xmin', 0)))
    y1 = max(float(b1.get('ymin', 0)), float(b2.get('ymin', 0)))
    x2 = min(float(b1.get('xmax', 0)), float(b2.get('xmax', 0)))
    y2 = min(float(b1.get('ymax', 0)), float(b2.get('ymax', 0)))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = max(1.0, float(b1.get('xmax', 0) - b1.get('xmin', 0)) * float(b1.get('ymax', 0) - b1.get('ymin', 0)))
    a2 = max(1.0, float(b2.get('xmax', 0) - b2.get('xmin', 0)) * float(b2.get('ymax', 0) - b2.get('ymin', 0)))
    union = a1 + a2 - inter
    iou = inter / max(1.0, union)
    coverage = inter / min(a1, a2)
    return float(iou), float(coverage)


def fuse_detected_boxes(
    primary_boxes: List[Dict[str, Any]],
    secondary_boxes: List[Dict[str, Any]],
    iou_thresh: float = 0.35,
    coverage_thresh: float = 0.60,
    min_w: int = 12,
    min_h: int = 10
) -> List[Dict[str, Any]]:
    """
    Fuses candidate detection boxes from a primary detector (e.g. CTD) and a secondary detector (e.g. EasyOCR).
    - If a secondary box overlaps with an existing primary box (IoU >= iou_thresh or Coverage >= coverage_thresh),
      it is considered already captured, preserving the primary box's geometry (polygons etc.) while attaching
      secondary text/conf for recognition arbitration.
    - If a secondary box has no match and meets minimum dimensions, it is appended as a newly recovered text box.
    """
    fused: List[Dict[str, Any]] = [dict(b) for b in primary_boxes]
    for s_box in secondary_boxes:
        w = s_box.get('xmax', 0) - s_box.get('xmin', 0)
        h = s_box.get('ymax', 0) - s_box.get('ymin', 0)
        if w < min_w or h < min_h:
            continue

        matched_idx = -1
        best_cov = 0.0
        for idx, p_box in enumerate(fused):
            iou, cov = compute_box_iou(p_box, s_box)
            if iou >= iou_thresh or cov >= coverage_thresh:
                if cov > best_cov:
                    best_cov = cov
                    matched_idx = idx

        if matched_idx >= 0:
            # Attach secondary detector's text & conf to matched primary box and expand bounds
            p_box = fused[matched_idx]
            if (best_cov >= coverage_thresh or best_cov > 0.35) and abs(float(p_box.get("angle", 0.0) or 0.0)) < 8.0:
                p_box["xmin"] = min(int(p_box.get("xmin", 0)), int(s_box.get("xmin", 0)))
                p_box["ymin"] = min(int(p_box.get("ymin", 0)), int(s_box.get("ymin", 0)))
                p_box["xmax"] = max(int(p_box.get("xmax", 0)), int(s_box.get("xmax", 0)))
                p_box["ymax"] = max(int(p_box.get("ymax", 0)), int(s_box.get("ymax", 0)))
                x1_u, y1_u, x2_u, y2_u = p_box["xmin"], p_box["ymin"], p_box["xmax"], p_box["ymax"]
                p_box["polygon"] = [[x1_u, y1_u], [x2_u, y1_u], [x2_u, y2_u], [x1_u, y2_u]]
            if s_box.get("text"):
                if "sec_text" not in p_box or not p_box["sec_text"]:
                    p_box["sec_text"] = s_box.get("text", "")
                    p_box["sec_conf"] = float(s_box.get("conf", 0.0))
                else:
                    p_box["sec_text"] = p_box["sec_text"] + " " + s_box.get("text", "")
                    p_box["sec_conf"] = (float(p_box.get("sec_conf", 0.0)) + float(s_box.get("conf", 0.0))) / 2.0
                    p_box["_sec_multi"] = True
        else:
            # Recovered box: ensure standard fields
            new_box = dict(s_box)
            if "polygon" not in new_box:
                x1, y1 = new_box.get("xmin", 0), new_box.get("ymin", 0)
                x2, y2 = new_box.get("xmax", 0), new_box.get("ymax", 0)
                new_box["polygon"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if "angle" not in new_box:
                new_box["angle"] = 0.0
            fused.append(new_box)

    return fused


def ensemble_recognize_text(
    text_pri: str,
    conf_pri: float,
    text_sec: str,
    conf_sec: float,
    target_lang: str = "japan"
) -> Tuple[str, float]:
    """
    Arbitrates and fuses text recognition results from primary (e.g. Manga-OCR) and secondary (e.g. EasyOCR) engines.
    Prevents Manga-OCR Kana hallucinations on alphanumeric strings (names, numbers, English SFX)
    while preserving genuine Japanese Kana/Kanji and Chinese characters.
    """
    t1 = (text_pri or "").strip()
    t2 = (text_sec or "").strip()
    if not t1 and not t2:
        return "", 0.0
    if not t1:
        return t2, float(conf_sec)
    if not t2:
        return t1, float(conf_pri)
    if t1 == t2:
        return t1, min(1.0, max(float(conf_pri), float(conf_sec)) + 0.05)

    is_auto = any(w in str(target_lang).lower() for w in ["auto", "自动识别"])
    is_japanese = is_auto or any(w in str(target_lang).lower() for w in ["japan", "ja"])
    is_chinese = any(w in str(target_lang).lower() for w in ["ch", "chinese", "zh"])
    is_english = any(w in str(target_lang).lower() for w in ["en", "eng", "english"])

    def is_cjk(c: str) -> bool:
        return ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff')

    cjk_cnt1 = sum(1 for c in t1 if is_cjk(c))
    cjk_cnt2 = sum(1 for c in t2 if is_cjk(c))
    latin_letters_cnt1 = sum(1 for c in t1 if ('a' <= c <= 'z' or 'A' <= c <= 'Z' or '\uff21' <= c <= '\uff3a' or '\uff41' <= c <= '\uff5a'))
    latin_letters_cnt2 = sum(1 for c in t2 if ('a' <= c <= 'z' or 'A' <= c <= 'Z'))
    alphanumeric_cnt1 = sum(1 for c in t1 if (c.isalnum() or c in ".,!?'\"-()") and not is_cjk(c))
    alphanumeric_cnt2 = sum(1 for c in t2 if (c.isalnum() or c in ".,!?'\"-()") and not is_cjk(c))

    import re
    words_sec = re.findall(r'[a-zA-Z]{2,}', t2)
    has_substantial_english = (len(words_sec) >= 2 or (len(words_sec) >= 1 and latin_letters_cnt2 >= 4))
    is_pri_repetitive = len(t1) >= 15 and len(set(t1)) <= 3

    # High-confidence multi-character CJK override when primary collapsed to a fragment
    if cjk_cnt2 >= max(6, cjk_cnt1 * 3) and conf_sec >= 0.90:
        return t2, float(conf_sec)

    # New robust logic for auto mode using character ratios
    if is_auto:
        t1_cjk_ratio = cjk_cnt1 / max(1, len(t1))
        t2_latin_ratio = latin_letters_cnt2 / max(1, len(t2))
        t1_latin_ratio = latin_letters_cnt1 / max(1, len(t1))

        # If EasyOCR found a genuine multi-word English sentence/phrase with zero CJK, never let MangaOCR hallucinate over it
        has_clear_multiword_latin = (
            len(words_sec) >= 4
            and cjk_cnt2 == 0
            and latin_letters_cnt2 >= 16
            and latin_letters_cnt2 > cjk_cnt1
            and t2_latin_ratio >= 0.55
            and conf_sec >= 0.05
        )
        if len(words_sec) >= 2 and cjk_cnt2 == 0 and t2_latin_ratio >= 0.60 and (conf_sec >= 0.25 or has_clear_multiword_latin):
            return t2, float(conf_sec)

        # If EasyOCR strongly believes it's English (high latin ratio) and it's longer than hallucinated kana
        if t2_latin_ratio >= 0.6 and latin_letters_cnt2 > cjk_cnt1 and (conf_sec >= 0.25 or has_clear_multiword_latin):
            if cjk_cnt1 < latin_letters_cnt2:
                return t2, float(conf_sec)

        # If MangaOCR strongly believes it's Japanese (high CJK ratio)
        if t1_cjk_ratio >= 0.5 and cjk_cnt1 > latin_letters_cnt2:
            return t1, float(conf_pri)

    # Case 1: Alphanumeric & English protection against Manga-OCR Japanese kana hallucination
    # e.g., t1="アリス(19)" or "フレンドA" or "ハハ" when original comic text is pure English "Chris (19)" or "Friend A" or "Haha"
    # Or English chapter banners / game stats where Manga-OCR outputs kana hallucination or repetitive loops
    if (latin_letters_cnt2 >= 2 and cjk_cnt2 == 0 and conf_sec >= 0.20) or (
        len(words_sec) >= 4 and cjk_cnt2 == 0 and latin_letters_cnt2 >= 16
        and latin_letters_cnt2 > cjk_cnt1 * 1.5 and (latin_letters_cnt2 / max(1, len(t2))) >= 0.55 and conf_sec >= 0.05
    ):
        # 1a. Primary has NO CJK at all (or is repetitive looping hallucination)
        if cjk_cnt1 == 0 or is_pri_repetitive:
            return t2, float(conf_sec)
        # 1b. High confidence secondary English (>= 0.75)
        if conf_sec >= 0.75:
            if alphanumeric_cnt1 >= 1 or conf_sec >= conf_pri or latin_letters_cnt2 >= 4:
                return t2, float(conf_sec)
        # 1c. Primary contains latin noise or non-CJK alphanumeric gibberish (preserve CJK + numbers like '100万円')
        if latin_letters_cnt1 >= 3 or (alphanumeric_cnt1 >= 3 and cjk_cnt1 == 0):
            return t2, float(conf_sec)
        # 1d. Secondary has substantial English words and far outweighs CJK (e.g. status screens / banners)
        if has_substantial_english and (latin_letters_cnt2 >= 10 or latin_letters_cnt2 >= cjk_cnt1 * 2.5):
            return t2, float(conf_sec)

    # Case 1e: Mixed CJK + heavy English banner (e.g. "月面重力加速度 Copyright (C) ... All Rights Reserved")
    # where Manga-OCR mangles the Latin tail into garbled letters while secondary OCR reads both cleanly.
    if (
        len(words_sec) >= 3
        and latin_letters_cnt2 >= 16
        and conf_sec >= 0.85
        and latin_letters_cnt2 > cjk_cnt2 * 2
        and (latin_letters_cnt1 >= 8 or latin_letters_cnt1 > cjk_cnt1)
    ):
        return t2, float(conf_sec)

    # Case 2: Genuine CJK protection for Japanese/Chinese manga
    # Manga-OCR is vastly superior for authentic Japanese kana/kanji over EasyOCR:
    if (is_japanese or is_chinese) and cjk_cnt1 > 0:
        # If secondary has no CJK or lower confidence, trust Manga-OCR:
        if cjk_cnt2 == 0 or conf_pri >= conf_sec:
            return t1, float(conf_pri)

    # Case 3: English target language
    if is_english:
        if latin_letters_cnt2 > latin_letters_cnt1 and conf_sec >= 0.2:
            return t2, float(conf_sec)
        if latin_letters_cnt1 >= latin_letters_cnt2:
            return t1, float(conf_pri)

    # Case 4: Significant confidence gap (> 0.25)
    if conf_sec > conf_pri + 0.25:
        return t2, float(conf_sec)
    if conf_pri > conf_sec + 0.25:
        return t1, float(conf_pri)

    # Default to primary model
    return t1, float(conf_pri)


def get_background_color_hex(crop: np.ndarray) -> str:
    if crop is None or crop.size == 0:
        return "#FFFFFF"
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return "#FFFFFF"
    border_pixels = []
    border_pixels.extend(crop[0, :])
    border_pixels.extend(crop[h - 1, :])
    if h > 2:
        border_pixels.extend(crop[1:h - 1, 0])
        border_pixels.extend(crop[1:h - 1, w - 1])
    border_pixels = np.array(border_pixels)
    if len(border_pixels) == 0:
        return "#FFFFFF"
    median_color = np.median(border_pixels, axis=0).astype(int)
    # BGR to RGB
    b, g, r = median_color[0], median_color[1], median_color[2]
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}".upper()


def mask_crop_with_lines(crop: np.ndarray, box: Dict[str, Any], bx1: int, by1: int) -> np.ndarray:
    """
    Masks out pixels outside the segmented CTD text lines with the background color.
    Prevents recognition bleed where axis-aligned bounding box corners contain neighboring text.
    """
    if crop is None or crop.size == 0:
        return crop
    lines = box.get("lines")
    if not lines or len(lines) == 0:
        return crop
    try:
        masked_crop = crop.copy()
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        for ln in lines:
            pts = np.asarray(ln, dtype=np.int32) - np.array([bx1, by1], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (6, 6)))
        bg_hex = box.get("bg_color") or get_background_color_hex(crop)
        c_str = bg_hex.lstrip("#")
        if len(c_str) == 6:
            r_c, g_c, b_c = int(c_str[0:2], 16), int(c_str[2:4], 16), int(c_str[4:6], 16)
        else:
            r_c, g_c, b_c = 255, 255, 255
        masked_crop[mask == 0] = [b_c, g_c, r_c]
        return masked_crop
    except Exception:
        return crop


def sort_easyocr_fragments_2d(results: List[Any]) -> Tuple[str, float]:
    """
    Sorts 2D OCR text line fragments in natural reading order:
    Groups fragments into horizontal rows (lines), sorts each row left-to-right,
    and sorts lines top-to-bottom.
    Prevents scrambled lines such as "2 and1 masturlation later days".
    """
    if not results:
        return "", 0.0

    valid_items = []
    for r in results:
        if len(r) < 2:
            continue
        bbox, text = r[0], str(r[1]).strip()
        conf = float(r[2]) if len(r) > 2 else 1.0
        if not text:
            continue
        pts = np.asarray(bbox, dtype=np.float32)
        xmin = float(np.min(pts[:, 0]))
        ymin = float(np.min(pts[:, 1]))
        xmax = float(np.max(pts[:, 0]))
        ymax = float(np.max(pts[:, 1]))
        h = max(1.0, ymax - ymin)
        yc = (ymin + ymax) / 2.0
        valid_items.append({
            "text": text,
            "conf": conf,
            "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
            "yc": yc, "h": h
        })

    if not valid_items:
        return "", 0.0
    if len(valid_items) == 1:
        return valid_items[0]["text"], valid_items[0]["conf"]

    # Initial sort by vertical position
    valid_items.sort(key=lambda item: item["ymin"])

    # Cluster into horizontal text lines (rows)
    rows: List[List[Dict[str, Any]]] = []
    row_bounds: List[Tuple[float, float, float]] = []  # (ymin, ymax, h)

    for item in valid_items:
        matched_row_idx = -1
        for idx, (r_ymin, r_ymax, r_h) in enumerate(row_bounds):
            overlap = max(0.0, min(r_ymax, item["ymax"]) - max(r_ymin, item["ymin"]))
            min_h = min(r_h, item["h"])
            r_yc = (r_ymin + r_ymax) / 2.0
            if (overlap / max(1.0, min_h) >= 0.35) or (abs(item["yc"] - r_yc) <= 0.45 * min_h):
                matched_row_idx = idx
                break

        if matched_row_idx >= 0:
            rows[matched_row_idx].append(item)
            r_ymin, r_ymax, r_h = row_bounds[matched_row_idx]
            new_ymin = min(r_ymin, item["ymin"])
            new_ymax = max(r_ymax, item["ymax"])
            row_bounds[matched_row_idx] = (new_ymin, new_ymax, new_ymax - new_ymin)
        else:
            rows.append([item])
            row_bounds.append((item["ymin"], item["ymax"], item["h"]))

    # Sort each row left-to-right by xmin
    for r in rows:
        r.sort(key=lambda item: item["xmin"])

    # Sort rows top-to-bottom by row_ymin
    row_order = sorted(range(len(rows)), key=lambda idx: row_bounds[idx][0])

    import re as _re
    _spk_re = _re.compile(r"^\s*[\(\[\{（【〔][A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af_.\- ]{1,14}[\)\]\}）】〕]")
    ordered_lines = []
    all_confs = []
    for idx in row_order:
        line_text = " ".join(it["text"] for it in rows[idx] if it["text"])
        if line_text:
            ordered_lines.append(line_text)
            all_confs.extend(it["conf"] for it in rows[idx])

    if not ordered_lines:
        joined = ""
    else:
        parts = [ordered_lines[0]]
        for ln in ordered_lines[1:]:
            if _spk_re.match(ln):
                parts.append("\n" + ln)
            else:
                parts.append(" " + ln)
        joined = "".join(parts)
    avg_conf = float(np.mean(all_confs)) if all_confs else 0.0
    return joined, avg_conf


def rotate_crop_upright(crop: np.ndarray, angle: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Affine rotates crop upright to undo text line tilt angle (CW-downward positive).
    Expands bounding box to prevent clipping characters.
    """
    if abs(angle) < 2.5 or crop is None or crop.size == 0:
        return crop, None
    h, w = crop.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    new_w = max(w, int(np.ceil((h * sin_val) + (w * cos_val))))
    new_h = max(h, int(np.ceil((h * cos_val) + (w * sin_val))))
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]
    rotated = cv2.warpAffine(
        crop, rot_mat, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, rot_mat


def _count_scripts(text: str) -> Tuple[int, int, int, int]:
    """Counts (hangul, kana, hanzi, latin) characters in a text sample."""
    hangul = kana = hanzi = latin = 0
    for c in text:
        if ('\uac00' <= c <= '\ud7af') or ('\u1100' <= c <= '\u11ff') or ('\u3130' <= c <= '\u318f'):
            hangul += 1
        elif ('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff'):
            kana += 1
        elif '\u4e00' <= c <= '\u9fff':
            hanzi += 1
        elif ('a' <= c <= 'z') or ('A' <= c <= 'Z'):
            latin += 1
    return hangul, kana, hanzi, latin


def _classify_script_language(samples: Sequence[str], default_lang: str = "ja") -> Tuple[bool, str]:
    """
    Classifies page or box text samples into ('en' | 'ko' | 'chs' | 'ja').
    Returns (is_english, canonical_lang_code).
    """
    cleaned = [str(s).strip() for s in samples if s and str(s).strip()]
    if not cleaned:
        return False, default_lang

    combined = " ".join(cleaned)
    total_hangul, total_kana, total_hanzi, _ = _count_scripts(combined)
    total_cjk = total_kana + total_hanzi
    latin_words = re.findall(r'[a-zA-Z]{2,}', combined)
    distinct_words = set(w.lower() for w in latin_words)
    total_latin = sum(len(w) for w in latin_words)

    def _pick_non_en_lang() -> str:
        if total_hangul >= 2 or (total_hangul >= 1 and total_kana == 0 and total_hanzi == 0):
            return "ko"
        if total_kana > 0:
            return "ja"
        if total_hanzi >= 3:
            return "chs"
        return default_lang

    for s_txt in cleaned:
        s_hg, s_kn, s_hz, s_lat = _count_scripts(s_txt)
        s_cjk = s_kn + s_hz
        if s_hg >= 2 and s_lat == 0:
            return False, "ko"
        if s_cjk >= 3 and s_lat == 0:
            return False, _pick_non_en_lang()
        if (s_cjk >= 1 or s_hg >= 1) and total_latin < 8:
            return False, _pick_non_en_lang()

    if total_hangul == 0 and (total_cjk <= 2 or total_latin >= total_cjk * 5) and (
        (len(distinct_words) >= 3 and total_latin >= 10) or
        (len(distinct_words) >= 2 and total_latin >= 8 and len(latin_words) >= 3)
    ):
        return True, "en"

    return False, _pick_non_en_lang()


class OCREngine:
    def __init__(
        self,
        engine_type: str = "paddle",
        use_gpu: bool = True,
        lang: str = "japan",
        reading_direction: Optional[str] = None,
        enable_ensemble_detection: bool = False,
        enable_ensemble_recognition: bool = False,
        is_manual: Optional[bool] = None,
        source_lang: Optional[str] = None,
        rec_mode: str = "smart",
        en_recognizer: str = "ppocr_v6",
        zh_recognizer: str = "ppocr_v5_server",
        ja_recognizer: str = "manga_ocr",
        paddle_ocr_version: str = "PP-OCRv5",
        vlm_fallback: bool = False,
        vlm_conf_threshold: float = 0.72,
        vlm_llm_config: Any = None,
        max_font_size_pct: float = 0.0,
        skip_in_scene_props: bool = True,
    ):
        self.engine_type = engine_type
        if self.engine_type == "cpu_paddle":
            self.use_gpu = False
        else:
            self.use_gpu = use_gpu
        self.lang = lang
        self.reading_direction = reading_direction
        self.enable_ensemble_detection = enable_ensemble_detection
        self.enable_ensemble_recognition = enable_ensemble_recognition
        self.source_lang = source_lang
        self.rec_mode = rec_mode or "smart"
        self.en_recognizer = en_recognizer or "ppocr_v6"
        self.zh_recognizer = zh_recognizer or "ppocr_v5_server"
        self.ja_recognizer = ja_recognizer or "manga_ocr"
        self.paddle_ocr_version = paddle_ocr_version or "PP-OCRv5"
        self.vlm_fallback = bool(vlm_fallback)
        self.vlm_conf_threshold = float(vlm_conf_threshold)
        self.vlm_llm_config = vlm_llm_config
        self.max_font_size_pct = max(0.0, float(max_font_size_pct))
        self.skip_in_scene_props = bool(skip_in_scene_props)

        norm = self.normalize_lang(self.lang)
        if is_manual is not None:
            self.is_manual = bool(is_manual)
        elif source_lang is not None:
            self.is_manual = not is_auto_source_lang(source_lang)
        else:
            if norm in ("ko", "chs", "cht", "en"):
                self.is_manual = True
            else:
                self.is_manual = False

        self._paddle_ocr = None
        self._easyocr_reader = None
        self._easyocr_en_reader = None
        self._easyocr_readers: Dict[str, Any] = {}
        self._owned_easyocr_ids: set = set()
        self._transformer_recognizers: Dict[str, Any] = {}
        self._manga_ocr = None
        self._ctd_detector = None
        self._last_sec_used_cjk_transformer = False
        self.last_text_mask: Optional[np.ndarray] = None

    @staticmethod
    def normalize_lang(lang: Optional[str]) -> str:
        """Normalizes source language string to canonical code ('auto', 'ja', 'en', 'ko', 'chs', 'cht')."""
        return normalize_source_lang(lang)

    def is_manual_lang(self) -> bool:
        """Returns True if the current language was explicitly configured (not auto)."""
        return getattr(self, "is_manual", False)

    _GLOBAL_CTD_CACHE: Dict[str, Any] = {}

    def _init_ctd(self):
        if self._ctd_detector is None:
            cache_key = f"ctd_{bool(self.use_gpu)}"
            if cache_key in OCREngine._GLOBAL_CTD_CACHE:
                self._ctd_detector = OCREngine._GLOBAL_CTD_CACHE[cache_key]
            else:
                from app.core.ocr.ctd_engine import get_shared_ctd_engine
                self._ctd_detector = get_shared_ctd_engine(use_gpu=self.use_gpu)
                OCREngine._GLOBAL_CTD_CACHE[cache_key] = self._ctd_detector

    def _init_paddle(self):
        if self._paddle_ocr is None:
            import os
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            os.environ["FLAGS_use_onednn"] = "0"
            os.environ["FLAGS_use_mkldnn"] = "0"

            has_paddle_cuda = False
            try:
                import paddle
                paddle.set_flags({"FLAGS_use_onednn": False})
                paddle.set_num_threads(1)
                has_paddle_cuda = paddle.device.is_compiled_with_cuda() and (paddle.device.cuda.device_count() > 0)
            except Exception:
                pass

            from paddleocr import PaddleOCR
            is_paddleocr_3x = hasattr(PaddleOCR, "_paddlex_pipeline_name")

            # Map to PaddleOCR language codes
            norm = self.normalize_lang(self.lang)
            if norm == "en":
                paddle_lang = "en"
            elif norm == "ko":
                paddle_lang = "korean"
            elif norm == "chs":
                paddle_lang = "ch"
            elif norm == "cht":
                paddle_lang = "chinese_cht"
            else:
                paddle_lang = "japan"

            if is_paddleocr_3x:
                # PaddleOCR 3.x / PaddleX pipeline
                can_use_gpu = bool(self.use_gpu and has_paddle_cuda)
                if self.use_gpu and not has_paddle_cuda:
                    print("[*] PaddlePaddle CUDA not available in current environment. Using CPU mode.")
                    self.use_gpu = False

                device_str = "gpu" if can_use_gpu else "cpu"
                req_ver = self.paddle_ocr_version if self.paddle_ocr_version in ("PP-OCRv5", "PP-OCRv3") else "PP-OCRv5"
                print(f"[*] Initializing PaddleOCR 3.x (lang={paddle_lang}, device={device_str}, model={req_ver})...")

                kwargs = {
                    "lang": paddle_lang,
                    "ocr_version": req_ver,
                    "device": device_str,
                    "cpu_threads": 1,
                    "use_textline_orientation": True,
                    "enable_mkldnn": False,
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                }

                try:
                    self._paddle_ocr = PaddleOCR(**kwargs)
                except Exception as e:
                    if req_ver != "PP-OCRv3":
                        print(f"[!] Warning: PaddleOCR {req_ver} init failed: {e}. Retrying PP-OCRv3...")
                        kwargs["ocr_version"] = "PP-OCRv3"
                        try:
                            self._paddle_ocr = PaddleOCR(**kwargs)
                            return
                        except Exception as e_v3:
                            e = e_v3
                    if device_str == "gpu":
                        print(f"[!] Warning: PaddleOCR GPU init failed: {e}. Retrying CPU mode...")
                        self.use_gpu = False
                        kwargs["device"] = "cpu"
                        kwargs.pop("ocr_version", None)
                        self._paddle_ocr = PaddleOCR(**kwargs)
                    else:
                        raise
            else:
                # PaddleOCR 2.x legacy or unit test mock
                use_gpu_flag = bool(self.use_gpu)
                device_str = "gpu" if use_gpu_flag else "cpu"
                print(f"[*] Initializing PaddleOCR (lang={paddle_lang}, device={device_str}, use_gpu={use_gpu_flag})...")
                try:
                    self._paddle_ocr = PaddleOCR(
                        lang=paddle_lang,
                        device=device_str,
                        use_gpu=use_gpu_flag,
                        use_textline_orientation=True
                    )
                except Exception as e:
                    print(f"[!] Warning: PaddleOCR init with use_gpu={use_gpu_flag} failed: {e}. Retrying CPU mode...")
                    self.use_gpu = False
                    try:
                        self._paddle_ocr = PaddleOCR(
                            lang=paddle_lang,
                            device="cpu",
                            use_gpu=False,
                            use_textline_orientation=True
                        )
                    except Exception as e2:
                        print(f"[!] Warning: PaddleOCR CPU init failed: {e2}. Fallback to generic init...")
                        self._paddle_ocr = PaddleOCR(lang=paddle_lang)

    _GLOBAL_EASYOCR_CACHE: Dict[str, Any] = {}

    def _init_easyocr(self, is_english: bool = False, lang: Optional[str] = None):
        raw_norm = "en" if is_english else self.normalize_lang(lang or self.lang)
        target_norm = "ja" if raw_norm in ("ja", "auto") else raw_norm
        cache_key = f"{target_norm}_{self.use_gpu}"
        if target_norm == "en":
            if getattr(self, "_easyocr_en_reader", None) is not None:
                return
            if getattr(self, "_easyocr_reader", None) is not None and not self._easyocr_readers:
                self._easyocr_en_reader = self._easyocr_reader
                self._easyocr_readers["en"] = self._easyocr_reader
                return
            if cache_key in OCREngine._GLOBAL_EASYOCR_CACHE:
                self._easyocr_en_reader = OCREngine._GLOBAL_EASYOCR_CACHE[cache_key]
            else:
                import easyocr
                print(f"[*] Initializing EasyOCR for English (langs=['en'], gpu={self.use_gpu})...")
                self._easyocr_en_reader = easyocr.Reader(['en'], gpu=self.use_gpu)
                OCREngine._GLOBAL_EASYOCR_CACHE[cache_key] = self._easyocr_en_reader
            self._owned_easyocr_ids.add(id(self._easyocr_en_reader))
            self._easyocr_readers["en"] = self._easyocr_en_reader
            if self._easyocr_reader is None:
                self._easyocr_reader = self._easyocr_en_reader
        else:
            if target_norm in self._easyocr_readers:
                return
            if getattr(self, "_easyocr_reader", None) is not None and not self._easyocr_readers:
                self._easyocr_readers[target_norm] = self._easyocr_reader
                return
            if cache_key in OCREngine._GLOBAL_EASYOCR_CACHE:
                reader = OCREngine._GLOBAL_EASYOCR_CACHE[cache_key]
            else:
                import easyocr
                if target_norm == "ko":
                    langs = ['ko', 'en']
                elif target_norm == "cht":
                    langs = ['ch_tra', 'en']
                elif target_norm == "chs":
                    langs = ['ch_sim', 'en']
                else:
                    langs = ['ja', 'en']
                if len(OCREngine._GLOBAL_EASYOCR_CACHE) >= 2:
                    oldest_key = next(iter(OCREngine._GLOBAL_EASYOCR_CACHE))
                    OCREngine._GLOBAL_EASYOCR_CACHE.pop(oldest_key, None)
                    try:
                        from app.core.hardware import cleanup_gpu_memory
                        cleanup_gpu_memory(trim_ram=False)
                    except Exception:
                        pass
                print(f"[*] Initializing EasyOCR for {target_norm} (langs={langs}, gpu={self.use_gpu})...")
                reader = easyocr.Reader(langs, gpu=self.use_gpu)
                OCREngine._GLOBAL_EASYOCR_CACHE[cache_key] = reader
            self._owned_easyocr_ids.add(id(reader))
            self._easyocr_readers[target_norm] = reader
            if self._easyocr_reader is None or target_norm in ("ja", "auto"):
                self._easyocr_reader = reader

    def _get_easyocr_reader(self, is_english: bool = False, lang: Optional[str] = None):
        raw_norm = "en" if is_english else self.normalize_lang(lang or self.lang)
        target_norm = "ja" if raw_norm in ("ja", "auto") else raw_norm
        if target_norm == "en":
            if getattr(self, "_easyocr_en_reader", None) is not None:
                return self._easyocr_en_reader
            if getattr(self, "_easyocr_reader", None) is not None and not self._easyocr_readers:
                # If unit tests mocked _easyocr_reader but not _easyocr_en_reader
                return self._easyocr_reader
            self._init_easyocr(is_english=True)
            return self._easyocr_en_reader
        else:
            if target_norm in self._easyocr_readers:
                return self._easyocr_readers[target_norm]
            if getattr(self, "_easyocr_reader", None) is not None and (target_norm in ("ja", "auto") or not self._easyocr_readers):
                return self._easyocr_reader
            self._init_easyocr(is_english=False, lang=target_norm)
            return self._easyocr_readers.get(target_norm, self._easyocr_reader)

    def _has_mock_easyocr(self) -> bool:
        """Detects externally injected EasyOCR mock readers (preserves unit test mocks)."""
        candidates = [getattr(self, "_easyocr_reader", None), getattr(self, "_easyocr_en_reader", None)]
        candidates.extend(getattr(self, "_easyocr_readers", {}).values())
        owned = getattr(self, "_owned_easyocr_ids", set())
        return any(r is not None and id(r) not in owned for r in candidates)

    def _get_transformer_rec(self, model_key: str):
        if model_key in self._transformer_recognizers:
            return self._transformer_recognizers[model_key]
        from app.core.ocr.transformers_rec_wrapper import get_transformers_ocr
        rec = get_transformers_ocr(model_key, use_gpu=self.use_gpu)
        self._transformer_recognizers[model_key] = rec
        return rec

    def _get_recognizer_choice(self, norm_lang: str) -> str:
        rec_mode = getattr(self, "rec_mode", "smart")
        if rec_mode == "easyocr":
            return "easyocr"
        if rec_mode == "paddle_v5":
            return {"en": "ppocr_v6", "ko": "korean_ppocr_v5"}.get(norm_lang, "ppocr_v5_server")
        return {
            "en": getattr(self, "en_recognizer", "ppocr_v6"),
            "chs": getattr(self, "zh_recognizer", "ppocr_v5_server"),
            "cht": getattr(self, "zh_recognizer", "ppocr_v5_server"),
            "ko": "korean_ppocr_v5",
            "ja": getattr(self, "ja_recognizer", "manga_ocr"),
        }.get(norm_lang, "manga_ocr")

    def _maybe_apply_vlm_fallback(self, crop_bgr: np.ndarray, text: str, conf: float, norm_lang: str) -> Tuple[str, float]:
        if not getattr(self, "vlm_fallback", False) or crop_bgr is None or crop_bgr.size == 0:
            return text, conf
        if text and conf >= getattr(self, "vlm_conf_threshold", 0.72):
            return text, conf
        llm_cfg = getattr(self, "vlm_llm_config", None)
        if llm_cfg is None:
            try:
                from app.core.config import AppConfig
                llm_cfg = AppConfig.load("desktop_config.json").llm
                self.vlm_llm_config = llm_cfg
            except Exception:
                return text, conf
        try:
            from app.core.ocr.vlm_ocr import recognize_crop_with_vlm
            vlm_txt, vlm_conf = recognize_crop_with_vlm(crop_bgr, llm_cfg, source_lang=norm_lang)
            if vlm_txt:
                return vlm_txt, max(conf, vlm_conf)
        except Exception:
            pass
        return text, conf

    def _recognize_region(
        self,
        image: np.ndarray,
        norm_lang: str,
        box: Optional[Dict[str, Any]] = None,
        angle: float = 0.0,
    ) -> Tuple[str, float]:
        """Unified recognition helper for a box (with CTD lines) or standalone crop."""
        if image is None or image.size == 0:
            return "", 0.0

        h_img, w_img = image.shape[:2]
        if box is not None:
            bx1 = max(0, min(box["xmin"], w_img - 1))
            by1 = max(0, min(box["ymin"], h_img - 1))
            bx2 = max(bx1 + 1, min(box["xmax"], w_img))
            by2 = max(by1 + 1, min(box["ymax"], h_img))
            crop = image[by1:by2, bx1:bx2]
            if crop.size == 0:
                return "", 0.0
            eff_angle = float(box.get("angle", angle) or 0.0)
            masked_crop = mask_crop_with_lines(crop, box, bx1, by1) if (norm_lang != "en" or abs(eff_angle) >= 8.0) else crop
        else:
            crop = image
            masked_crop = image
            eff_angle = float(angle or 0.0)

        from app.core.ocr.transformers_rec_wrapper import TRANSFORMER_OCR_MODELS
        choice = self._get_recognizer_choice(norm_lang)
        txt, conf = "", 0.0
        self._last_sec_used_cjk_transformer = False

        use_transformer = (
            choice in TRANSFORMER_OCR_MODELS
            and (choice in self._transformer_recognizers or not self._has_mock_easyocr())
        )
        transformer_ok = False
        if use_transformer:
            try:
                rec = self._get_transformer_rec(choice)
                if box is not None and box.get("lines"):
                    txt, conf = rec.recognize_box(image, box=box)
                else:
                    txt, conf = rec.recognize_box(masked_crop, box=None)
                if norm_lang == "en" and txt:
                    txt = clean_ocr_syntax(txt)
                transformer_ok = True
            except Exception as e:
                print(f"[!] Transformer OCR ({choice}) fallback to EasyOCR: {e}")
                txt, conf = "", 0.0

        self._last_sec_used_cjk_transformer = bool(
            transformer_ok and choice in ("ppocr_v6", "ppocr_v5_server")
        )

        if not transformer_ok:
            if box is None and self.engine_type in ("paddle", "paddle_manga") and norm_lang in ("chs", "cht"):
                try:
                    self._init_paddle()
                    res = self._paddle_ocr.ocr(masked_crop)
                    p_texts, p_confs = [], []
                    if res and len(res) > 0 and res[0]:
                        if isinstance(res[0], dict):
                            p_texts = res[0].get("rec_texts", [])
                            p_confs = res[0].get("rec_scores", [])
                        elif isinstance(res[0], list):
                            for line in res[0]:
                                p_texts.append(line[1][0])
                                p_confs.append(float(line[1][1]))
                    if p_texts:
                        txt = "\n".join(p_texts).strip()
                        conf = (sum(p_confs) / len(p_confs)) if p_confs else 0.8
                except Exception:
                    pass
            if not txt:
                txt, conf = self._read_block_easyocr(
                    masked_crop,
                    angle=eff_angle,
                    is_english=(norm_lang == "en"),
                    lang=norm_lang,
                )

        return self._maybe_apply_vlm_fallback(crop, txt, conf, norm_lang)

    def _probe_korean_boxes(
        self,
        image: np.ndarray,
        targets: Sequence[Optional[Dict[str, Any]]],
        min_conf: float = 0.35,
    ) -> Tuple[List[str], float]:
        """Lightweight Korean probe via korean_ppocr_v5 when En/CJK probe has no clear non-Hangul script."""
        try:
            ko_rec = self._get_transformer_rec("korean_ppocr_v5")
        except Exception:
            return [], 0.0

        texts: List[str] = []
        max_conf = 0.0
        for box in targets:
            try:
                t_ko, c_ko = ko_rec.recognize_box(image, box=box)
                if t_ko and c_ko >= min_conf:
                    texts.append(t_ko)
                    max_conf = max(max_conf, float(c_ko))
            except Exception:
                continue
        return texts, max_conf

    def detect_page_language(
        self,
        image: np.ndarray,
        candidate_boxes: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[bool, str]:
        """
        Detects the primary language of a page in auto mode ('en', 'ko', 'chs', 'ja'):
        1. If self.is_manual or self.lang explicitly specifies English or another language:
           Strictly respects user configuration!
        2. In auto mode: runs fast sampling on candidate boxes (or whole page) and classifies script.
        3. Returns (is_english, detected_lang).
        """
        norm_lang = self.normalize_lang(self.lang)
        if norm_lang == "en":
            return True, "en"
        if getattr(self, "is_manual", False):
            # Explicit non-English language requested by user; do NOT override!
            return False, norm_lang

        box_texts = [str(b.get("text", "")).strip() for b in (candidate_boxes or []) if str(b.get("text", "")).strip()]
        if box_texts:
            has_strong_non_latin = any(
                (hg >= 2 and lat == 0) or ((kn + hz) >= 3 and lat == 0)
                for hg, kn, hz, lat in (_count_scripts(t) for t in box_texts)
            )
            if has_strong_non_latin:
                return _classify_script_language(box_texts, default_lang="ja")

        sampled_texts: List[str] = []

        if candidate_boxes and not self._has_mock_easyocr() and self.rec_mode != "easyocr":
            try:
                en_choice = getattr(self, "en_recognizer", "ppocr_v6")
                probe_key = en_choice if en_choice in ("svtrv2", "ppocr_v6", "ppocr_v5_server") else "ppocr_v6"
                probe_rec = self._get_transformer_rec(probe_key)
                sorted_probe = sorted(
                    candidate_boxes,
                    key=lambda b: (b.get("xmax", 0) - b.get("xmin", 0)) * (b.get("ymax", 0) - b.get("ymin", 0)),
                    reverse=True
                )
                probe_targets = [
                    b for b in sorted_probe[:4]
                    if ((b.get("xmax", 0) - b.get("xmin", 0)) >= 25 and (b.get("ymax", 0) - b.get("ymin", 0)) >= 10)
                    or ((b.get("xmax", 0) - b.get("xmin", 0)) >= 10 and (b.get("ymax", 0) - b.get("ymin", 0)) >= 25)
                ]
                probe_max_conf = 0.0
                for b in probe_targets:
                    t_probe, c_probe = probe_rec.recognize_box(image, box=b)
                    if t_probe and c_probe >= 0.25:
                        sampled_texts.append(t_probe)
                        probe_max_conf = max(probe_max_conf, float(c_probe))

                # PP-OCRv6 / PP-OCRv5_server lack Hangul glyphs; probe Korean only when primary output is weak/ambiguous.
                if probe_targets:
                    _, p_kn, p_hz, _ = _count_scripts(" ".join(sampled_texts))
                    p_en_words = re.findall(r'[a-zA-Z]{2,}', " ".join(sampled_texts))
                    has_clear_primary = (
                        p_kn >= 2
                        or (p_hz >= 4 and probe_max_conf >= 0.55)
                        or (sum(len(w) for w in p_en_words) >= 8 and len(set(w.lower() for w in p_en_words)) >= 2)
                    )
                    if not has_clear_primary:
                        ko_texts, ko_max_conf = self._probe_korean_boxes(image, probe_targets[:2], min_conf=0.35)
                        ko_hg, _, _, _ = _count_scripts(" ".join(ko_texts))
                        if ko_hg >= 2 and ko_max_conf >= max(0.45, probe_max_conf):
                            sampled_texts = ko_texts + sampled_texts
            except Exception:
                sampled_texts = []

        if not sampled_texts:
            reader = self._get_easyocr_reader(is_english=False)

            if candidate_boxes:
                sorted_boxes = sorted(
                    candidate_boxes,
                    key=lambda b: (b.get("xmax", 0) - b.get("xmin", 0)) * (b.get("ymax", 0) - b.get("ymin", 0)),
                    reverse=True
                )
                for b in sorted_boxes[:4]:
                    w_b = b.get("xmax", 0) - b.get("xmin", 0)
                    h_b = b.get("ymax", 0) - b.get("ymin", 0)
                    if (w_b >= 25 and h_b >= 10) or (w_b >= 10 and h_b >= 25):
                        bx1 = max(0, min(b["xmin"], image.shape[1] - 1))
                        by1 = max(0, min(b["ymin"], image.shape[0] - 1))
                        bx2 = max(bx1 + 1, min(b["xmax"], image.shape[1]))
                        by2 = max(by1 + 1, min(b["ymax"], image.shape[0]))
                        crop = image[by1:by2, bx1:bx2]
                        if crop.size > 0:
                            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                            res = reader.readtext(rgb)
                            crop_has_conf_cjk = False
                            crop_lat_chars = 0
                            for r in res:
                                if len(r) > 1 and str(r[1]).strip():
                                    txt_r = str(r[1]).strip()
                                    conf_r = float(r[2]) if len(r) > 2 else 1.0
                                    hg_r, kn_r, hz_r, lat_r = _count_scripts(txt_r)
                                    cjk_r = kn_r + hz_r + hg_r
                                    if cjk_r > 0 and cjk_r >= lat_r and conf_r < 0.25:
                                        continue
                                    if cjk_r >= 2 and conf_r >= 0.25 and lat_r <= cjk_r:
                                        crop_has_conf_cjk = True
                                    crop_lat_chars += lat_r
                                    sampled_texts.append(txt_r)

                            if not crop_has_conf_cjk and crop_lat_chars < 20:
                                en_reader = self._get_easyocr_reader(is_english=True)
                                if en_reader is not None and en_reader is not reader:
                                    rgb_en = rgb
                                    ch_r, cw_r = rgb.shape[:2]
                                    if ch_r < 320 and cw_r < 600:
                                        rgb_en = cv2.resize(rgb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
                                    for r_en in en_reader.readtext(rgb_en):
                                        if len(r_en) > 1 and str(r_en[1]).strip():
                                            txt_en = str(r_en[1]).strip()
                                            lat_en = sum(1 for c in txt_en if ('a' <= c <= 'z' or 'A' <= c <= 'Z'))
                                            if lat_en >= 2:
                                                sampled_texts.append(txt_en)

            if not sampled_texts and image is not None and image.size > 0:
                h, w = image.shape[:2]
                scale = 1024.0 / max(h, w) if max(h, w) > 1024 else 1.0
                small_img = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image
                rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
                res = reader.readtext(rgb)
                for r in res:
                    if len(r) > 1 and str(r[1]).strip():
                        sampled_texts.append(str(r[1]).strip())

        return _classify_script_language(sampled_texts + box_texts, default_lang="ja")

    def _read_block_easyocr(self, crop: np.ndarray, angle: float = 0.0, is_english: bool = True, lang: Optional[str] = None) -> Tuple[str, float]:
        """
        Reads text in a cropped dialogue or narration box:
        - If slanted (abs(angle) >= 2.5), affine rotates crop upright before recognition.
        - Sorts all detected fragments in 2D reading order (top-to-bottom, left-to-right).
        - Cleans up trailing colons or broken words.
        """
        if crop is None or crop.size == 0:
            return "", 0.0

        reader = self._get_easyocr_reader(is_english=is_english, lang=lang)

        from contextlib import nullcontext
        grad_ctx = torch.no_grad() if (torch is not None and hasattr(torch, "no_grad")) else nullcontext()
        if abs(angle) >= 2.5:
            crop_upright, _ = rotate_crop_upright(crop, angle)
            rgb_upright = cv2.cvtColor(crop_upright, cv2.COLOR_BGR2RGB)
            with grad_ctx:
                res_upright = reader.readtext(rgb_upright)
            del rgb_upright, crop_upright
            text_up, conf_up = sort_easyocr_fragments_2d(res_upright)

            rgb_raw = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            with grad_ctx:
                res_raw = reader.readtext(rgb_raw)
            del rgb_raw
            text_raw, conf_raw = sort_easyocr_fragments_2d(res_raw)

            if len(text_up.strip()) >= len(text_raw.strip()) and conf_up >= 0.25:
                text, conf = text_up, conf_up
            elif len(text_raw.strip()) > 0:
                text, conf = text_raw, conf_raw
            else:
                text, conf = text_up, conf_up
        else:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            with grad_ctx:
                res = reader.readtext(rgb)
            del rgb
            text, conf = sort_easyocr_fragments_2d(res)

        text = clean_ocr_syntax(text)
        return text, conf

    def recognize_crop(self, crop: np.ndarray, angle: float = 0.0, lang: Optional[str] = None) -> Tuple[str, float]:
        """
        Directly recognizes text in an image crop according to the configured or specified language.
        Strictly honors the user's manual language setting without unwanted arbitration.
        """
        if crop is None or crop.size == 0:
            return "", 0.0

        norm_lang = self.normalize_lang(lang or self.lang)

        if norm_lang in ("en", "ko", "chs", "cht"):
            return self._recognize_region(crop, norm_lang=norm_lang, box=None, angle=angle)
        elif norm_lang == "ja":
            if self._get_recognizer_choice("ja") != "manga_ocr":
                return self._recognize_region(crop, norm_lang="ja", box=None, angle=angle)
            try:
                if self._manga_ocr is None:
                    from app.core.ocr.manga_ocr_wrapper import get_manga_ocr
                    self._manga_ocr = get_manga_ocr(force_cpu=not self.use_gpu)
                txt = self._manga_ocr.recognize_crop(crop, angle=angle)
                conf = 0.95 if txt else 0.0
                return self._maybe_apply_vlm_fallback(crop, txt, conf, "ja")
            except Exception:
                return self._read_block_easyocr(crop, angle=angle, is_english=False, lang="ja")
        else:
            # Auto mode: route across English, Chinese, Korean, and Japanese
            txt_en, conf_en = self._recognize_region(crop, norm_lang="en", box=None, angle=angle)
            hg_cnt, kn_cnt, hz_cnt, latin_cnt = _count_scripts(txt_en)
            cjk_cnt = kn_cnt + hz_cnt
            if latin_cnt >= 4 and conf_en >= 0.35 and cjk_cnt <= 2 and hg_cnt == 0:
                return txt_en, conf_en
            if hz_cnt >= 2 and kn_cnt == 0 and hg_cnt == 0 and conf_en >= 0.45:
                if self._get_recognizer_choice("chs") != self._get_recognizer_choice("en"):
                    txt_zh, conf_zh = self._recognize_region(crop, norm_lang="chs", box=None, angle=angle)
                    if txt_zh and conf_zh >= 0.35:
                        return txt_zh, conf_zh
                return self._maybe_apply_vlm_fallback(crop, txt_en, conf_en, "chs")
            if kn_cnt == 0 and hz_cnt < 2 and latin_cnt < 4 and conf_en < 0.45 and not self._has_mock_easyocr():
                ko_texts, ko_conf = self._probe_korean_boxes(crop, [None], min_conf=0.60)
                if ko_texts and _count_scripts(ko_texts[0])[0] >= 2:
                    return self._maybe_apply_vlm_fallback(crop, ko_texts[0], ko_conf, "ko")
            try:
                if self._manga_ocr is None:
                    from app.core.ocr.manga_ocr_wrapper import get_manga_ocr
                    self._manga_ocr = get_manga_ocr(force_cpu=not self.use_gpu)
                txt_ja = self._manga_ocr.recognize_crop(crop, angle=angle)
                if self.enable_ensemble_recognition and txt_en:
                    txt_res, conf_res = ensemble_recognize_text(txt_ja, 0.95, txt_en, conf_en, target_lang="japan")
                    return self._maybe_apply_vlm_fallback(crop, txt_res, conf_res, "auto")
                return self._maybe_apply_vlm_fallback(crop, txt_ja, 0.95 if txt_ja else 0.0, "auto")
            except Exception:
                return txt_en, conf_en

    def detect_and_recognize(self, image: np.ndarray, progress_callback=None, reading_direction: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Runs OCR on an OpenCV BGR image and returns a list of translation blocks.
        Each block: {
            "id": str,
            "original_text": str,
            "translated_text": str,
            "xmin": float (0-100),
            "ymin": float (0-100),
            "xmax": float (0-100),
            "ymax": float (0-100),
            "bg_color": str (#HEX),
            "text_color": str (#HEX),
            "type": "bubble" | "onomatopoeia"
        }
        """
        if image is None or image.size == 0:
            return []

        h_img, w_img = image.shape[:2]
        raw_boxes = []
        self.last_text_mask = None
        norm_lang = self.normalize_lang(self.lang)
        is_manual = getattr(self, "is_manual", False)
        is_pure_english = (norm_lang == "en")
        page_is_english = is_pure_english

        if progress_callback:
            progress_callback(10, "正在加载 OCR 识别引擎...")

        # 1. Run detection
        if self.engine_type in ("ctd", "pure_pytorch", "manga_ocr"):
            try:
                self._init_ctd()
                if progress_callback:
                    progress_callback(30, "正在使用 Comic-Text-Detector 提取漫画气泡 (纯 PyTorch)...")
                raw_boxes, ctd_mask = self._ctd_detector.detect(image)
                self.last_text_mask = ctd_mask
            except Exception as e_ctd:
                print(f"[-] Comic-Text-Detector 未能运行: {e_ctd}，自动回退到 EasyOCR...")
                raw_boxes = []

            # Dual-Model Detection Fusion (CTD + General detector)
            if self.enable_ensemble_detection:
                try:
                    self._init_easyocr(lang=norm_lang)
                    if progress_callback:
                        progress_callback(40, "正在运行辅助检测器进行双模型联合找框...")
                    rgb_full = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    reader = self._get_easyocr_reader(is_english=False, lang=norm_lang)
                    easy_results = reader.readtext(rgb_full) if reader else []
                    sec_boxes = []
                    for bbox, t_text, t_conf in easy_results:
                        if not str(t_text).strip() or t_conf < 0.2:
                            continue
                        pts = np.array(bbox, dtype=np.int32)
                        sec_boxes.append({
                            "xmin": int(np.min(pts[:, 0])),
                            "ymin": int(np.min(pts[:, 1])),
                            "xmax": int(np.max(pts[:, 0])),
                            "ymax": int(np.max(pts[:, 1])),
                            "text": str(t_text).strip(),
                            "conf": float(t_conf),
                            "polygon": pts.astype(int).tolist(),
                            "angle": calculate_polygon_angle(pts)
                        })
                    raw_boxes = fuse_detected_boxes(raw_boxes, sec_boxes)
                    if progress_callback:
                        progress_callback(48, f"双模型找框完成，融合候选框共 {len(raw_boxes)} 个")
                except Exception as e_ens_det:
                    print(f"[-] 双模型联合找框异常: {e_ens_det}，保持主模型检测结果")

            # If CTD produced candidate boxes, perform smart recognition
            if raw_boxes:
                if is_manual:
                    # Strictly follow user's manual source language setting
                    page_is_english = (norm_lang == "en")
                else:
                    page_is_english, detected_auto_lang = self.detect_page_language(image, raw_boxes)
                    if page_is_english:
                        norm_lang = "en"
                    else:
                        detected_norm = self.normalize_lang(detected_auto_lang)
                        norm_lang = detected_norm if detected_norm in ("ko", "chs", "cht", "ja") else "ja"

                effective_rec_lang = "en" if (page_is_english or norm_lang == "en") else norm_lang
                ja_uses_custom = (
                    effective_rec_lang not in ("en", "ko", "chs", "cht")
                    and self._get_recognizer_choice("ja") != "manga_ocr"
                )
                if effective_rec_lang in ("en", "ko", "chs", "cht") or ja_uses_custom:
                    if progress_callback:
                        msg_map = {
                            "en": "使用高精度英文 OCR 识别对话内容...",
                            "ko": "使用高精度韩语 OCR 识别漫画内容...",
                            "chs": "使用 PP-OCRv5 Server 识别简体中文漫画内容...",
                            "cht": "使用 PP-OCRv5 Server 识别繁体中文漫画内容...",
                            "ja": f"使用 {self._get_recognizer_choice('ja')} 识别日文漫画内容...",
                        }
                        progress_callback(55, msg_map.get(effective_rec_lang, "正在执行高精度文字识别..."))
                    for box in raw_boxes:
                        txt, conf = self._recognize_region(
                            image, norm_lang=effective_rec_lang, box=box, angle=box.get("angle", 0.0)
                        )
                        if txt:
                            box["text"] = txt
                            box["conf"] = conf
                else:
                    # Japanese (norm_lang == "ja" or auto fallback) -> Manga-OCR primary
                    if self._manga_ocr is None:
                        from app.core.ocr.manga_ocr_wrapper import get_manga_ocr
                        self._manga_ocr = get_manga_ocr(force_cpu=not self.use_gpu)

                    use_dual_engine = self.enable_ensemble_recognition
                    if progress_callback:
                        msg = "正在使用 Manga-OCR CPT-flex 与高精度辅助引擎协同识别..." if use_dual_engine else "正在使用 Manga-OCR CPT-flex 批量识别日文..."
                        progress_callback(55, msg)

                    from app.core.ocr.transformers_rec_wrapper import extract_line_crops_for_box, join_recognized_lines

                    crop_entries = []
                    for box in raw_boxes:
                        bx1 = max(0, min(box["xmin"], w_img - 1))
                        by1 = max(0, min(box["ymin"], h_img - 1))
                        bx2 = max(bx1 + 1, min(box["xmax"], w_img))
                        by2 = max(by1 + 1, min(box["ymax"], h_img))
                        crop = image[by1:by2, bx1:bx2]
                        angle = float(box.get("angle", 0.0) or 0.0)
                        line_strips: Optional[List[np.ndarray]] = None
                        if crop.size > 0 and abs(angle) >= 8.0:
                            box_lines = box.get("lines") or []
                            if box_lines:
                                vert_cnt = 0
                                valid_cnt = 0
                                for ln in box_lines:
                                    try:
                                        pts = np.asarray(ln, dtype=np.float32)
                                        if pts.ndim == 2 and len(pts) >= 4:
                                            valid_cnt += 1
                                            lw = float(pts[:, 0].max() - pts[:, 0].min())
                                            lh = float(pts[:, 1].max() - pts[:, 1].min())
                                            if lh > lw * 1.45:
                                                vert_cnt += 1
                                    except Exception:
                                        continue
                                if valid_cnt > 0 and vert_cnt <= len(box_lines) / 2.0:
                                    extracted = extract_line_crops_for_box(image, box=box)
                                    if extracted:
                                        line_strips = extracted
                            if not line_strips:
                                crop = mask_crop_with_lines(crop, box, bx1, by1)
                        crop_entries.append((box, crop, angle, bx1, by1, bx2, by2, line_strips))

                    if getattr(self._manga_ocr, "supports_batch_crops", False) is True:
                        flat_batch: List[Tuple[np.ndarray, float]] = []
                        slot_ranges: List[Tuple[int, int, bool]] = []
                        for _, crop, angle, _, _, _, _, line_strips in crop_entries:
                            start = len(flat_batch)
                            if line_strips:
                                flat_batch.extend((s, 0.0) for s in line_strips)
                                slot_ranges.append((start, len(flat_batch), True))
                            else:
                                flat_batch.append((crop, angle))
                                slot_ranges.append((start, len(flat_batch), False))
                        flat_texts = self._manga_ocr.recognize_crops(flat_batch)
                        pri_texts = [
                            join_recognized_lines(flat_texts[start:end]) if is_multi else flat_texts[start]
                            for start, end, is_multi in slot_ranges
                        ]
                    else:
                        pri_texts = [
                            join_recognized_lines([self._manga_ocr.recognize_crop(s, angle=0.0) for s in line_strips])
                            if line_strips
                            else self._manga_ocr.recognize_crop(c, angle=ang)
                            for _, c, ang, _, _, _, _, line_strips in crop_entries
                        ]

                    for (box, crop, angle, bx1, by1, bx2, by2, _), txt_pri in zip(crop_entries, pri_texts):
                        conf_pri = max(float(box.get("conf", 0.8)), 0.95) if txt_pri else 0.0

                        # Check if box needs dual-engine collaboration (English titles/stats or hallucination)
                        cjk_in_pri = sum(1 for c in txt_pri if ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff'))
                        latin_in_pri = sum(1 for c in txt_pri if ('a' <= c <= 'z' or 'A' <= c <= 'Z' or '\uff21' <= c <= '\uff3a' or '\uff41' <= c <= '\uff5a'))
                        is_repetitive = len(txt_pri) >= 15 and len(set(txt_pri)) <= 3
                        box_w_px = bx2 - bx1
                        box_h_px = max(1, by2 - by1)
                        box_ar = box_w_px / float(box_h_px)
                        is_wide_banner = (box_ar >= 2.5 and box_w_px >= 60)
                        standard_need_sec = (
                            use_dual_engine
                            or cjk_in_pri == 0
                            or latin_in_pri >= 2
                            or is_repetitive
                            or is_wide_banner
                        )
                        has_null_prior = any(p in txt_pri for p in _CPT_FLEX_NULL_PRIORS)
                        is_small_or_nonwhite = (
                            (box_w_px * box_h_px) < 12000
                            or min(box_w_px, box_h_px) < 90
                            or (crop.size > 0 and float(np.median(crop)) < 235.0)
                        )
                        is_suspicious_long = len(txt_pri.strip()) >= 10 and is_small_or_nonwhite
                        only_suspicious_long = is_suspicious_long and not standard_need_sec and not has_null_prior
                        can_run_cjk_transformer = (
                            not self._has_mock_easyocr()
                            and self.rec_mode != "easyocr"
                            and self._get_recognizer_choice("en") in ("ppocr_v6", "ppocr_v5_server")
                        )
                        need_sec = (
                            standard_need_sec
                            or has_null_prior
                            or (is_suspicious_long and can_run_cjk_transformer)
                        )

                        final_t, final_c = txt_pri, conf_pri
                        if need_sec and crop.size > 0:
                            txt_sec = box.get("sec_text", "")
                            conf_sec = float(box.get("sec_conf", 0.0))
                            sec_checked = bool(txt_sec)
                            sec_used_cjk_transformer = False
                            if not txt_sec or box.get("_sec_multi") or (by2 - by1) >= 34:
                                try:
                                    self._last_sec_used_cjk_transformer = False
                                    if not self._has_mock_easyocr() and self.rec_mode != "easyocr":
                                        fresh_sec, fresh_conf = self._recognize_region(
                                            image, norm_lang="en", box=box, angle=angle
                                        )
                                        sec_used_cjk_transformer = bool(
                                            getattr(self, "_last_sec_used_cjk_transformer", False)
                                        )
                                    else:
                                        fresh_sec, fresh_conf = self._read_block_easyocr(crop, angle=angle, is_english=True)
                                    sec_checked = True
                                    if fresh_sec and len(fresh_sec) >= len(txt_sec):
                                        txt_sec, conf_sec = fresh_sec, fresh_conf
                                except Exception:
                                    if not txt_sec:
                                        txt_sec, conf_sec = "", 0.0

                            if sec_checked:
                                txt_pri_eff = txt_pri
                                conf_pri_eff = conf_pri
                                sec_non_ws = re.sub(r"\s+", "", txt_sec)

                                if has_null_prior:
                                    kept_lines = [
                                        ln for ln in txt_pri.splitlines()
                                        if not any(p in ln for p in _CPT_FLEX_NULL_PRIORS)
                                    ]
                                    cleaned_pri = "\n".join(kept_lines).strip()
                                    cleaned_non_ws = re.sub(r"\s+", "", cleaned_pri)
                                    if not cleaned_pri or len(cleaned_non_ws) <= 1:
                                        txt_pri_eff = ""
                                        conf_pri_eff = 0.0
                                    else:
                                        txt_pri_eff = cleaned_pri

                                if has_null_prior and not txt_pri_eff:
                                    if len(sec_non_ws) >= 3 and conf_sec >= 0.50:
                                        final_t, final_c = ensemble_recognize_text(
                                            "", 0.0, txt_sec, conf_sec, target_lang=self.lang
                                        )
                                    else:
                                        final_t, final_c = "", 0.0
                                elif (
                                    sec_used_cjk_transformer
                                    and len(re.sub(r"\s+", "", txt_pri_eff)) >= 10
                                    and len(sec_non_ws) <= 2
                                    and (conf_sec < 0.75 or not any(ch in txt_pri_eff for ch in sec_non_ws))
                                ):
                                    final_t, final_c = "", 0.0
                                elif not txt_sec and box_ar >= 8.0 and box_h_px <= 36 and box_w_px >= 200:
                                    # Ultra-flat wide decorative strip (ar>=8, h<=36, w>=200) where horizontal
                                    # secondary OCR detects zero characters -> discard CPT-flex blank-strip prior hallucination.
                                    final_t, final_c = "", 0.0
                                elif only_suspicious_long:
                                    final_t, final_c = txt_pri_eff, conf_pri_eff
                                else:
                                    final_t, final_c = ensemble_recognize_text(
                                        txt_pri_eff, conf_pri_eff, txt_sec, conf_sec, target_lang=self.lang
                                    )
                            elif not only_suspicious_long:
                                final_t, final_c = ensemble_recognize_text(
                                    txt_pri, conf_pri, txt_sec, conf_sec, target_lang=self.lang
                                )

                        final_t, final_c = self._maybe_apply_vlm_fallback(crop, final_t, final_c, "ja")
                        box["text"] = final_t or ""
                        if final_t:
                            box["conf"] = final_c

                raw_boxes = [b for b in raw_boxes if b.get("text", "").strip()]
            else:
                # Fallback to EasyOCR
                try:
                    self._init_easyocr()
                    if progress_callback:
                        progress_callback(30, "正在使用 EasyOCR 回退分析图像文字...")
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    results = self._easyocr_reader.readtext(rgb)
                    for bbox, text, conf in results:
                        if not text.strip() or conf < 0.2:
                            continue
                        pts = np.array(bbox, dtype=np.int32)
                        xmin = int(np.min(pts[:, 0]))
                        ymin = int(np.min(pts[:, 1]))
                        xmax = int(np.max(pts[:, 0]))
                        ymax = int(np.max(pts[:, 1]))
                        raw_boxes.append({
                            "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                            "text": text.strip(), "conf": float(conf),
                            "polygon": pts.astype(int).tolist(),
                            "angle": calculate_polygon_angle(pts)
                        })
                except Exception as e_easy:
                    print(f"[-] EasyOCR 回退识别亦发生异常: {e_easy}")
        elif self.engine_type == "easyocr":
            try:
                self._init_easyocr()
                if progress_callback:
                    progress_callback(30, "正在使用 EasyOCR 分析图像文字...")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = self._easyocr_reader.readtext(rgb)
                for bbox, text, conf in results:
                    if not text.strip() or conf < 0.2:
                        continue
                    pts = np.array(bbox, dtype=np.int32)
                    xmin = int(np.min(pts[:, 0]))
                    ymin = int(np.min(pts[:, 1]))
                    xmax = int(np.max(pts[:, 0]))
                    ymax = int(np.max(pts[:, 1]))
                    raw_boxes.append({
                        "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                        "text": text.strip(), "conf": float(conf),
                        "polygon": pts.astype(int).tolist(),
                        "angle": calculate_polygon_angle(pts)
                    })
            except Exception as e:
                print(f"[-] EasyOCR error: {e}")
        else:
            # PaddleOCR default
            try:
                self._init_paddle()
                if progress_callback:
                    progress_callback(30, "正在使用 PaddleOCR 识别漫画对话...")
                
                # PaddleOCR inference
                results = self._paddle_ocr.ocr(image)
                if results and len(results) > 0 and results[0]:
                    if isinstance(results[0], dict):
                        # PaddleOCR 3.x (PaddleX pipeline) format
                        res_dict = results[0]
                        rec_texts = res_dict.get('rec_texts', [])
                        rec_scores = res_dict.get('rec_scores', [])
                        rec_polys = res_dict.get('rec_polys', [])
                        if (rec_polys is None or len(rec_polys) == 0) and 'dt_polys' in res_dict:
                            rec_polys = res_dict.get('dt_polys', [])

                        for i in range(len(rec_texts)):
                            text = str(rec_texts[i]).strip()
                            conf = float(rec_scores[i]) if i < len(rec_scores) else 1.0
                            if not text or conf < 0.25:
                                continue
                            poly = rec_polys[i] if (rec_polys is not None and i < len(rec_polys)) else None
                            if poly is not None and len(poly) >= 4:
                                pts = np.array(poly, dtype=np.int32)
                                xmin = int(np.min(pts[:, 0]))
                                ymin = int(np.min(pts[:, 1]))
                                xmax = int(np.max(pts[:, 0]))
                                ymax = int(np.max(pts[:, 1]))
                                raw_boxes.append({
                                    "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                                    "text": text, "conf": conf,
                                    "polygon": pts.astype(int).tolist(),
                                    "angle": calculate_polygon_angle(pts)
                                })
                            elif 'rec_boxes' in res_dict and i < len(res_dict['rec_boxes']):
                                box = res_dict['rec_boxes'][i]
                                bx1, by1, bx2, by2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                                raw_boxes.append({
                                    "xmin": bx1, "ymin": by1,
                                    "xmax": bx2, "ymax": by2,
                                    "text": text, "conf": conf,
                                    "polygon": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                                    "angle": 0.0
                                })
                    elif isinstance(results[0], list):
                        # PaddleOCR 2.x list format
                        for line in results[0]:
                            try:
                                pts = np.array(line[0], dtype=np.int32)
                                text_info = line[1]
                                text = text_info[0]
                                conf = float(text_info[1])
                                if not text.strip() or conf < 0.25:
                                    continue
                                xmin = int(np.min(pts[:, 0]))
                                ymin = int(np.min(pts[:, 1]))
                                xmax = int(np.max(pts[:, 0]))
                                ymax = int(np.max(pts[:, 1]))
                                raw_boxes.append({
                                    "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                                    "text": text.strip(), "conf": conf,
                                    "polygon": pts.astype(int).tolist(),
                                    "angle": calculate_polygon_angle(pts)
                                })
                            except Exception:
                                continue
            except Exception as e:
                print(f"[-] PaddleOCR 发生异常: {e}。正在自动无缝回退至 EasyOCR 引擎...")
                try:
                    self._init_easyocr()
                    if progress_callback:
                        progress_callback(40, "PaddleOCR 异常，已自动切换为 EasyOCR 识别...")
                    res = self._easyocr_reader.readtext(image)
                    for bbox, text, conf in res:
                        if not text.strip() or conf < 0.25:
                            continue
                        pts = np.array(bbox, dtype=np.int32)
                        xmin = int(np.min(pts[:, 0]))
                        ymin = int(np.min(pts[:, 1]))
                        xmax = int(np.max(pts[:, 0]))
                        ymax = int(np.max(pts[:, 1]))
                        raw_boxes.append({
                            "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                            "text": text.strip(), "conf": float(conf),
                            "polygon": pts.astype(int).tolist(),
                            "angle": calculate_polygon_angle(pts)
                        })
                except Exception as e_easy:
                    print(f"[-] EasyOCR 回退识别亦发生异常: {e_easy}")

        # Decoupled recognition / Recognition ensemble: Manga-OCR CPT-flex for Paddle Japanese text crops
        if norm_lang in ("ja", "auto") and not page_is_english and (self.engine_type == "paddle_manga" or (self.engine_type == "paddle" and self.enable_ensemble_recognition)):
            if self._manga_ocr is None:
                from app.core.ocr.manga_ocr_wrapper import get_manga_ocr
                self._manga_ocr = get_manga_ocr(force_cpu=not self.use_gpu)
            if progress_callback:
                progress_callback(55, "正在使用 Manga-OCR CPT-flex 批量识别日文...")
            crop_pairs = []
            for box in raw_boxes:
                bx1 = max(0, min(box["xmin"], w_img - 1))
                by1 = max(0, min(box["ymin"], h_img - 1))
                bx2 = max(bx1 + 1, min(box["xmax"], w_img))
                by2 = max(by1 + 1, min(box["ymax"], h_img))
                crop_pairs.append((image[by1:by2, bx1:bx2], float(box.get("angle", 0.0) or 0.0)))
            if getattr(self._manga_ocr, "supports_batch_crops", False) is True:
                texts = self._manga_ocr.recognize_crops(crop_pairs)
            else:
                texts = [self._manga_ocr.recognize_crop(c, angle=ang) for c, ang in crop_pairs]
            for box, txt in zip(raw_boxes, texts):
                if self.enable_ensemble_recognition:
                    paddle_txt = box.get("text", "")
                    paddle_conf = float(box.get("conf", 0.8))
                    final_t, final_c = ensemble_recognize_text(txt, 0.95, paddle_txt, paddle_conf, target_lang=self.lang)
                    if final_t:
                        box["text"] = final_t
                        box["conf"] = final_c
                else:
                    if txt:
                        box["text"] = txt
                        box["conf"] = max(float(box.get("conf", 0.8)), 0.95)

        # Filter spurious OCR boxes falling inside QR codes
        qr_regions = None
        try:
            from app.core.ocr.qr_filter import QRCodeFilter
            qr_filter = QRCodeFilter()
            qr_regions = qr_filter.detect_regions(image)
            if qr_regions:
                raw_boxes = qr_filter.filter_spurious_ocr_boxes(
                    raw_boxes, qr_regions, w_img=w_img, h_img=h_img, is_normalized=False
                )
        except Exception:
            qr_regions = None

        if progress_callback:
            progress_callback(70, "正在智能聚合气泡与段落排版...")

        # 2. Merge overlapping / closely adjacent text lines in speech bubbles
        merged_boxes = self._merge_adjacent_boxes(raw_boxes, w_img, h_img, image=image, qr_regions=qr_regions)

        # 3. Convert to TranslationBlock objects for high-precision sorting & coordinate normalization
        tb_blocks: List[TranslationBlock] = []
        for box in merged_boxes:
            xmin = max(0, min(box["xmin"], w_img - 1))
            ymin = max(0, min(box["ymin"], h_img - 1))
            xmax = max(0, min(box["xmax"], w_img))
            ymax = max(0, min(box["ymax"], h_img))
            if xmax <= xmin or ymax <= ymin:
                continue

            crop = image[ymin:ymax, xmin:xmax]
            bg_color = get_background_color_hex(crop)
            r_val = int(bg_color[1:3], 16) if len(bg_color) >= 7 else 255
            g_val = int(bg_color[3:5], 16) if len(bg_color) >= 7 else 255
            b_val = int(bg_color[5:7], 16) if len(bg_color) >= 7 else 255

            try:
                from app.core.inpaint.color_analyzer import analyze_text_color, extract_line_text_colors
                detected_text_color = analyze_text_color(crop, (b_val, g_val, r_val))
                detected_line_colors = extract_line_text_colors(crop, (b_val, g_val, r_val))
            except Exception:
                bg_lum = 0.299 * r_val + 0.587 * g_val + 0.114 * b_val
                detected_text_color = "#FFFFFF" if bg_lum < 128 else "#000000"
                detected_line_colors = [detected_text_color]

            # Determine type (bubble vs onomatopoeia) using text semantics + aspect ratio & background
            raw_box_text = str(box.get("text", "") or "")
            if page_is_english or norm_lang == "en":
                from app.core.pipeline.utils import sanitize_en_ocr_text
                raw_box_text = sanitize_en_ocr_text(raw_box_text)

            xmin_pct = round((xmin / w_img) * 100.0, 2)
            ymin_pct = round((ymin / h_img) * 100.0, 2)
            xmax_pct = round((xmax / w_img) * 100.0, 2)
            ymax_pct = round((ymax / h_img) * 100.0, 2)

            from app.core.pipeline.utils import classify_spurious_ocr_noise
            noise_action = classify_spurious_ocr_noise(
                raw_box_text, xmin_pct, ymin_pct, xmax_pct, ymax_pct, crop=crop
            )
            if noise_action == "drop":
                continue

            if noise_action == "onomatopoeia":
                detected_type = "onomatopoeia"
            else:
                detected_type = classify_ocr_block_type(
                    crop, raw_box_text, xmin, ymin, xmax, ymax
                )
            is_bubble = (detected_type == "bubble")

            orig_txt = raw_box_text
            has_kana = any('\u3040' <= c <= '\u30ff' for c in orig_txt)
            has_hangul = any('\uac00' <= c <= '\ud7af' for c in orig_txt)
            has_hanzi = any('\u4e00' <= c <= '\u9fff' for c in orig_txt)
            bw_px = max(1, xmax - xmin)
            bh_px = max(1, ymax - ymin)
            blk_lines = box.get("lines") or []
            v_lines = 0
            h_lines = 0
            for ln in blk_lines:
                try:
                    pts_l = np.asarray(ln, dtype=np.float32)
                    if len(pts_l) >= 3:
                        lw_l = float(np.max(pts_l[:, 0]) - np.min(pts_l[:, 0]))
                        lh_l = float(np.max(pts_l[:, 1]) - np.min(pts_l[:, 1]))
                        if lh_l >= lw_l * 1.25:
                            v_lines += 1
                        elif lw_l >= lh_l * 1.25:
                            h_lines += 1
                except Exception:
                    continue

            blk_direction = TextDirection.AUTO.value
            if page_is_english or norm_lang == "en" or (has_hangul and not has_kana):
                blk_direction = TextDirection.HORIZONTAL.value
            elif has_kana or (norm_lang == "ja" and has_hanzi):
                if (v_lines > h_lines) or (bh_px > bw_px * 1.15) or (
                    is_bubble and int(box.get("line_count", 1) or 1) >= 2 and bh_px >= bw_px * 0.85
                ):
                    blk_direction = TextDirection.VERTICAL.value
                elif bw_px > bh_px * 1.25 and h_lines >= v_lines:
                    blk_direction = TextDirection.HORIZONTAL.value

            from app.core.pipeline.utils import estimate_block_font_size_pct
            measured_font_pct = estimate_block_font_size_pct(
                xmin_pct,
                ymin_pct,
                xmax_pct,
                ymax_pct,
                text=raw_box_text,
                line_count=int(box.get("line_count", 1) or 1),
                direction=blk_direction,
                lines=blk_lines,
                img_w=w_img,
                img_h=h_img,
            )
            if self.max_font_size_pct > 0.0 and min(w_img, h_img) >= 400 and measured_font_pct >= self.max_font_size_pct:
                continue

            tb = TranslationBlock(
                id=str(uuid.uuid4())[:8],
                original_text=raw_box_text,
                translated_text="",
                xmin=xmin_pct,
                ymin=ymin_pct,
                xmax=xmax_pct,
                ymax=ymax_pct,
                polygon=box.get("polygon"),
                bg_color=bg_color,
                text_color=detected_text_color,
                line_colors=detected_line_colors,
                font_size_pct=measured_font_pct,
                type="bubble" if is_bubble else "onomatopoeia",
                direction=blk_direction,
                confidence=float(box.get("conf", 1.0)),
                line_count=int(box.get("line_count", 1)),
                angle=float(box.get("angle", 0.0) or 0.0)
            )
            tb_blocks.append(tb)

        if self.skip_in_scene_props and len(tb_blocks) >= 2:
            from app.core.pipeline.utils import detect_in_scene_prop_block_indices
            prop_indices = detect_in_scene_prop_block_indices(tb_blocks, img_w=w_img, img_h=h_img)
            if prop_indices:
                tb_blocks = [tb for idx, tb in enumerate(tb_blocks) if idx not in prop_indices]

        # 4. Resolve reading order mode based on language / comic format
        eff_direction = reading_direction or getattr(self, "reading_direction", None)
        has_cjk_boxes = any(
            any(('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff') for c in str(b.get("text", "")))
            for b in raw_boxes
        )
        if eff_direction:
            resolved_mode = eff_direction
        elif norm_lang == "en" or is_pure_english or (not has_cjk_boxes and any(w in str(self.lang).lower() for w in ["en", "eng", "english", "latin"])):
            resolved_mode = ReadingOrderMode.WESTERN_LTR.value
        elif norm_lang == "ko":
            resolved_mode = ReadingOrderMode.WEBTOON_TTB.value if (h_img / max(1, w_img)) >= 1.5 else ReadingOrderMode.WESTERN_LTR.value
        elif norm_lang in ("chs", "cht"):
            resolved_mode = ReadingOrderMode.WEBTOON_TTB.value if (h_img / max(1, w_img)) >= 1.8 else ReadingOrderMode.WESTERN_LTR.value
        elif (h_img / max(1, w_img)) >= 2.2:
            resolved_mode = ReadingOrderMode.WEBTOON_TTB.value
        else:
            resolved_mode = ReadingOrderMode.MANGA_RTL.value

        sorted_tb_blocks = sort_reading_order(tb_blocks, mode=resolved_mode)
        blocks = [b.to_dict() for b in sorted_tb_blocks]

        if progress_callback:
            progress_callback(95, f"OCR 识别完成，共提取 {len(blocks)} 个对话气泡")

        try:
            if self.use_gpu and torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        return blocks

    def _merge_adjacent_boxes(
        self,
        boxes: List[Dict[str, Any]],
        w_img: int,
        h_img: int,
        image: Optional[np.ndarray] = None,
        qr_regions: Optional[List[Any]] = None
    ) -> List[Dict[str, Any]]:
        return merge_adjacent_boxes(boxes, w_img, h_img, image=image, qr_regions=qr_regions)

    def _sort_manga_reading_order(self, boxes: List[Dict[str, Any]], w_img: int) -> List[Dict[str, Any]]:
        """
        Sorts boxes Right-to-Left and Top-to-Bottom using tier interval clustering.
        """
        if not boxes:
            return []
        w_val = max(1, int(w_img)) if w_img else 1000
        max_y = max(float(b.get("ymax", 0)) for b in boxes)
        h_val = max(w_val, int(max_y) + 10)
        dummy_blocks = [
            TranslationBlock.from_pixel_box(
                float(b.get("xmin", 0)),
                float(b.get("ymin", 0)),
                float(b.get("xmax", 0)),
                float(b.get("ymax", 0)),
                w_val,
                h_val,
                id=str(idx),
                original_text=b.get("text", "")
            )
            for idx, b in enumerate(boxes)
        ]
        sorted_dummy = sort_reading_order(dummy_blocks, mode=ReadingOrderMode.MANGA_RTL.value)
        order_map = {int(b.id): rank for rank, b in enumerate(sorted_dummy)}
        return sorted(boxes, key=lambda b: order_map.get(boxes.index(b), 0))
