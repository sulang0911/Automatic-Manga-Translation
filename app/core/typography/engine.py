"""
app/core/typography/engine.py
Unified TypographyEngine coordinating font auto-fitting, line breaking,
vertical RTL layout, and stroke rendering onto manga pages.
"""
import os
import sys
import re
import math
import hashlib
import logging
import threading
from typing import List, Dict, Any, Optional, Tuple, Callable
from collections import Counter
import numpy as np
import cv2
from PIL import Image, ImageFont, ImageDraw

from app.core.models import (
    TranslationBlock, StyleConfig, TextDirection, BlockType,
    TextColorMode, BgColorMode, StrokeMode, OnomatopoeiaMode
)
from app.core.typography.auto_fit import AutoFitEngine, LayoutResult, AutoFitResult
from app.core.typography.line_breaker import LineBreaker, TextWidthMeasurer
from app.core.typography.vertical_layout import VerticalLayoutEngine
from app.core.typography.stroke_renderer import (
    StrokeRenderer, StrokeStyle, DropShadowStyle
)
from app.core.inpaint.color_analyzer import (
    get_background_color_rgb,
    collapse_color_turns,
    _classify_color_family,
)

logger = logging.getLogger(__name__)

SPEAKER_LINE_RE = re.compile(
    r'^\s*[\(\[\{（【〔]([A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af_.\- ]{1,14})[\)\]\}）】〕]'
)
STAGE_DIRECTION_ONLY_RE = re.compile(
    r'^\s*[\(\[\{（【〔][^)\]\}）】〕]{1,24}[\)\]\}）】〕]\s*$'
)
SPEAKER_SPLIT_RE = re.compile(
    r'(?:^|(?<=[。！？!?.”"」』）】〕\s]))[ \t]*(?=[\(\[\{（【〔][^)\]\}）】〕\n]{1,14}[\)\]\}）】〕]\s*[“"「『（\(]?)'
)


def _extract_speaker_tag(line: str) -> Optional[str]:
    """Extracts normalized speaker name from a line starting with (Speaker) followed by dialogue."""
    if not line or STAGE_DIRECTION_ONLY_RE.match(line):
        return None
    m = SPEAKER_LINE_RE.match(line)
    if not m:
        return None
    return m.group(1).strip().lower()


def _is_stage_direction_para(line: str) -> bool:
    """Returns True if the paragraph is purely a parenthetical stage note like '(略显失望)' with no dialogue."""
    return bool(line and STAGE_DIRECTION_ONLY_RE.match(line.strip()))


def format_speaker_dialogue(text: str, original_text: str = "") -> Tuple[str, int]:
    """
    Detects multi-speaker dialogue lines (e.g. '(锡)「...」(俊)「...」' or '(Suk) "..." (Jun) "..."')
    and splits each speaker turn onto its own line with '\\n'.
    Returns (formatted_text, speaker_turn_count).
    """
    if not text:
        return text, 0

    norm = SPEAKER_SPLIT_RE.sub("\n", text.strip())
    lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    speaker_cnt = sum(1 for ln in lines if SPEAKER_LINE_RE.match(ln))
    if speaker_cnt >= 2:
        return "\n".join(lines), speaker_cnt

    if original_text:
        orig_norm = SPEAKER_SPLIT_RE.sub("\n", original_text.strip())
        orig_lines = [ln.strip() for ln in orig_norm.split("\n") if ln.strip()]
        orig_spk = sum(1 for ln in orig_lines if SPEAKER_LINE_RE.match(ln))
        t_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if orig_spk >= 2 and len(t_lines) >= 2:
            return "\n".join(t_lines), len(t_lines)

    return text, speaker_cnt


def compute_smart_line_spacing(
    lines_count: int,
    font_size: float,
    box_h: float,
    base_spacing: float = 1.30,
    auto_enabled: bool = True
) -> float:
    """
    Computes optimal line spacing multiplier:
    - When auto_enabled is False, returns base_spacing (default 1.30x).
    - When auto_enabled is True, dynamically adapts line spacing around base_spacing (1.30x)
      based on line count and box vertical headroom so multi-line paragraphs breathe naturally
      without overflowing tight bounding boxes.
    """
    if not auto_enabled:
        return float(base_spacing)
    if lines_count <= 1:
        return 1.15
    raw_text_h = max(1.0, lines_count * font_size)
    headroom_ratio = box_h / raw_text_h
    if lines_count == 2:
        return max(1.20, min(float(base_spacing), headroom_ratio * 0.96))
    elif lines_count == 3:
        return max(1.18, min(float(base_spacing), headroom_ratio * 0.95))
    else:
        return max(1.16, min(float(base_spacing), headroom_ratio * 0.94))


_TERMINAL_LINE_END_CHARS = set("。！？!?…—―─」』”’）)】》〕")
_METADATA_LINE_RE = re.compile(r'^\s*[※★☆●■◆・\-]|[:：]|——')


def _should_join_horizontal_cjk_lines(text: str) -> bool:
    """
    Returns True only when a horizontal CJK block's newlines appear to be artificial
    mid-sentence line wraps (no blank-line breaks, no sentence-ending punctuation,
    and no colophon/metadata separators like '：' or '——').
    """
    if "\n" not in text:
        return False
    if re.search(r'\n\s*\n', text):
        return False
    segs = [s.strip() for s in text.split("\n") if s.strip()]
    if len(segs) <= 1:
        return False
    for s in segs[:-1]:
        if s[-1] in _TERMINAL_LINE_END_CHARS:
            return False
    for s in segs:
        if _METADATA_LINE_RE.search(s):
            return False
    return True


def _strip_variation_selectors(text: str) -> str:
    return text.replace("\ufe0f", "").replace("\ufe0e", "") if text else ""


def _measure_font_advance(font: Any, text: str, font_size: float) -> float:
    """Measures true typographic advance width (preserving spaces/kerning)."""
    if not text:
        return 0.0
    try:
        return float(font.getlength(text))
    except Exception:
        try:
            bbox = font.getbbox(text)
            return float(bbox[2] - bbox[0])
        except Exception:
            w = 0.0
            for ch in text:
                if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', ch):
                    w += font_size * 1.0
                else:
                    w += font_size * 0.55
            return w


class PilTextMeasurer(TextWidthMeasurer):
    """Measures text width using PIL FreeType font instances with multi-font fallback awareness."""
    def __init__(
        self,
        font_loader: Callable[[float], ImageFont.FreeTypeFont],
        is_bold: bool = False,
        char_font_resolver: Optional[Callable[[str, float], Tuple[Any, bool]]] = None,
    ):
        self.font_loader = font_loader
        self.is_bold = is_bold
        self.char_font_resolver = char_font_resolver

    def measure_width(self, text: str, font_size: float) -> float:
        clean = _strip_variation_selectors(text)
        if not clean:
            return 0.0
        if self.char_font_resolver is not None:
            runs: List[Tuple[str, Any]] = []
            for ch in clean:
                ch_font, _ = self.char_font_resolver(ch, font_size)
                if runs and runs[-1][1] is ch_font:
                    runs[-1] = (runs[-1][0] + ch, ch_font)
                else:
                    runs.append((ch, ch_font))
            if len(runs) > 1:
                return sum(_measure_font_advance(f, seg, font_size) for seg, f in runs)
            if runs:
                return _measure_font_advance(runs[0][1], runs[0][0], font_size)
        try:
            font = self.font_loader(font_size)
            return _measure_font_advance(font, clean, font_size)
        except Exception:
            w = 0.0
            for ch in clean:
                if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', ch):
                    w += font_size * 1.0
                else:
                    w += font_size * 0.55
            return w


class TypographyLayoutEvaluator:
    """Evaluates whether text at a given font size fits inside width/height bounds."""
    def __init__(
        self,
        font_loader: Callable[[float], ImageFont.FreeTypeFont],
        line_breaker: LineBreaker,
        vertical_layout: VerticalLayoutEngine,
        is_bold: bool = False,
        line_spacing: float = 1.30,
        auto_line_spacing: bool = True,
        speaker_turn_count: int = 0,
        char_font_resolver: Optional[Callable[[str, float], Tuple[Any, bool]]] = None,
    ):
        self.font_loader = font_loader
        self.line_breaker = line_breaker
        self.vertical_layout = vertical_layout
        self.is_bold = is_bold
        self.line_spacing = line_spacing
        self.auto_line_spacing = auto_line_spacing
        self.speaker_turn_count = speaker_turn_count
        self.char_font_resolver = char_font_resolver

    def evaluate(self, text: str, font_size: float, max_w: float, max_h: float, is_vertical: bool) -> LayoutResult:
        measurer = PilTextMeasurer(
            self.font_loader,
            is_bold=self.is_bold,
            char_font_resolver=self.char_font_resolver,
        )
        if is_vertical:
            raw_cols = self.vertical_layout.wrap_vertical_columns(text, max_h, font_size, balance=False)
            col_width = font_size * self.vertical_layout.column_spacing_ratio
            char_h = font_size * self.vertical_layout.char_spacing_ratio

            total_w = ((len(raw_cols) - 1) * col_width + font_size) if raw_cols else 0.0
            max_col_h = max((((len(c) - 1) * char_h + font_size) for c in raw_cols if c), default=0.0)

            fits = (total_w <= max_w) and (max_col_h <= max_h)
            overflow_x = max(0.0, total_w - max_w)
            overflow_y = max(0.0, max_col_h - max_h)
            lines = ["".join(c) for c in raw_cols]

            return LayoutResult(
                fits=fits,
                total_width=total_w,
                total_height=max_col_h,
                lines_or_columns=lines,
                font_size=font_size,
                overflow_x=overflow_x,
                overflow_y=overflow_y
            )
        else:
            lines = self.line_breaker.wrap_text(text, max_w, font_size, measurer, balance=False)
            eff_spacing = compute_smart_line_spacing(
                len(lines), font_size, max_h,
                base_spacing=self.line_spacing,
                auto_enabled=self.auto_line_spacing
            )
            line_height = font_size * eff_spacing
            total_h = len(lines) * line_height
            max_line_w = max((measurer.measure_width(line, font_size) for line in lines), default=0.0)

            fits = (max_line_w <= max_w) and (total_h <= max_h)

            overflow_x = max(0.0, max_line_w - max_w)
            overflow_y = max(0.0, total_h - max_h)

            return LayoutResult(
                fits=fits,
                total_width=max_line_w,
                total_height=total_h,
                lines_or_columns=lines,
                font_size=font_size,
                overflow_x=overflow_x,
                overflow_y=overflow_y
            )


def _estimate_source_dialogue_size(
    block: TranslationBlock,
    w_img: int,
    h_img: int,
    box_w: float,
    box_h: float,
    is_vertical: bool,
    orig_is_horizontal_script: bool,
    hard_max: float,
) -> Tuple[float, float, bool]:
    """
    Returns (capped_est, raw_est, is_anchor) estimating a block's 1.0x source font size.
    raw_est reflects unclipped box geometry for large display shout / footnote detection;
    capped_est clamps regular dialogue anchors by a resolution-proportional ceiling.
    """
    if getattr(block, "type", BlockType.BUBBLE.value) == BlockType.ONOMATOPOEIA.value:
        return hard_max, hard_max, False

    min_dim = float(max(1, min(w_img, h_img)))
    # Resolution-proportional ceiling: ~32px@720p, ~45px@1000p, ~54px@1200p, 72px@4K
    res_cap = min(hard_max, max(24.0, min_dim * 0.045))

    orig_txt = (getattr(block, "original_text", "") or "").strip()
    orig_lines = [ln.strip() for ln in orig_txt.splitlines() if ln.strip()]
    n_lines = max(1, int(getattr(block, "line_count", 1) or 1), len(orig_lines))
    non_space_chars = len(re.sub(r"\s+", "", orig_txt))
    char_count = sum(len(ln) for ln in orig_lines) if orig_lines else len(orig_txt)

    candidates = []
    bw = max(1.0, float(box_w))
    bh = max(1.0, float(box_h))

    if not is_vertical and orig_is_horizontal_script:
        if n_lines >= 2:
            candidates.append(max(12.0, (bh / float(n_lines)) * 0.75))
        elif n_lines == 1 and non_space_chars >= 4:
            candidates.append(max(12.0, bh * (0.81 if bw >= bh * 2.2 else 0.69)))
        elif n_lines == 1 and non_space_chars >= 1:
            candidates.append(max(12.0, min(bw, bh) * 0.81))
        if char_count >= 16:
            est_area = math.sqrt((bw * bh) / max(1.0, char_count * 0.74))
            candidates.append(max(12.0, est_area))
        is_anchor = (non_space_chars >= 8) or (n_lines >= 2 and non_space_chars >= 4) or (bw >= bh * 2.2 and non_space_chars >= 4)
    elif is_vertical:
        if n_lines >= 2:
            candidates.append(max(12.0, (bw / float(n_lines)) * 0.88))
        elif n_lines == 1 and non_space_chars >= 2:
            candidates.append(max(12.0, bw * (0.81 if bh >= bw * 2.2 else 0.69)))
            if non_space_chars >= 4:
                candidates.append(max(12.0, bh / max(1.0, non_space_chars * 0.85)))
        elif n_lines == 1 and non_space_chars == 1:
            candidates.append(max(12.0, min(bw, bh) * 0.81))
        if non_space_chars >= 4:
            est_area_v = math.sqrt((bw * bh) / max(1.0, non_space_chars * 1.37))
            candidates.append(max(12.0, est_area_v))
        is_anchor = (n_lines >= 2 and non_space_chars >= 4) or (non_space_chars >= 6) or (bh >= bw * 2.2 and non_space_chars >= 3)
    else:
        if n_lines >= 2 and non_space_chars >= 4:
            candidates.append(max(12.0, (bh / float(n_lines)) * 0.81))
        elif n_lines == 1 and non_space_chars >= 2:
            candidates.append(max(12.0, bh * (0.81 if bw >= bh * 2.2 else 0.69)))
            if non_space_chars >= 4:
                candidates.append(max(12.0, bw / max(1.0, non_space_chars * 0.85)))
        elif n_lines == 1 and non_space_chars == 1:
            candidates.append(max(12.0, min(bw, bh) * 0.81))
        if non_space_chars >= 6:
            est_area_h = math.sqrt((bw * bh) / max(1.0, non_space_chars * 1.37))
            candidates.append(max(12.0, est_area_h))
        is_anchor = (n_lines >= 2 and non_space_chars >= 4) or (non_space_chars >= 6) or (bw >= bh * 2.2 and non_space_chars >= 3)

    raw_est = max(8.0, min(candidates)) if candidates else res_cap
    return min(res_cap, raw_est), raw_est, is_anchor


_BURST_PUNCT_RE = re.compile(r'(?:！！|！？|？！|!!|\?!|!\?|‼|⁉)')


def _detect_block_emphasis_level(
    orig_txt: str,
    render_text: str,
    raw_src_fs: float,
    page_baseline_1x: float,
    is_sfx: bool,
    has_page_baseline: bool,
) -> int:
    """
    Classifies a dialogue block's visual emotional impact level:
      0 = normal calm dialogue / narration (harmonized to page body baseline)
      1 = moderate emphasis / excited line (exempt from 1.08x flat cap, keeps enlarged size)
      2 = high-impact shout / dramatic burst (enlarged size + bold/heavy impact font + tight spacing)
    """
    if is_sfx:
        return 0
    combined = f"{orig_txt or ''}\n{render_text or ''}"
    non_sp_tr = len(re.sub(r"\s+", "", render_text or ""))
    if non_sp_tr == 0:
        return 0

    has_burst_punct = bool(_BURST_PUNCT_RE.search(combined)) or (
        (render_text or "").count("！") + (render_text or "").count("!") >= 2
    )
    has_single_excl = ("！" in combined) or ("!" in combined)
    size_ratio = (raw_src_fs / page_baseline_1x) if (has_page_baseline and page_baseline_1x > 1.0) else 1.0

    # Level 2: dramatic shout / climax burst (no >=4 char cliff — preserves 1-3 char impact shouts!)
    if has_page_baseline and size_ratio >= 1.48:
        return 2
    if has_burst_punct:
        if (not has_page_baseline) or (size_ratio >= 1.22) or (non_sp_tr <= 8 and size_ratio >= 1.05):
            return 2

    # Level 1: excited / emphasized dialogue (keeps louder size without font switch)
    if has_page_baseline and size_ratio >= 1.25:
        return 1
    if has_single_excl and non_sp_tr <= 10 and (not has_page_baseline or size_ratio >= 1.08):
        return 1

    return 0


def _resolve_block_rotation(block: TranslationBlock, orig_w: float, orig_h: float) -> Tuple[float, bool]:
    """Resolves effective rotation angle, ignoring spurious detector angles on 1-char square boxes."""
    eff_ang = block.get_effective_angle() if hasattr(block, "get_effective_angle") else (
        block.angle_override if block.angle_override is not None else getattr(block, "angle", 0.0)
    )
    eff_ang = float(eff_ang or 0.0)
    if abs(eff_ang) < 15.0:
        return eff_ang, False
    if getattr(block, "angle_override", None) is None:
        txt = (getattr(block, "translated_text", None) or getattr(block, "original_text", None) or "").strip()
        non_sp = re.sub(r"\s+", "", txt)
        asp = float(orig_w) / max(1.0, float(orig_h))
        if len(non_sp) <= 1 and 0.60 <= asp <= 1.65:
            return 0.0, False
    return eff_ang, True


class TypographyEngine:
    """
    Unified high-level Typography Engine for Automatic Manga Translation.
    Handles auto-fitting, line wrapping, vertical RTL layouts, and font rendering.
    """

    SYSTEM_FONT_MAP = {
        # Standard Chinese / System fonts
        "microsoft yahei": "msyh.ttc",
        "ms yahei": "msyh.ttc",
        "微软雅黑": "msyh.ttc",
        "微软雅黑粗体": "msyhbd.ttc",
        "msyhbd": "msyhbd.ttc",
        "思源黑体特粗": "NotoSansSC-VF.ttf",
        "思源黑体粗体": "NotoSansSC-VF.ttf",
        "notosanssc heavy": "NotoSansSC-VF.ttf",
        "noto sans sc black": "NotoSansSC-VF.ttf",
        "等线粗体": "Dengb.ttf",
        "华文琥珀": "STHUPO.TTF",
        "sthupo": "STHUPO.TTF",
        "华文行楷": "STXINGKA.TTF",
        "stxingkai": "STXINGKA.TTF",
        "simhei": "simhei.ttf",
        "黑体": "simhei.ttf",
        "simsun": "simsun.ttc",
        "宋体": "simsun.ttc",
        "kaiti": "simkai.ttf",
        "楷体": "simkai.ttf",
        "ms gothic": "msgothic.ttc",
        "arial": "arial.ttf",
        "segoe ui": "segoeui.ttf",

        # Cute Manga & Anime Specialty Fonts
        "霞鹜文楷": "LXGWWenKaiLite-Regular.ttf",
        "lxgw wenkai": "LXGWWenKaiLite-Regular.ttf",
        "lxgwwenkai": "LXGWWenKaiLite-Regular.ttf",
        "可爱字体": "LXGWWenKaiLite-Regular.ttf",
        "可爱": "LXGWWenKaiLite-Regular.ttf",
        "萌系": "LXGWWenKaiLite-Regular.ttf",
        "萌系字体": "LXGWWenKaiLite-Regular.ttf",
        "日漫可爱": "LXGWWenKaiLite-Regular.ttf",
        "得意黑": "SmileySans-Oblique.ttf",
        "smileysans": "SmileySans-Oblique.ttf",
        "smiley sans": "SmileySans-Oblique.ttf",
        "幼圆": "SIMYOU.TTF",
        "youyuan": "SIMYOU.TTF",
        "华康方圆体w7": "华康方圆体W7.TTC",
        "华康方圆体": "华康方圆体W7.TTC",
        "方圆体": "华康方圆体W7.TTC",
        "comic sans ms": "comic.ttf",
        "comic sans": "comic.ttf",
        "segoe print": "segoepr.ttf",
        "segoe script": "segoesc.ttf",
        "ink free": "Inkfree.ttf",
        "华文楷体": "STKAITI.TTF",
        "stkaiti": "STKAITI.TTF",
        "华文细黑": "STXIHEI.TTF",
        "stxihei": "STXIHEI.TTF",
        "seguisym": "seguisym.ttf",
        "segoe ui symbol": "seguisym.ttf",
        "seguiemj": "seguiemj.ttf",
        "segoe ui emoji": "seguiemj.ttf",
    }

    _FONT_VAR_WEIGHT_MAP = {
        "思源黑体特粗": 900,
        "notosanssc heavy": 900,
        "noto sans sc black": 900,
        "思源黑体粗体": 700,
    }

    _GLOBAL_FONT_CACHE: Dict[Tuple[Any, ...], Any] = {}
    _GLOBAL_FONT_PATH_CACHE: Dict[str, Optional[str]] = {}
    _GLOBAL_FONT_CMAP_CACHE: Dict[str, Optional[set]] = {}
    _GLOBAL_FALLBACK_PATHS_CACHE: Optional[List[str]] = None
    _FONT_CACHE_LOCK = threading.Lock()
    _LAST_QR_SIG: Optional[Tuple[Any, ...]] = None
    _LAST_QR_REGIONS: List[Any] = []
    _QR_CACHE_LOCK = threading.Lock()

    def __init__(self, default_font_family: str = "华康方圆体W7"):
        self.default_font_family = default_font_family
        self.auto_fit_engine = AutoFitEngine()
        self.line_breaker = LineBreaker()
        self.vertical_layout = VerticalLayoutEngine()
        self._font_cache: Dict[Tuple[Any, ...], Any] = TypographyEngine._GLOBAL_FONT_CACHE

    def resolve_font_path(self, font_family: str) -> Optional[str]:
        """Finds true font file path on system or local assets/fonts directory."""
        cache_key = font_family.strip().lower()
        with TypographyEngine._FONT_CACHE_LOCK:
            if cache_key in TypographyEngine._GLOBAL_FONT_PATH_CACHE:
                cached_p = TypographyEngine._GLOBAL_FONT_PATH_CACHE[cache_key]
                if cached_p is None or os.path.exists(cached_p):
                    return cached_p

        clean_name = font_family.split("(")[0].split("（")[0].strip()
        key = clean_name.lower()
        filename = self.SYSTEM_FONT_MAP.get(key, f"{clean_name}.ttf")

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        win_fonts = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")

        resolved: Optional[str] = None
        candidates = [
            os.path.join(repo_root, "assets", "fonts", filename),
            os.path.join(os.getcwd(), "assets", "fonts", filename),
            os.path.join(win_fonts, filename),
        ]
        if self._is_heavy_font(clean_name):
            # Heavy/impact fonts must fall back to bold/heavy alternatives rather than thin regular fonts
            for heavy_fb in ["msyhbd.ttc", "simhei.ttf", "STHUPO.TTF", "SmileySans-Oblique.ttf"]:
                candidates.append(os.path.join(repo_root, "assets", "fonts", heavy_fb))
                candidates.append(os.path.join(os.getcwd(), "assets", "fonts", heavy_fb))
                candidates.append(os.path.join(win_fonts, heavy_fb))
        for fallback in ["LXGWWenKaiLite-Regular.ttf", "msyh.ttc", "simhei.ttf", "arial.ttf"]:
            candidates.append(os.path.join(repo_root, "assets", "fonts", fallback))
            candidates.append(os.path.join(win_fonts, fallback))
        candidates.extend([
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        ])

        for cand in candidates:
            if os.path.exists(cand):
                resolved = cand
                break

        with TypographyEngine._FONT_CACHE_LOCK:
            TypographyEngine._GLOBAL_FONT_PATH_CACHE[cache_key] = resolved
        return resolved

    def _font_file_has_char(self, font_path: Optional[str], ch: str) -> bool:
        """Checks whether `font_path` contains a glyph for `ch` (cached per font file)."""
        if not ch or ch.isspace() or not font_path:
            return True
        with TypographyEngine._FONT_CACHE_LOCK:
            cmap = TypographyEngine._GLOBAL_FONT_CMAP_CACHE.get(font_path, False)
        if cmap is False:
            loaded_cmap: Optional[set] = None
            try:
                from fontTools.ttLib import TTCollection, TTFont
                if font_path.lower().endswith(".ttc"):
                    tt = TTCollection(font_path).fonts[0]
                else:
                    tt = TTFont(font_path, lazy=True)
                raw_cmap = tt.getBestCmap()
                if raw_cmap:
                    loaded_cmap = set(raw_cmap.keys())
                if hasattr(tt, "close"):
                    tt.close()
            except Exception:
                loaded_cmap = None
            with TypographyEngine._FONT_CACHE_LOCK:
                TypographyEngine._GLOBAL_FONT_CMAP_CACHE[font_path] = loaded_cmap
            cmap = loaded_cmap
        if cmap is None:
            return True
        return ord(ch) in cmap

    def _font_has_char(self, font_family: str, ch: str) -> bool:
        """Checks whether the resolved primary font contains a glyph for `ch` (cached per font file)."""
        if not ch or ch.isspace():
            return True
        return self._font_file_has_char(self.resolve_font_path(font_family), ch)

    def _get_fallback_font_paths(self) -> List[str]:
        """Returns ordered existing fallback font files: CJK cute -> CJK system -> Symbol -> Emoji."""
        with TypographyEngine._FONT_CACHE_LOCK:
            if TypographyEngine._GLOBAL_FALLBACK_PATHS_CACHE is not None:
                return TypographyEngine._GLOBAL_FALLBACK_PATHS_CACHE

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        win_fonts = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
        raw_candidates = [
            os.path.join(repo_root, "assets", "fonts", "LXGWWenKaiLite-Regular.ttf"),
            os.path.join(os.getcwd(), "assets", "fonts", "LXGWWenKaiLite-Regular.ttf"),
            os.path.join(win_fonts, "msyh.ttc"),
            os.path.join(win_fonts, "seguisym.ttf"),
            os.path.join(win_fonts, "seguiemj.ttf"),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
            "/usr/share/fonts/truetype/ancient-scripts/Symbola_hint.ttf",
            "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        ]
        found: List[str] = []
        seen: set = set()
        for p in raw_candidates:
            if os.path.exists(p):
                norm = os.path.normcase(os.path.abspath(p))
                if norm not in seen:
                    seen.add(norm)
                    found.append(p)
        with TypographyEngine._FONT_CACHE_LOCK:
            TypographyEngine._GLOBAL_FALLBACK_PATHS_CACHE = found
        return found

    def _get_font_by_path(self, font_path: str, size: float) -> ImageFont.FreeTypeFont:
        int_size = max(6, int(round(size)))
        tid = threading.get_ident()
        cache_key = (tid, "__path__", os.path.normcase(font_path), int_size)
        with TypographyEngine._FONT_CACHE_LOCK:
            cached = self._font_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            font = ImageFont.truetype(font_path, int_size)
        except Exception:
            font = ImageFont.load_default()
        with TypographyEngine._FONT_CACHE_LOCK:
            if len(self._font_cache) >= 256:
                for k in list(self._font_cache.keys())[:48]:
                    self._font_cache.pop(k, None)
            self._font_cache[cache_key] = font
        return font

    def resolve_char_font(
        self,
        font_family: str,
        ch: str,
        size: float,
        primary_font: Optional[Any] = None,
    ) -> Tuple[Any, bool]:
        """
        Resolves the best font containing `ch`, walking primary -> LXGWWenKai -> MSYaHei ->
        Segoe UI Symbol -> Segoe UI Emoji (and Linux equivalents) to prevent tofu boxes.
        Returns (font_obj, is_fallback).
        """
        base_font = primary_font if primary_font is not None else self.get_font(font_family, size)
        if not ch or ch.isspace() or self._font_has_char(font_family, ch):
            return base_font, False
        primary_path = self.resolve_font_path(font_family)
        primary_norm = os.path.normcase(os.path.abspath(primary_path)) if primary_path else ""
        for fb_path in self._get_fallback_font_paths():
            if os.path.normcase(os.path.abspath(fb_path)) == primary_norm:
                continue
            if self._font_file_has_char(fb_path, ch):
                return self._get_font_by_path(fb_path, size), True
        return base_font, False

    @staticmethod
    def _is_heavy_font(font_family: str) -> bool:
        fl = (font_family or "").lower()
        return any(tok in fl for tok in (
            "w7", "w8", "w9", "bold", "heavy", "black",
            "特粗", "粗体", "琥珀", "黑体", "simhei", "msyhbd", "sthupo", "dengb", "得意黑", "smileysans"
        ))

    @staticmethod
    def _render_rotated_glyph_pil(
        target_image: Image.Image,
        char: str,
        center_x: float,
        center_y: float,
        font: Any,
        fill_rgba: Tuple[int, int, int, int],
        stroke: Optional[StrokeStyle] = None,
        shadow: Optional[DropShadowStyle] = None,
        is_bold: bool = False,
        angle_cw: float = 90.0,
    ) -> None:
        """
        Renders a single glyph rotated clockwise by `angle_cw` degrees around its visual bbox center
        (used for native primary-font vertical wave dash '～' and vertical ellipsis '…' / dash '—').
        """
        fs = float(getattr(font, "size", 20))
        sw = int(math.ceil(stroke.width)) if stroke else 0
        pad = max(8, sw + int(math.ceil(fs * 0.45)))
        try:
            bb = font.getbbox(char)
            gw = max(1, int(math.ceil(bb[2] - bb[0])))
            gh = max(1, int(math.ceil(bb[3] - bb[1])))
            off_x = -bb[0]
            off_y = -bb[1]
        except Exception:
            gw = gh = max(1, int(math.ceil(fs)))
            off_x = off_y = 0.0

        canvas_w = gw + 2 * pad
        canvas_h = gh + 2 * pad
        tmp = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        StrokeRenderer.render_text_pil(
            target_image=tmp,
            text=char,
            x=pad + off_x,
            y=pad + off_y,
            font=font,
            fill_rgba=fill_rgba,
            stroke=stroke,
            shadow=None,
            is_bold=is_bold,
        )
        rotated = tmp.rotate(-angle_cw, resample=Image.Resampling.BICUBIC, expand=True)
        # Paste tightly around the rotated non-transparent pixels centered at (center_x, center_y)
        nz = rotated.getbbox()
        if not nz:
            return
        cropped = rotated.crop(nz)
        paste_x = int(round(center_x - cropped.width / 2.0))
        paste_y = int(round(center_y - cropped.height / 2.0))

        img_w, img_h = target_image.size
        src_x0 = max(0, -paste_x)
        src_y0 = max(0, -paste_y)
        dst_x0 = max(0, paste_x)
        dst_y0 = max(0, paste_y)
        dst_x1 = min(img_w, paste_x + cropped.width)
        dst_y1 = min(img_h, paste_y + cropped.height)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return
        patch = cropped.crop((src_x0, src_y0, src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)))
        if shadow and shadow.enabled:
            sx = int(round(dst_x0 + shadow.offset_x))
            sy = int(round(dst_y0 + shadow.offset_y))
            if 0 <= sx < img_w and 0 <= sy < img_h:
                sh_alpha = patch.split()[3]
                sh_layer = Image.new("RGBA", patch.size, shadow.color_rgba)
                sh_layer.putalpha(sh_alpha.point(lambda a: int(a * (shadow.color_rgba[3] / 255.0))))
                sh_w = min(sh_layer.width, img_w - sx)
                sh_h = min(sh_layer.height, img_h - sy)
                if sh_w > 0 and sh_h > 0:
                    target_image.alpha_composite(sh_layer.crop((0, 0, sh_w, sh_h)), dest=(sx, sy))
        target_image.alpha_composite(patch, dest=(dst_x0, dst_y0))

    def get_font(self, font_family: str, size: float) -> ImageFont.FreeTypeFont:
        int_size = max(6, int(round(size)))
        tid = threading.get_ident()
        cache_key = (tid, font_family.lower(), int_size)
        with TypographyEngine._FONT_CACHE_LOCK:
            cached = self._font_cache.get(cache_key)
        if cached is not None:
            return cached

        font_path = self.resolve_font_path(font_family)
        font = None
        if font_path:
            try:
                font = ImageFont.truetype(font_path, int_size)
                clean_k = font_family.split("(")[0].split("（")[0].strip().lower()
                var_w = self._FONT_VAR_WEIGHT_MAP.get(clean_k)
                if var_w is not None and hasattr(font, "set_variation_by_axes"):
                    try:
                        font.set_variation_by_axes([var_w])
                    except Exception:
                        pass
            except Exception as e:
                logger.warning(f"Could not load font {font_path}: {e}")

        if font is None:
            try:
                font = ImageFont.load_default()
            except Exception:
                pass

        with TypographyEngine._FONT_CACHE_LOCK:
            existing = self._font_cache.get(cache_key)
            if existing is not None:
                return existing
            if len(self._font_cache) >= 256:
                for k in list(self._font_cache.keys())[:48]:
                    self._font_cache.pop(k, None)
            self._font_cache[cache_key] = font
        return font

    @staticmethod
    def _parse_hex_rgb(hex_str: Optional[str], default: Tuple[int, int, int] = (0, 0, 0)) -> Tuple[int, int, int]:
        if isinstance(hex_str, str) and len(hex_str) >= 7 and hex_str.startswith("#"):
            try:
                return int(hex_str[1:3], 16), int(hex_str[3:5], 16), int(hex_str[5:7], 16)
            except ValueError:
                pass
        return default

    @staticmethod
    def _resolve_color_hex(
        cand_hex: str,
        bg_lum: float,
        is_dark_bg_block: bool,
        cfg: StyleConfig,
        text_color_override: Optional[str] = None
    ) -> str:
        if text_color_override:
            return text_color_override
        if cfg.text_color_mode == TextColorMode.CUSTOM.value:
            return cfg.custom_text_color

        cand_hex = cand_hex or "#000000"
        cr, cg, cb = TypographyEngine._parse_hex_rgb(cand_hex)
        cand_lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
        max_c = max(cr, cg, cb)
        min_c = min(cr, cg, cb)
        sat = (max_c - min_c) if max_c > 0 else 0
        lum_diff = abs(cand_lum - bg_lum)

        if sat >= 50 and max_c >= 120:
            return cand_hex
        if is_dark_bg_block:
            return "#FFFFFF"
        if lum_diff < 125.0 or (sat < 35 and 35 < cand_lum < 220):
            return "#FFFFFF" if bg_lum < 128.0 else "#000000"
        return cand_hex

    @staticmethod
    def _build_page_speaker_color_map(blocks: List[TranslationBlock]) -> Dict[str, str]:
        """
        Learns a consistent mapping from speaker tag (e.g. '悠奈', '锡', '俊', 'yuna', 'suk', 'jun')
        to its extracted original hex color across all blocks on the page.
        """
        family_votes: Dict[str, Counter] = {}
        family_hexes: Dict[str, Dict[str, Counter]] = {}
        for b in blocks:
            raw_text = b.translated_text or b.original_text or ""
            if not raw_text.strip():
                continue
            formatted, _ = format_speaker_dialogue(raw_text, b.original_text or "")
            paras = [p.strip() for p in formatted.split("\n") if p.strip()]
            dialogue_paras = [p for p in paras if not _is_stage_direction_para(p)]

            line_cols = getattr(b, "line_colors", None) or []
            turns = collapse_color_turns(line_cols) if line_cols else ([b.text_color] if b.text_color else [])
            if not turns:
                continue

            if len(turns) == len(paras):
                paired = list(zip(paras, turns))
            elif len(turns) == len(dialogue_paras):
                paired = list(zip(dialogue_paras, turns))
            elif len(dialogue_paras) == 1 and len(turns) == 1:
                paired = [(dialogue_paras[0], turns[0])]
            else:
                paired = []
                for idx, p in enumerate(dialogue_paras):
                    t_idx = min(len(turns) - 1, int(round(idx * (len(turns) - 1) / max(1, len(dialogue_paras) - 1))))
                    paired.append((p, turns[t_idx]))

            for para_str, col_hex in paired:
                spk = _extract_speaker_tag(para_str)
                fam = _classify_color_family(col_hex) if col_hex else "achromatic"
                if spk and col_hex and fam not in ("light", "dark", "achromatic"):
                    family_votes.setdefault(spk, Counter())[fam] += 1
                    family_hexes.setdefault(spk, {}).setdefault(fam, Counter())[col_hex] += 1

        result: Dict[str, str] = {}
        for spk, fam_cnt in family_votes.items():
            if fam_cnt:
                top_fam = fam_cnt.most_common(1)[0][0]
                result[spk] = family_hexes[spk][top_fam].most_common(1)[0][0]
        return result

    def _resolve_paragraph_colors(
        self,
        paragraphs: List[str],
        block: TranslationBlock,
        cfg: StyleConfig,
        speaker_color_map: Dict[str, str],
        bg_lum: float,
        is_dark_bg_block: bool,
        text_color_hex: str,
        raw_line_colors: List[str],
        turns: List[str],
        use_multiline_colors: bool,
    ) -> List[str]:
        if not use_multiline_colors:
            return [text_color_hex] * len(paragraphs)

        dialogue_indices = [pi for pi, p in enumerate(paragraphs) if not _is_stage_direction_para(p)]
        diag_idx_to_turn: Dict[int, str] = {}
        if len(turns) == len(paragraphs):
            for pi in range(len(paragraphs)):
                diag_idx_to_turn[pi] = turns[pi]
        elif len(turns) == len(dialogue_indices) and dialogue_indices:
            for ti, pi in enumerate(dialogue_indices):
                diag_idx_to_turn[pi] = turns[ti]

        para_hexes: List[str] = []
        for p_idx, para in enumerate(paragraphs):
            if _is_stage_direction_para(para):
                para_hexes.append("#FFFFFF" if bg_lum < 170.0 else "#000000")
                continue
            spk = _extract_speaker_tag(para)
            cand_p_hex = None
            if spk and spk in speaker_color_map:
                cand_p_hex = speaker_color_map[spk]
            elif p_idx in diag_idx_to_turn:
                cand_p_hex = diag_idx_to_turn[p_idx]
            elif raw_line_colors:
                r_idx = min(
                    len(raw_line_colors) - 1,
                    int(round(p_idx * (len(raw_line_colors) - 1) / max(1, len(paragraphs) - 1)))
                )
                cand_p_hex = raw_line_colors[r_idx]
            para_hexes.append(
                self._resolve_color_hex(
                    cand_p_hex, bg_lum, is_dark_bg_block, cfg, text_color_override=None
                ) if cand_p_hex else text_color_hex
            )
        return para_hexes

    def _distribute_single_para_turn_colors(
        self,
        unit_count: int,
        raw_line_colors: List[str],
        bg_lum: float,
        is_dark_bg_block: bool,
        cfg: StyleConfig,
    ) -> List[str]:
        return [
            self._resolve_color_hex(
                raw_line_colors[min(
                    len(raw_line_colors) - 1,
                    int(round(ui * (len(raw_line_colors) - 1) / max(1, unit_count - 1)))
                )],
                bg_lum,
                is_dark_bg_block,
                cfg,
                text_color_override=None,
            )
            for ui in range(unit_count)
        ]

    def render_translations(
        self,
        base_image: np.ndarray,
        blocks: List[Any],
        style_config: Any = None,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> np.ndarray:
        if base_image is None or base_image.size == 0 or not blocks:
            return base_image.copy() if base_image is not None else np.zeros((1, 1, 3), dtype=np.uint8)

        model_blocks = [
            b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
            for b in blocks
        ]

        if isinstance(style_config, StyleConfig):
            cfg = style_config
        elif isinstance(style_config, dict):
            style_data = style_config.get("style", style_config) if "style" in style_config and isinstance(style_config["style"], dict) else style_config
            cfg = StyleConfig.from_dict(style_data)
        else:
            cfg = StyleConfig()

        return self.render_page(base_image, model_blocks, cfg, progress_callback=progress_callback)

    @staticmethod
    def expand_blocks_into_bubble_interior(
        erased_bgr: np.ndarray,
        blocks: List[TranslationBlock],
        max_grow_x: float = 0.75,
        max_grow_y: float = 0.25,
        return_groups: bool = False,
    ) -> Any:
        """
        Safely expands tight OCR dialogue boxes into the surrounding uniform white speech-bubble
        interior (via resolution-adaptive connected components) with per-side sibling clamping,
        same-bubble split-column space rebalancing, and enclosed-area caps.
        Returns {block_index: (x, y, w, h)} in full-resolution pixels without mutating input blocks
        (or (expanded_dict, sibling_groups) when return_groups=True).
        """
        expanded: Dict[int, Tuple[int, int, int, int]] = {}
        sibling_groups: List[List[int]] = []
        if erased_bgr is None or erased_bgr.size == 0 or not blocks:
            return (expanded, sibling_groups) if return_groups else expanded
        h_orig, w_orig = erased_bgr.shape[:2]
        if h_orig < 32 or w_orig < 32:
            return (expanded, sibling_groups) if return_groups else expanded

        scale = min(1.0, 1600.0 / float(max(h_orig, w_orig)))
        if scale < 1.0:
            w = max(1, int(round(w_orig * scale)))
            h = max(1, int(round(h_orig * scale)))
            small = cv2.resize(erased_bgr, (w, h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            del small
        else:
            w, h = w_orig, h_orig
            gray = cv2.cvtColor(erased_bgr, cv2.COLOR_BGR2GRAY) if erased_bgr.ndim == 3 else erased_bgr

        pad_margin = max(6, int(round(w * 0.0085)))
        px_boxes: List[List[int]] = []
        for b in blocks:
            px_boxes.append([
                int(round(float(b.xmin) / 100.0 * w)),
                int(round(float(b.ymin) / 100.0 * h)),
                int(round(float(b.xmax) / 100.0 * w)),
                int(round(float(b.ymax) / 100.0 * h)),
            ])
        orig_px_boxes = [list(box) for box in px_boxes]

        labels_cache: Dict[int, Any] = {}
        comp_members: Dict[Tuple[int, int], List[int]] = {}
        for i, b in enumerate(blocks):
            if getattr(b, "type", BlockType.BUBBLE.value) == BlockType.ONOMATOPOEIA.value:
                continue
            txt = (b.translated_text or b.original_text or "").strip()
            if not txt:
                continue
            x1, y1, x2, y2 = px_boxes[i]
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 10:
                continue
            _, is_rot = _resolve_block_rotation(b, float(bw), float(bh))
            if is_rot:
                continue
            roi = gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if roi.size == 0:
                continue
            bg_med = float(np.median(roi))
            bg_std = float(np.std(roi))
            if bg_med < 215.0 or bg_std > 28.0:
                continue

            thresh = int(round(max(200.0, bg_med - 24.0) / 4.0) * 4)
            if thresh not in labels_cache:
                interior = (gray >= thresh).astype(np.uint8)
                _, lbls = cv2.connectedComponents(interior, connectivity=4)
                labels_cache[thresh] = lbls
            labels = labels_cache[thresh]

            cx = min(w - 1, max(0, (x1 + x2) // 2))
            cy = min(h - 1, max(0, (y1 + y2) // 2))
            lbl = int(labels[cy, cx])
            if lbl == 0:
                continue
            comp = (labels == lbl)
            comp_ratio = float(comp.sum()) / float(w * h)
            is_open_white_narrow = False
            if comp_ratio > 0.18:
                if (
                    comp_ratio <= 0.48
                    and bw < max(48, int(round(w * 0.048)))
                    and bh >= bw * 2.2
                    and bg_med >= 235.0
                    and bg_std <= 12.0
                ):
                    is_open_white_narrow = True
                else:
                    continue
            else:
                comp_members.setdefault((thresh, lbl), []).append(i)

            if is_open_white_narrow:
                vy1 = min(h - 1, max(0, y1))
                vy2 = min(h, max(vy1 + 1, y2))
                grow_x_px = min(int(max(bw * 1.15, 28)), max(36, int(round(w * 0.036))))
            else:
                vy1 = min(h - 1, max(0, y1 + int(bh * 0.18)))
                vy2 = min(h, max(vy1 + 1, y2 - int(bh * 0.18)))
                grow_x_px = int(max(bw * max_grow_x, 28))
            col_ok = comp[vy1:vy2, :].all(axis=0)

            sib_min_x, sib_max_x = 0, w
            cx_i = (x1 + x2) * 0.5
            for j, (ox1, oy1, ox2, oy2) in enumerate(px_boxes):
                if j == i:
                    continue
                if oy1 < y2 + 4 and oy2 > y1 - 4:
                    cx_j = (ox1 + ox2) * 0.5
                    if ox2 <= x1 + 2:
                        sib_min_x = max(sib_min_x, ox2 + 4)
                    elif ox1 >= x2 - 2:
                        sib_max_x = min(sib_max_x, ox1 - 4)
                    elif cx_j < cx_i:
                        sib_min_x = max(sib_min_x, x1)
                    elif cx_j > cx_i:
                        sib_max_x = min(sib_max_x, x2)

            lim_l = max(0, x1 - grow_x_px)
            scan_l = max(0, lim_l - pad_margin)
            wall_l = x1
            while wall_l > scan_l and col_ok[wall_l - 1]:
                wall_l -= 1
            safe_l = lim_l if (wall_l == scan_l and scan_l > 0) else (wall_l + pad_margin)
            nx1 = min(x1, max(lim_l, safe_l, min(x1, sib_min_x)))

            lim_r = min(w, x2 + grow_x_px)
            scan_r = min(w, lim_r + pad_margin)
            wall_r = x2
            while wall_r < scan_r and col_ok[wall_r]:
                wall_r += 1
            safe_r = lim_r if (wall_r == scan_r and scan_r < w) else (wall_r - pad_margin)
            nx2 = max(x2, min(lim_r, safe_r, max(x2, sib_max_x)))

            if is_open_white_narrow:
                ny1, ny2 = y1, y2
            else:
                hx1 = min(w - 1, max(0, nx1 + int((nx2 - nx1) * 0.18)))
                hx2 = min(w, max(hx1 + 1, nx2 - int((nx2 - nx1) * 0.18)))
                row_ok = comp[:, hx1:hx2].all(axis=1)

                sib_min_y, sib_max_y = 0, h
                cy_i = (y1 + y2) * 0.5
                for j, (ox1, oy1, ox2, oy2) in enumerate(px_boxes):
                    if j == i:
                        continue
                    if ox1 < nx2 + 4 and ox2 > nx1 - 4:
                        cy_j = (oy1 + oy2) * 0.5
                        if oy2 <= y1 + 2:
                            sib_min_y = max(sib_min_y, oy2 + 4)
                        elif oy1 >= y2 - 2:
                            sib_max_y = min(sib_max_y, oy1 - 4)
                        elif cy_j < cy_i:
                            sib_min_y = max(sib_min_y, y1)
                        elif cy_j > cy_i:
                            sib_max_y = min(sib_max_y, y2)

                grow_y_px = int(max(bh * max_grow_y, 18))
                lim_t = max(0, y1 - grow_y_px)
                scan_t = max(0, lim_t - pad_margin)
                wall_t = y1
                while wall_t > scan_t and row_ok[wall_t - 1]:
                    wall_t -= 1
                safe_t = lim_t if (wall_t == scan_t and scan_t > 0) else (wall_t + pad_margin)
                ny1 = min(y1, max(lim_t, safe_t, min(y1, sib_min_y)))

                lim_b = min(h, y2 + grow_y_px)
                scan_b = min(h, lim_b + pad_margin)
                wall_b = y2
                while wall_b < scan_b and row_ok[wall_b]:
                    wall_b += 1
                safe_b = lim_b if (wall_b == scan_b and scan_b < h) else (wall_b - pad_margin)
                ny2 = max(y2, min(lim_b, safe_b, max(y2, sib_max_y)))

            for j, (ox1, oy1, ox2, oy2) in enumerate(px_boxes):
                if j == i:
                    continue
                new_ix = max(0, min(nx2, ox2 + 4) - max(nx1, ox1 - 4))
                new_iy = max(0, min(ny2, oy2 + 4) - max(ny1, oy1 - 4))
                if new_ix > 0 and new_iy > 0:
                    orig_ix = max(0, min(x2, ox2 + 4) - max(x1, ox1 - 4))
                    orig_iy = max(0, min(y2, oy2 + 4) - max(y1, oy1 - 4))
                    if (new_ix * new_iy) > (orig_ix * orig_iy):
                        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                        break

            if nx1 < x1 or ny1 < y1 or nx2 > x2 or ny2 > y2:
                px_boxes[i] = [nx1, ny1, nx2, ny2]

        # Rebalance horizontal span among split vertical sibling blocks sharing one enclosed bubble
        max_sib_gap = max(18, int(round(w * 0.018)))
        for (thresh, lbl), members in comp_members.items():
            if len(members) < 2:
                continue
            vert_members = [
                idx for idx in members
                if (orig_px_boxes[idx][3] - orig_px_boxes[idx][1]) >= (orig_px_boxes[idx][2] - orig_px_boxes[idx][0]) * 1.15
                and getattr(blocks[idx], "font_size_override", None) is None
            ]
            if len(vert_members) < 2:
                continue
            vert_members.sort(key=lambda idx: px_boxes[idx][0])
            chains: List[List[int]] = []
            for idx in vert_members:
                placed = False
                bx1, by1, bx2, by2 = px_boxes[idx]
                for ch in chains:
                    lx1, ly1, lx2, ly2 = px_boxes[ch[-1]]
                    gap_x = bx1 - lx2
                    ov_y = min(by2, ly2) - max(by1, ly1)
                    min_h = max(1, min(by2 - by1, ly2 - ly1))
                    if -2 <= gap_x <= max_sib_gap and ov_y >= 0.50 * min_h:
                        ch.append(idx)
                        placed = True
                        break
                if not placed:
                    chains.append([idx])

            comp = (labels_cache[thresh] == lbl)
            est_fs = max(16.0, min(26.0, w * 0.021))
            for ch in chains:
                if len(ch) < 2:
                    continue
                sibling_groups.append(list(ch))
                span_l = px_boxes[ch[0]][0]
                span_r = px_boxes[ch[-1]][2]
                gap_px = 4
                avail_span = (span_r - span_l) - gap_px * (len(ch) - 1)
                min_slot = max(28, int(round(est_fs * 1.35)))
                if avail_span < min_slot * len(ch):
                    continue
                # Verify the entire horizontal span is clean white interior across the shared vertical core
                core_y1 = max(0, max(px_boxes[idx][1] for idx in ch) + int(round(est_fs)))
                core_y2 = min(h, min(px_boxes[idx][3] for idx in ch) - int(round(est_fs)))
                if core_y2 <= core_y1 or not bool(comp[core_y1:core_y2, span_l:span_r].all()):
                    continue

                weights: List[float] = []
                for idx in ch:
                    txt = (blocks[idx].translated_text or blocks[idx].original_text or "").strip()
                    n_ch = max(1, len(re.sub(r"\s+", "", txt)))
                    bh_i = max(1, px_boxes[idx][3] - px_boxes[idx][1])
                    max_rows = max(4.0, (bh_i - 8.0) / (est_fs * 1.15))
                    weights.append(float(max(1, math.ceil(n_ch / max_rows))))

                tot_w = sum(weights)
                rem_span = avail_span - min_slot * len(ch)
                proposed: List[List[int]] = []
                cur_x = span_l
                for k, idx in enumerate(ch):
                    if k == len(ch) - 1:
                        slot_x2 = span_r
                    else:
                        slot_w = min_slot + int(round(rem_span * (weights[k] / tot_w)))
                        slot_x2 = cur_x + slot_w
                    proposed.append([cur_x, px_boxes[idx][1], slot_x2, px_boxes[idx][3]])
                    cur_x = slot_x2 + gap_px

                # Ensure every rebalanced slot stays strictly inside the white bubble interior
                # and does not collide with any external block
                ch_set = set(ch)
                collision = False
                for p_box in proposed:
                    px1, py1, px2, py2 = p_box
                    if px2 <= px1 + 12:
                        collision = True
                        break
                    sy1 = min(h - 1, max(0, py1 + int((py2 - py1) * 0.15)))
                    sy2 = min(h, max(sy1 + 1, py2 - int((py2 - py1) * 0.15)))
                    if not bool(comp[sy1:sy2, max(0, px1):min(w, px2)].all()):
                        collision = True
                        break
                    for j, (ox1, oy1, ox2, oy2) in enumerate(px_boxes):
                        if j in ch_set:
                            continue
                        if not (px2 <= ox1 - 4 or px1 >= ox2 + 4 or py2 <= oy1 - 4 or py1 >= oy2 + 4):
                            collision = True
                            break
                    if collision:
                        break
                if not collision:
                    for idx, p_box in zip(ch, proposed):
                        px_boxes[idx] = p_box

        for i, (nx1, ny1, nx2, ny2) in enumerate(px_boxes):
            ox1, oy1, ox2, oy2 = orig_px_boxes[i]
            if (nx1, ny1, nx2, ny2) != (ox1, oy1, ox2, oy2):
                fx1 = max(0, int(round(nx1 / float(w) * w_orig)))
                fy1 = max(0, int(round(ny1 / float(h) * h_orig)))
                fx2 = min(w_orig, int(round(nx2 / float(w) * w_orig)))
                fy2 = min(h_orig, int(round(ny2 / float(h) * h_orig)))
                if fx2 > fx1 + 4 and fy2 > fy1 + 4:
                    expanded[i] = (fx1, fy1, fx2 - fx1, fy2 - fy1)
        return (expanded, sibling_groups) if return_groups else expanded

    def render_page(
        self,
        erased_image: np.ndarray,
        blocks: List[TranslationBlock],
        style_config: Optional[StyleConfig] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> np.ndarray:
        """
        Renders localized text onto the erased background image.
        Returns the completed manga page as an OpenCV BGR image (uint8).
        """
        if erased_image is None or erased_image.size == 0 or not blocks:
            return erased_image.copy() if erased_image is not None else np.zeros((1, 1, 3), dtype=np.uint8)

        cfg = StyleConfig.from_dict(style_config) if isinstance(style_config, dict) else (style_config or StyleConfig())
        h_img, w_img = erased_image.shape[:2]

        qr_regions = []
        try:
            # Only scan for QR regions if at least one block has a square-ish badge aspect ratio
            has_qr_candidate = False
            for b_cand in blocks:
                bx, by, bw, bh = b_cand.to_pixel_rect(w_img, h_img)
                if bw >= 16 and bh >= 16 and bw <= int(w_img * 0.45) and bh <= int(h_img * 0.45):
                    asp = bw / float(max(1, bh))
                    if 0.65 <= asp <= 1.50 and not getattr(b_cand, "line_colors", None):
                        has_qr_candidate = True
                        break
            if has_qr_candidate:
                img_digest = hashlib.blake2b(
                    np.ascontiguousarray(erased_image).view(np.uint8),
                    digest_size=16,
                ).digest()
                img_sig = (h_img, w_img, img_digest)
                with TypographyEngine._QR_CACHE_LOCK:
                    cached_qr = list(TypographyEngine._LAST_QR_REGIONS) if TypographyEngine._LAST_QR_SIG == img_sig else None
                if cached_qr is not None:
                    qr_regions = cached_qr
                else:
                    det = cv2.QRCodeDetector()
                    ok, decoded_info, points, _ = det.detectAndDecodeMulti(erased_image)
                    if ok and points is not None and len(points) > 0:
                        from app.core.ocr.qr_filter import QRCodeFilter
                        filt = QRCodeFilter()
                        for idx_p, pts in enumerate(points):
                            dec = decoded_info[idx_p] if idx_p < len(decoded_info) else ""
                            reg = filt._build_region("qrcode", pts, w_img, h_img, dec)
                            if reg:
                                qr_regions.append(reg)
                    with TypographyEngine._QR_CACHE_LOCK:
                        TypographyEngine._LAST_QR_SIG = img_sig
                        TypographyEngine._LAST_QR_REGIONS = list(qr_regions)
        except Exception:
            qr_regions = []

        rgb_img = cv2.cvtColor(erased_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img).convert("RGBA")

        speaker_color_map = self._build_page_speaker_color_map(blocks)

        from app.core.pipeline.utils import is_block_ignored_interjection, is_block_ignored_onomatopoeia
        skip_interj = bool(getattr(cfg, "skip_interjections", True))
        scale_val = max(0.1, float(cfg.font_size_scale))
        eff_min = float(cfg.min_font_size)
        base_max_fs = float(getattr(cfg, "max_font_size", 72) or 72)
        min_img_dim = float(max(1, min(w_img, h_img)))
        # Scale default max_font_size proportionally on high-res (>1400px short-edge) scans
        # so 4K/6K dialogue and shouting bubbles are never crushed to 72px.
        res_scale = (min_img_dim / 1200.0) if (min_img_dim > 1400.0 and base_max_fs >= 60.0) else 1.0
        hard_max = max(eff_min, base_max_fs * res_scale)
        auto_ls = getattr(cfg, "auto_line_spacing", True)
        auto_emphasis = bool(getattr(cfg, "auto_emphasis_style", True))
        emphasis_font_cfg = str(getattr(cfg, "emphasis_font_family", "思源黑体特粗") or "").strip()

        # Safely expand tight dialogue boxes into enclosing white speech-bubble interiors
        if bool(cfg.auto_fit_font_size):
            expanded_rects, bubble_sibling_groups = self.expand_blocks_into_bubble_interior(
                erased_image, blocks, return_groups=True
            )
        else:
            expanded_rects, bubble_sibling_groups = {}, []

        prepared_items: List[Dict[str, Any]] = []
        for blk_idx, block in enumerate(blocks):
            text = block.translated_text or block.original_text
            if not text or not text.strip():
                continue

            if is_block_ignored_onomatopoeia(block, cfg.onomatopoeia_mode):
                continue
            if is_block_ignored_interjection(block, skip_interj):
                continue

            orig_x, orig_y, orig_w, orig_h = block.to_pixel_rect(w_img, h_img)
            if blk_idx in expanded_rects and block.font_size_override is None:
                x, y, w, h = expanded_rects[blk_idx]
                is_expanded = True
            else:
                x, y, w, h = orig_x, orig_y, orig_w, orig_h
                is_expanded = False
            if w <= 4 or h <= 4:
                continue

            if qr_regions:
                cx_check = x + w / 2.0
                cy_check = y + h / 2.0
                is_over_qr = False
                for qreg in qr_regions:
                    qx1, qy1, qx2, qy2 = qreg.bbox
                    if qx1 <= cx_check <= qx2 and qy1 <= cy_check <= qy2:
                        is_over_qr = True
                        break
                    ix1 = max(x, qx1)
                    iy1 = max(y, qy1)
                    ix2 = min(x + w, qx2)
                    iy2 = min(y + h, qy2)
                    if ix2 > ix1 and iy2 > iy1:
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        if (inter_area / float(w * h)) > 0.60:
                            is_over_qr = True
                            break
                if is_over_qr:
                    continue

            effective_angle, is_rotated = _resolve_block_rotation(block, float(orig_w), float(orig_h))

            cx = x + w / 2.0
            cy = y + h / 2.0

            poly = block.to_pixel_polygon(w_img, h_img) if hasattr(block, "to_pixel_polygon") else None
            if is_rotated and poly and len(poly) >= 4:
                pts = np.array(poly, dtype=np.float32)
                s1 = float(np.linalg.norm(pts[1] - pts[0]))
                s2 = float(np.linalg.norm(pts[3] - pts[0]))
                if block.direction == TextDirection.HORIZONTAL.value or (block.direction != TextDirection.VERTICAL.value and w >= h):
                    L = max(s1, s2)
                    H = min(s1, s2)
                elif block.direction == TextDirection.VERTICAL.value or (block.direction != TextDirection.HORIZONTAL.value and h > w * 1.5):
                    L = min(s1, s2)
                    H = max(s1, s2)
                else:
                    L, H = s1, s2
                cx = float(np.mean(pts[:, 0]))
                cy = float(np.mean(pts[:, 1]))
                if L < 4 or H < 4:
                    L, H = float(w), float(h)
            elif is_rotated:
                abs_a = abs(effective_angle) % 180.0
                if abs_a > 90.0:
                    abs_a = 180.0 - abs_a
                rad = math.radians(abs_a)
                cos_a, sin_a = math.cos(rad), math.sin(rad)
                raw_denom = cos_a * cos_a - sin_a * sin_a
                diag = math.sqrt(w * w + h * h)
                if abs(raw_denom) > 0.25:
                    l_est = (w * cos_a - h * sin_a) / raw_denom
                    h_est = (h * cos_a - w * sin_a) / raw_denom
                    if l_est >= 10.0 and h_est >= 10.0:
                        L = min(diag, l_est)
                        H = min(diag, h_est)
                    else:
                        L = max(10.0, diag * 0.85)
                        H = max(10.0, float(min(w, h)))
                else:
                    L = max(10.0, diag * 0.85)
                    H = max(10.0, float(min(w, h)))
            else:
                L, H = float(w), float(h)

            text_is_cjk = LineBreaker.is_cjk(text)
            orig_txt = getattr(block, "original_text", "") or ""
            orig_hanzi_kana = sum(1 for c in orig_txt if ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u30ff'))
            orig_has_kana = any('\u3040' <= c <= '\u30ff' for c in orig_txt)
            orig_horiz_script = sum(1 for c in orig_txt if ('a' <= c <= 'z' or 'A' <= c <= 'Z' or '\uac00' <= c <= '\ud7af'))
            orig_is_horizontal_script = (orig_horiz_script >= 2 and orig_hanzi_kana <= max(1, int(orig_horiz_script * 0.1)))
            eff_h, eff_w = (H, L) if is_rotated else (orig_h, orig_w)
            box_is_tall = eff_h > eff_w * 1.5
            orig_line_cnt = max(
                int(getattr(block, "line_count", 1) or 1),
                len([ln for ln in orig_txt.splitlines() if ln.strip()])
            )
            if block.direction == TextDirection.VERTICAL.value:
                is_vertical = text_is_cjk
            elif block.direction == TextDirection.HORIZONTAL.value:
                is_vertical = False
            elif orig_is_horizontal_script:
                is_vertical = False
            elif orig_has_kana and text_is_cjk:
                # Japanese manga bubbles: support both classic tall ovals (h >= w * 1.15)
                # and squarish multi-column bubbles (h >= w * 0.85 with >= 2 vertical columns)
                is_vertical = (eff_h >= eff_w * 1.15) or (
                    block.type == BlockType.BUBBLE.value and orig_line_cnt >= 2 and eff_h >= eff_w * 0.85
                )
            else:
                is_vertical = box_is_tall and text_is_cjk

            box_w_eff = L
            box_h_eff = H

            # Detect multi-speaker dialogue turns (e.g. (Suk) "..." / (Jun) "..." or (锡)「...」 / (俊)「...」)
            # Preserve intentional '\n' for multi-speaker dialogue, distinct paragraphs, and colophon/metadata.
            # Only join '\n' when lines are artificial mid-sentence wraps on a single horizontal CJK speech bubble.
            formatted_text, speaker_turn_count = format_speaker_dialogue(text, block.original_text or "")
            render_text = formatted_text
            if not is_vertical and text_is_cjk and speaker_turn_count < 2 and _should_join_horizontal_cjk_lines(render_text):
                segs = [s.strip() for s in render_text.split("\n") if s.strip()]
                if len(segs) > 1:
                    render_text = "".join(segs)

            font_family = block.font_family_override or cfg.font_family
            is_bold = bool(block.font_bold_override if block.font_bold_override is not None else cfg.font_bold)
            font_loader = lambda fs, ff=font_family: self.get_font(ff, fs)
            char_font_resolver = lambda ch, fs, ff=font_family: self.resolve_char_font(ff, ch, fs)

            evaluator = TypographyLayoutEvaluator(
                font_loader,
                self.line_breaker,
                self.vertical_layout,
                is_bold=is_bold,
                line_spacing=cfg.line_spacing,
                auto_line_spacing=auto_ls,
                speaker_turn_count=speaker_turn_count,
                char_font_resolver=char_font_resolver,
            )

            is_speaker_dialogue = (speaker_turn_count >= 2) or bool(SPEAKER_LINE_RE.match(render_text))
            eff_bubble_shape = "caption" if is_speaker_dialogue else ("expanded" if is_expanded else "rect")
            is_sfx = getattr(block, "type", BlockType.BUBBLE.value) == BlockType.ONOMATOPOEIA.value
            needs_auto_fit = (block.font_size_override is None) and bool(cfg.auto_fit_font_size)
            src_box_w = float(L if is_rotated else orig_w)
            src_box_h = float(H if is_rotated else orig_h)
            est_src_fs, raw_src_fs, is_anchor = (
                _estimate_source_dialogue_size(
                    block=block, w_img=w_img, h_img=h_img,
                    box_w=src_box_w, box_h=src_box_h,
                    is_vertical=is_vertical,
                    orig_is_horizontal_script=orig_is_horizontal_script,
                    hard_max=hard_max,
                )
                if needs_auto_fit else (hard_max, hard_max, False)
            )

            prepared_items.append({
                "blk_idx": blk_idx,
                "block": block,
                "x": x, "y": y, "w": w, "h": h, "cx": cx, "cy": cy,
                "box_w_eff": box_w_eff, "box_h_eff": box_h_eff,
                "is_rotated": is_rotated, "effective_angle": effective_angle,
                "is_vertical": is_vertical, "render_text": render_text,
                "speaker_turn_count": speaker_turn_count, "orig_txt": orig_txt,
                "font_family": font_family, "is_bold": is_bold,
                "font_loader": font_loader, "evaluator": evaluator,
                "eff_bubble_shape": eff_bubble_shape, "is_sfx": is_sfx,
                "needs_auto_fit": needs_auto_fit,
                "est_src_fs": est_src_fs, "raw_src_fs": raw_src_fs, "is_anchor": is_anchor,
                "is_expanded": is_expanded,
                "spacious_boosted": False,
                "is_body_tier": False, "font_size": eff_min,
                "emphasis_level": 0,
                "v_layout": self.vertical_layout,
                "base_line_spacing": float(cfg.line_spacing),
            })

        # Page-level dialogue baseline harmonization: keep calm dialogue blocks uniform
        # while allowing dramatic shouts & emotional bursts to keep their impact size and heavy font.
        anchor_items = [
            it for it in prepared_items
            if it["is_anchor"] and not it["is_sfx"] and it["needs_auto_fit"]
        ]
        has_page_baseline = len(anchor_items) >= 2
        page_baseline_1x = float(np.median([it["est_src_fs"] for it in anchor_items])) if has_page_baseline else 0.0
        # Compare uncapped raw_src_fs against uncapped raw page median (apples-to-apples) for emphasis detection
        page_raw_baseline = float(np.median([it["raw_src_fs"] for it in anchor_items])) if has_page_baseline else 0.0
        page_target_fs = max(eff_min, min(hard_max, page_baseline_1x * scale_val)) if has_page_baseline else 0.0

        # Resolve per-block emphasis style (impact font + tight horizontal spacing for Level 2 shouts) before auto-fit
        for it in prepared_items:
            block = it["block"]
            emp_level = (
                _detect_block_emphasis_level(
                    it["orig_txt"],
                    it["render_text"],
                    it["raw_src_fs"],
                    page_raw_baseline,
                    it["is_sfx"],
                    has_page_baseline,
                )
                if auto_emphasis else 0
            )
            it["emphasis_level"] = emp_level
            if emp_level >= 2 and not it["is_sfx"]:
                if block.font_family_override is None and emphasis_font_cfg and emphasis_font_cfg != "跟随主字体":
                    it["font_family"] = emphasis_font_cfg
                    it["font_loader"] = lambda fs, ff=emphasis_font_cfg: self.get_font(ff, fs)
                    if block.font_bold_override is None:
                        # Native heavy/bold fonts (e.g. NotoSansSC Heavy 900, msyhbd) are crisp without fake-bold blur
                        it["is_bold"] = not self._is_heavy_font(emphasis_font_cfg)
                elif block.font_bold_override is None and not self._is_heavy_font(it["font_family"]):
                    it["is_bold"] = True
                it["base_line_spacing"] = max(1.08, float(cfg.line_spacing) * 0.88)
                ff_cur = it["font_family"]
                it["evaluator"] = TypographyLayoutEvaluator(
                    it["font_loader"],
                    self.line_breaker,
                    self.vertical_layout,
                    is_bold=it["is_bold"],
                    line_spacing=it["base_line_spacing"],
                    auto_line_spacing=auto_ls,
                    speaker_turn_count=it["speaker_turn_count"],
                    char_font_resolver=lambda ch, fs, ff=ff_cur: self.resolve_char_font(ff, ch, fs),
                )

        for it in prepared_items:
            block = it["block"]
            emp_level = it["emphasis_level"]
            if block.font_size_override is not None:
                it["font_size"] = float(block.font_size_override)
            elif not cfg.auto_fit_font_size:
                base_dim = min(it["box_w_eff"], it["box_h_eff"])
                it["font_size"] = max(eff_min, min(hard_max, base_dim * 0.22 * cfg.font_size_scale))
            elif it["is_sfx"] or not has_page_baseline:
                eff_max = hard_max if it["is_sfx"] else min(hard_max, it["est_src_fs"] * max(1.0, scale_val))
                fit_res = self.auto_fit_engine.fit_text(
                    text=it["render_text"],
                    box_w=float(it["box_w_eff"]),
                    box_h=float(it["box_h_eff"]),
                    is_vertical=it["is_vertical"],
                    evaluator=it["evaluator"],
                    font_scale=scale_val,
                    bubble_shape=it["eff_bubble_shape"],
                    min_font_size=eff_min,
                    max_font_size=eff_max,
                )
                it["font_size"] = fit_res.optimal_font_size
            else:
                non_sp = len(re.sub(r"\s+", "", it["orig_txt"]))
                is_large_display = (emp_level >= 1) or ((it["raw_src_fs"] > page_baseline_1x * 1.65) and (non_sp >= 4))
                is_tiny_footnote = (emp_level == 0) and (it["raw_src_fs"] < page_baseline_1x * 0.55) and (non_sp >= 4)
                it["is_body_tier"] = not (is_large_display or is_tiny_footnote)
                if emp_level >= 2:
                    block_target = min(hard_max, max(page_target_fs * 1.32, it["raw_src_fs"] * scale_val * 1.08))
                elif emp_level == 1:
                    block_target = min(hard_max, max(page_target_fs * 1.16, it["raw_src_fs"] * scale_val))
                elif it["is_body_tier"]:
                    block_target = page_target_fs
                    # Spacious big-bubble optical fill boost: prevent large roomy speech bubbles
                    # (especially when Chinese translation is shorter than Japanese or small side
                    # bubbles pull down page_baseline_1x) from rendering tiny text inside a vast
                    # empty oval. Scales monotonically with scale_val and respects est_src_fs.
                    n_tr = len(re.sub(r"\s+", "", it["render_text"] or ""))
                    is_light_bg = True
                    bg_h = (getattr(block, "bg_color_override", None) or getattr(block, "bg_color", None) or "").strip()
                    if bg_h.startswith("#") and len(bg_h) >= 7:
                        try:
                            is_light_bg = (
                                0.299 * int(bg_h[1:3], 16) + 0.587 * int(bg_h[3:5], 16) + 0.114 * int(bg_h[5:7], 16)
                            ) >= 185.0
                        except ValueError:
                            pass
                    is_roomy_container = it["is_expanded"] or (
                        is_light_bg and it["is_vertical"] and n_tr >= 6 and it["box_w_eff"] >= page_baseline_1x * 3.0
                    )
                    if is_roomy_container and n_tr >= 2 and it["est_src_fs"] >= page_baseline_1x * 0.80:
                        cell_k = (
                            self.vertical_layout.char_spacing_ratio * self.vertical_layout.column_spacing_ratio
                            if it["is_vertical"] else it["base_line_spacing"]
                        )
                        px_b, py_b = self.auto_fit_engine.calculate_padding(
                            float(it["box_w_eff"]), float(it["box_h_eff"]), bubble_shape=it["eff_bubble_shape"]
                        )
                        avail_area = max(
                            1.0,
                            max(4.0, float(it["box_w_eff"]) - 2.0 * px_b) * max(4.0, float(it["box_h_eff"]) - 2.0 * py_b),
                        )
                        fill_at_pt = (n_tr * block_target * block_target * cell_k) / avail_area
                        if fill_at_pt < 0.48:
                            want_fs = math.sqrt((0.52 * avail_area) / max(1.0, n_tr * cell_k))
                            cap_fs = min(
                                hard_max,
                                max(block_target, it["est_src_fs"] * (scale_val * 1.38)),
                                block_target * 1.42,
                            )
                            boosted_target = max(block_target, min(want_fs, cap_fs))
                            if boosted_target > block_target + 1.0:
                                block_target = boosted_target
                                it["spacious_boosted"] = True
                else:
                    block_target = min(hard_max, max(eff_min, it["raw_src_fs"] * scale_val))
                fit_res = self.auto_fit_engine.fit_text(
                    text=it["render_text"],
                    box_w=float(it["box_w_eff"]),
                    box_h=float(it["box_h_eff"]),
                    is_vertical=it["is_vertical"],
                    evaluator=it["evaluator"],
                    font_scale=1.0,
                    bubble_shape=it["eff_bubble_shape"],
                    min_font_size=eff_min,
                    max_font_size=block_target,
                )
                it["font_size"] = fit_res.optimal_font_size

        if has_page_baseline:
            body_items = [it for it in prepared_items if it["is_body_tier"]]
            if len(body_items) >= 2:
                body_sizes = [it["font_size"] for it in body_items]
                # Exclude narrow/short single-column or single-line labels that are physically
                # box-clamped from dragging down roomy multi-line speech bubbles on the same page.
                min_roomy_h = max(42.0, page_target_fs * 1.35)
                min_roomy_v = max(56.0, page_baseline_1x * 2.10)
                roomy_sizes = [
                    it["font_size"] for it in body_items
                    if (it["box_w_eff"] >= min_roomy_v if it["is_vertical"] else it["box_h_eff"] >= min_roomy_h)
                ]
                med_body = float(np.median(roomy_sizes if len(roomy_sizes) >= 2 else body_sizes))
                body_cap = med_body * 1.08
                if max(body_sizes) > body_cap + 0.5:
                    re_cap = max(eff_min, body_cap)
                    for it in body_items:
                        if it["spacious_boosted"]:
                            continue
                        if it["font_size"] > re_cap + 0.5:
                            re_fit = self.auto_fit_engine.fit_text(
                                text=it["render_text"],
                                box_w=float(it["box_w_eff"]),
                                box_h=float(it["box_h_eff"]),
                                is_vertical=it["is_vertical"],
                                evaluator=it["evaluator"],
                                font_scale=1.0,
                                bubble_shape=it["eff_bubble_shape"],
                                min_font_size=eff_min,
                                max_font_size=re_cap,
                            )
                            it["font_size"] = re_fit.optimal_font_size

        # Harmonize font size across split vertical sibling columns inside the exact same white bubble
        if bubble_sibling_groups:
            item_by_idx = {it["blk_idx"]: it for it in prepared_items}
            for grp in bubble_sibling_groups:
                grp_items = [
                    item_by_idx[i] for i in grp
                    if i in item_by_idx
                    and item_by_idx[i]["needs_auto_fit"]
                    and item_by_idx[i]["emphasis_level"] <= 1
                ]
                if len(grp_items) >= 2:
                    shared_fs = max(eff_min, min(it["font_size"] for it in grp_items))
                    for it in grp_items:
                        if it["font_size"] > shared_fs + 0.5:
                            re_fit = self.auto_fit_engine.fit_text(
                                text=it["render_text"],
                                box_w=float(it["box_w_eff"]),
                                box_h=float(it["box_h_eff"]),
                                is_vertical=it["is_vertical"],
                                evaluator=it["evaluator"],
                                font_scale=1.0,
                                bubble_shape=it["eff_bubble_shape"],
                                min_font_size=eff_min,
                                max_font_size=shared_fs,
                            )
                            it["font_size"] = re_fit.optimal_font_size

        total_blocks = len(prepared_items)
        for idx, it in enumerate(prepared_items):
            if progress_callback:
                progress_callback(int((idx / max(1, total_blocks)) * 100), f"渲染气泡文字 ({idx+1}/{total_blocks})...")

            block = it["block"]
            x, y, w, h = it["x"], it["y"], it["w"], it["h"]
            cx, cy = it["cx"], it["cy"]
            box_w_eff, box_h_eff = it["box_w_eff"], it["box_h_eff"]
            is_rotated, effective_angle = it["is_rotated"], it["effective_angle"]
            is_vertical = it["is_vertical"]
            render_text = it["render_text"]
            speaker_turn_count = it["speaker_turn_count"]
            font_family, is_bold = it["font_family"], it["is_bold"]
            font_loader = it["font_loader"]
            eff_bubble_shape = it["eff_bubble_shape"]
            font_size = it["font_size"]

            font = self.get_font(font_family, font_size)

            stored_bg_hex = getattr(block, "bg_color_override", None) or getattr(block, "bg_color", None)
            if isinstance(block, dict):
                stored_bg_hex = block.get("bg_color_override") or block.get("bg_color")

            stored_bg_rgb = None
            stored_bg_lum = None
            if stored_bg_hex and isinstance(stored_bg_hex, str):
                s_hex = stored_bg_hex.strip()
                if s_hex.startswith("#") and len(s_hex) >= 7:
                    try:
                        s_r = int(s_hex[1:3], 16)
                        s_g = int(s_hex[3:5], 16)
                        s_b = int(s_hex[5:7], 16)
                        stored_bg_rgb = (s_r, s_g, s_b)
                        stored_bg_lum = 0.299 * s_r + 0.587 * s_g + 0.114 * s_b
                    except ValueError:
                        pass

            sampled_rgb = (255, 255, 255)
            sampled_lum = 255.0
            bx1, by1 = max(0, int(x)), max(0, int(y))
            bx2, by2 = min(w_img, int(x + w)), min(h_img, int(y + h))
            if bx2 > bx1 and by2 > by1:
                crop = erased_image[by1:by2, bx1:bx2]
                sampled_rgb = get_background_color_rgb(crop)
                sampled_lum = 0.299 * sampled_rgb[0] + 0.587 * sampled_rgb[1] + 0.114 * sampled_rgb[2]

            is_stored_dark = (
                (stored_bg_hex and str(stored_bg_hex).strip().lower() == "#000000") or
                (stored_bg_lum is not None and stored_bg_lum < 60.0)
            )
            is_sampled_dark = sampled_lum < 60.0

            if is_stored_dark:
                bg_rgb = stored_bg_rgb if stored_bg_rgb is not None else (0, 0, 0)
                bg_lum = stored_bg_lum if stored_bg_lum is not None else 0.0
            elif is_sampled_dark:
                bg_rgb = sampled_rgb
                bg_lum = sampled_lum
            elif stored_bg_lum is not None and str(stored_bg_hex).strip().upper() != "#FFFFFF":
                bg_rgb = stored_bg_rgb
                bg_lum = stored_bg_lum
            else:
                bg_rgb = sampled_rgb
                bg_lum = sampled_lum

            is_dark_bg_block = is_stored_dark or (bg_lum < 60.0)

            text_color_hex = self._resolve_color_hex(
                block.text_color or "#000000",
                bg_lum,
                is_dark_bg_block,
                cfg,
                text_color_override=block.text_color_override
            )

            r, g, b = self._parse_hex_rgb(text_color_hex)
            fill_alpha = 175 if (block.type == "onomatopoeia" and cfg.onomatopoeia_mode == OnomatopoeiaMode.TRANSPARENT.value) else 255
            fill_rgba = (r, g, b, fill_alpha)

            # Stroke resolution helper
            stroke_mode = block.stroke_mode_override or cfg.stroke_mode
            has_block_sw = block.stroke_width_override is not None
            auto_sw = False if has_block_sw else getattr(cfg, "auto_stroke_width", True)
            sw_param = block.stroke_width_override if has_block_sw else cfg.stroke_width

            def _make_stroke(rgb_tuple: Tuple[int, int, int]) -> Optional[StrokeStyle]:
                if stroke_mode == StrokeMode.AUTO.value:
                    return StrokeRenderer.get_auto_contrast_stroke(
                        rgb_tuple,
                        font_size,
                        bg_rgb=bg_rgb,
                        base_stroke_w=sw_param,
                        auto_stroke_width=auto_sw
                    )
                elif stroke_mode == StrokeMode.MANUAL.value:
                    stroke_hex = block.stroke_color_override or cfg.stroke_color
                    sr, sg, sb = self._parse_hex_rgb(stroke_hex, (255, 255, 255))
                    eff_sw = min(float(sw_param), max(1.6, round(font_size * 0.145, 2))) if auto_sw else float(sw_param)
                    return StrokeStyle(color_rgba=(sr, sg, sb, 217), width=eff_sw)
                return None

            stroke = _make_stroke((r, g, b))

            # Drop shadow
            shadow = StrokeRenderer.get_drop_shadow_params(font_size, enabled=cfg.text_shadow)

            if is_rotated:
                pad_margin = int(font_size * 0.5) + 12
                canvas_w = int(math.ceil(box_w_eff)) + 2 * pad_margin
                canvas_h = int(math.ceil(box_h_eff)) + 2 * pad_margin
                draw_target = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                rel_x, rel_y = float(pad_margin), float(pad_margin)
                draw_box_w, draw_box_h = float(box_w_eff), float(box_h_eff)
            else:
                draw_target = pil_img
                rel_x, rel_y = float(x), float(y)
                draw_box_w, draw_box_h = float(w), float(h)

            raw_line_colors = getattr(block, "line_colors", None) or []
            turns = collapse_color_turns(raw_line_colors) if raw_line_colors else []
            use_multiline_colors = (
                not block.text_color_override
                and cfg.text_color_mode != TextColorMode.CUSTOM.value
                and (len(turns) > 1 or bool(speaker_color_map))
            )

            heavy_primary = self._is_heavy_font(font_family)
            px, py = self.auto_fit_engine.calculate_padding(draw_box_w, draw_box_h, bubble_shape=eff_bubble_shape)
            avail_w = max(4.0, draw_box_w - 2 * px)
            avail_h = max(4.0, draw_box_h - 2 * py)

            if is_vertical:
                v_layout = it["v_layout"]
                # Use the exact same padded available bounds as AutoFitEngine to keep layout parity
                cols, tot_w, tot_h = v_layout.compute_layout(
                    text=render_text,
                    font_size=font_size,
                    box_x=rel_x + px,
                    box_y=rel_y + py,
                    box_w=avail_w,
                    box_h=avail_h,
                    balance=True,
                )
                col_hex_list: List[str] = []
                if use_multiline_colors:
                    v_paragraphs = [p for p in render_text.split("\n") if p.strip()] or [render_text]
                    para_hexes = self._resolve_paragraph_colors(
                        v_paragraphs, block, cfg, speaker_color_map,
                        bg_lum, is_dark_bg_block, text_color_hex,
                        raw_line_colors, turns, use_multiline_colors,
                    )
                    if len(v_paragraphs) == 1 and len(cols) > 1 and len(turns) > 1:
                        col_hex_list = self._distribute_single_para_turn_colors(
                            len(cols), raw_line_colors, bg_lum, is_dark_bg_block, cfg
                        )
                    else:
                        for p, p_hex in zip(v_paragraphs, para_hexes):
                            p_cols = v_layout.wrap_vertical_columns(p, avail_h, font_size, balance=True)
                            col_hex_list.extend([p_hex] * len(p_cols))

                for col_idx, col in enumerate(cols):
                    c_hex = col_hex_list[col_idx] if col_idx < len(col_hex_list) else text_color_hex
                    cr, cg, cb = self._parse_hex_rgb(c_hex, (r, g, b))
                    c_fill_rgba = (cr, cg, cb, fill_alpha)
                    c_stroke = stroke if (cr, cg, cb) == (r, g, b) else _make_stroke((cr, cg, cb))
                    for glyph in col.glyphs:
                        gch = glyph.char
                        cx_g = glyph.x + glyph.offset_x
                        cy_g = glyph.y + glyph.offset_y

                        # Render vertical wave dash ('︴') and missing vertical ellipsis/dash ('︙'/'︱')
                        # by rotating the primary font's native horizontal glyph 90 deg CW for true style & weight parity.
                        rot_src: Optional[str] = None
                        if gch == "︴":
                            if self._font_has_char(font_family, "～"):
                                rot_src = "～"
                            elif self._font_has_char(font_family, "〜"):
                                rot_src = "〜"
                        elif gch == "︙" and not self._font_has_char(font_family, "︙") and self._font_has_char(font_family, "…"):
                            rot_src = "…"
                        elif gch == "︱" and not self._font_has_char(font_family, "︱") and self._font_has_char(font_family, "—"):
                            rot_src = "—"

                        if rot_src is not None:
                            self._render_rotated_glyph_pil(
                                target_image=draw_target,
                                char=rot_src,
                                center_x=cx_g,
                                center_y=cy_g,
                                font=font,
                                fill_rgba=c_fill_rgba,
                                stroke=c_stroke,
                                shadow=shadow,
                                is_bold=is_bold,
                                angle_cw=90.0,
                            )
                            continue

                        glyph_font, is_fb = self.resolve_char_font(font_family, gch, font_size, primary_font=font)
                        eff_bold = is_bold or (is_fb and heavy_primary and not gch.isalnum())
                        try:
                            bb = glyph_font.getbbox(gch)
                            gx = cx_g - (bb[0] + bb[2]) / 2.0
                            gy = cy_g - (bb[1] + bb[3]) / 2.0
                        except Exception:
                            gx = cx_g - font_size * 0.45
                            gy = cy_g - font_size * 0.50
                        StrokeRenderer.render_text_pil(
                            target_image=draw_target,
                            text=gch,
                            x=gx,
                            y=gy,
                            font=glyph_font,
                            fill_rgba=c_fill_rgba,
                            stroke=c_stroke,
                            shadow=shadow,
                            is_bold=eff_bold
                        )
            else:
                char_resolver = lambda ch, fs, ff=font_family: self.resolve_char_font(ff, ch, fs)
                measurer = PilTextMeasurer(font_loader, is_bold=is_bold, char_font_resolver=char_resolver)

                # Resolve per-paragraph / per-line colors when in ORIGINAL color mode without block override
                paragraphs = [p for p in render_text.split("\n") if p] or [render_text]
                para_hexes = self._resolve_paragraph_colors(
                    paragraphs, block, cfg, speaker_color_map,
                    bg_lum, is_dark_bg_block, text_color_hex,
                    raw_line_colors, turns, use_multiline_colors,
                )

                lines: List[str] = []
                line_hex_list: List[str] = []

                for para, para_hex in zip(paragraphs, para_hexes):
                    for wl in self.line_breaker.wrap_text(para, avail_w, font_size, measurer, balance=True):
                        lines.append(wl)
                        line_hex_list.append(para_hex)

                # If there was only 1 paragraph wrapped into multiple lines and raw_line_colors has multiple turns
                if use_multiline_colors and len(paragraphs) == 1 and len(lines) > 1 and len(turns) > 1:
                    line_hex_list = self._distribute_single_para_turn_colors(
                        len(lines), raw_line_colors, bg_lum, is_dark_bg_block, cfg
                    )

                eff_line_spacing = compute_smart_line_spacing(
                    len(lines),
                    font_size,
                    avail_h,
                    base_spacing=it["base_line_spacing"],
                    auto_enabled=auto_ls
                )
                line_h = font_size * eff_line_spacing
                tot_h = len(lines) * line_h
                start_y = rel_y + (draw_box_h - tot_h) / 2.0

                # Multi-speaker dialogue blocks (e.g. (Suk)... / (Jun)...) or [Yuna] narration blocks are left-aligned
                is_left_aligned_dialogue = (speaker_turn_count >= 2) or bool(SPEAKER_LINE_RE.match(render_text))

                for i, line in enumerate(lines):
                    clean_line = _strip_variation_selectors(line)
                    line_w = measurer.measure_width(clean_line, font_size)
                    if is_left_aligned_dialogue:
                        line_x = rel_x + px
                    else:
                        line_x = rel_x + (draw_box_w - line_w) / 2.0
                    line_y = start_y + i * line_h

                    l_hex = line_hex_list[i] if i < len(line_hex_list) else text_color_hex
                    lr, lg, lb = self._parse_hex_rgb(l_hex, (r, g, b))
                    l_fill_rgba = (lr, lg, lb, fill_alpha)
                    l_stroke = stroke if (lr, lg, lb) == (r, g, b) else _make_stroke((lr, lg, lb))

                    if any(not self._font_has_char(font_family, ch) for ch in clean_line):
                        runs: List[Tuple[str, Any, bool, bool]] = []
                        for ch in clean_line:
                            ch_font, is_fb = self.resolve_char_font(font_family, ch, font_size, primary_font=font)
                            eff_bold = is_bold or (is_fb and heavy_primary and not ch.isalnum())
                            if runs and runs[-1][1] is ch_font and runs[-1][2] == eff_bold and runs[-1][3] == is_fb:
                                runs[-1] = (runs[-1][0] + ch, ch_font, eff_bold, is_fb)
                            else:
                                runs.append((ch, ch_font, eff_bold, is_fb))
                        try:
                            ref_bb = font.getbbox("国")
                            ref_cy = (ref_bb[1] + ref_bb[3]) / 2.0
                        except Exception:
                            ref_cy = font_size * 0.5
                        cur_x = line_x
                        for seg, seg_font, seg_bold, seg_is_fb in runs:
                            seg_y = line_y
                            if seg_is_fb and seg.strip():
                                try:
                                    s_bb = seg_font.getbbox(seg)
                                    seg_y = line_y + (ref_cy - (s_bb[1] + s_bb[3]) / 2.0)
                                except Exception:
                                    pass
                            StrokeRenderer.render_text_pil(
                                target_image=draw_target,
                                text=seg,
                                x=cur_x,
                                y=seg_y,
                                font=seg_font,
                                fill_rgba=l_fill_rgba,
                                stroke=l_stroke,
                                shadow=shadow,
                                is_bold=seg_bold
                            )
                            cur_x += _measure_font_advance(seg_font, seg, font_size)
                    else:
                        StrokeRenderer.render_text_pil(
                            target_image=draw_target,
                            text=clean_line,
                            x=line_x,
                            y=line_y,
                            font=font,
                            fill_rgba=l_fill_rgba,
                            stroke=l_stroke,
                            shadow=shadow,
                            is_bold=is_bold
                        )

            if is_rotated:
                rotated_layer = draw_target.rotate(
                    -effective_angle,
                    resample=Image.Resampling.BICUBIC,
                    expand=True
                )
                paste_x = int(round(cx - rotated_layer.width / 2.0))
                paste_y = int(round(cy - rotated_layer.height / 2.0))
                pil_img.paste(rotated_layer, (paste_x, paste_y), rotated_layer)

        res_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGBA2BGR)

        if progress_callback:
            progress_callback(100, "文字渲染完成")

        return res_bgr
