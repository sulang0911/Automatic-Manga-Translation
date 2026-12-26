"""
app/core/inpaint/color_analyzer.py
Analyzes speech bubble perimeter pixels, background luminance uniformity,
and extracts binary text masks, per-block text colors, and per-line multi-speaker colors.
"""
from typing import Tuple, List, Optional, Any
import cv2
import numpy as np


def get_background_color_rgb(crop: np.ndarray) -> Tuple[int, int, int]:
    """
    Samples perimeter border pixels of a cropped image (BGR)
    and returns the median background color as an (R, G, B) tuple.
    """
    if crop is None or crop.size == 0:
        return (255, 255, 255)

    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return (255, 255, 255)

    border_pixels: List[np.ndarray] = []
    border_pixels.extend(crop[0, :])
    border_pixels.extend(crop[h - 1, :])
    if h > 2:
        border_pixels.extend(crop[1:h - 1, 0])
        border_pixels.extend(crop[1:h - 1, w - 1])

    border_arr = np.array(border_pixels)
    if len(border_arr) == 0:
        return (255, 255, 255)

    median_val = np.median(border_arr, axis=0)
    if np.ndim(median_val) == 0:
        v = int(median_val)
        return (v, v, v)
    median_bgr = median_val.astype(int)
    b, g, r = int(median_bgr[0]), int(median_bgr[1]), int(median_bgr[2])
    return (r, g, b)


def get_background_color_hex(crop: np.ndarray) -> str:
    """Returns the median perimeter background color as an uppercase #RRGGBB hex string."""
    r, g, b = get_background_color_rgb(crop)
    return f"#{r:02X}{g:02X}{b:02X}"


def is_background_uniform(crop: np.ndarray, std_thresh: float = 16.0) -> bool:
    """
    Determines whether the background around a text block is solid/uniform
    by checking the standard deviation of perimeter luminance AND verifying
    that the interior background is not a multi-tone 3D/textured scene.
    """
    if crop is None or crop.size == 0:
        return True
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return True

    border_pixels: List[np.ndarray] = []
    border_pixels.extend(crop[0, :])
    border_pixels.extend(crop[h - 1, :])
    if h > 2:
        border_pixels.extend(crop[1:h - 1, 0])
        border_pixels.extend(crop[1:h - 1, w - 1])

    border_arr = np.array(border_pixels)
    if len(border_arr) == 0:
        return True

    # ITU-R BT.601 luminance on BGR
    border_gray = 0.299 * border_arr[:, 2] + 0.587 * border_arr[:, 1] + 0.114 * border_arr[:, 0]
    if float(np.std(border_gray)) >= std_thresh:
        return False

    # Check if the crop contains coupled stroked text (both dark < 55 and bright > 180)
    # floating over a non-uniform 3D background
    if crop.ndim == 3 and h >= 10 and w >= 10:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        med_lum = float(np.median(border_gray))
        # Exclude pixels that deviate strongly from median background (i.e. text strokes)
        bg_candidates = gray[np.abs(gray.astype(np.float32) - med_lum) < 35.0]
        if len(bg_candidates) > 20:
            if float(np.std(bg_candidates)) > 9.5:
                return False
            p95, p05 = np.percentile(bg_candidates, [95, 5])
            if float(p95 - p05) > 24.0:
                return False

    return True


def get_stroked_text_mask(
    crop: np.ndarray,
    img_max_dim: Optional[int] = None,
    seed_roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[np.ndarray]:
    """
    Extracts a precise binary mask of stroked/outlined text (e.g. black text with white outline,
    or red/cyan text with white/dark outline) on non-uniform 3D/CG backgrounds.
    Scales morphological coupling, outline enclosure, and outer-glow dilation proportionally
    with page resolution (img_max_dim) and measured halo falloff width.
    Ignores background objects (metal pipes, glowing lights, SFX burst lines) that lack coupled glyph cores.
    Returns None if the crop does not exhibit coupled stroked text.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark = (gray < 68).astype(np.uint8) * 255
    bright = (gray > 165).astype(np.uint8) * 255

    # Detect high-saturation chromatic glyph cores (e.g. red SFX letters or cyan dialogue)
    c_int = crop.astype(np.int32)
    max_c = np.max(c_int, axis=2)
    min_c = np.min(c_int, axis=2)
    sat = max_c - min_c
    chroma_core = ((sat > 75) & (max_c > 125)).astype(np.uint8) * 255

    # Estimate resolution & compact-halo scale; keep spatial scaling bounded on multi-panel 4K spreads
    # so fine stroke masks do not inflate into solid rectangular blobs across adjacent dialogue lines.
    if img_max_dim is not None and img_max_dim > 0:
        s_dim = max(1.0, min(3.2, float(img_max_dim) / 1024.0))
    else:
        s_dim = max(1.0, min(3.2, float(max(crop.shape[:2])) / 650.0))
    white_aa = cv2.bitwise_and((gray > 105).astype(np.uint8) * 255, cv2.bitwise_not(chroma_core))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    halo_only = cv2.morphologyEx(white_aa, cv2.MORPH_TOPHAT, k25)
    dt_w = cv2.distanceTransform(halo_only, cv2.DIST_L2, 3)
    near_d = cv2.dilate(cv2.bitwise_or(dark, chroma_core), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    vals = dt_w[(halo_only > 0) & (near_d > 0)]
    med_hw = float(np.percentile(vals, 85)) if len(vals) > 20 else 2.0
    s_halo = max(1.0, min(3.2, med_hw / 2.2))
    s_eff = min(max(s_dim, s_halo), 3.0)

    couple_k = 7 if s_eff >= 2.0 else 5
    k_couple = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (couple_k, couple_k))
    bright_dil = cv2.dilate(bright, k_couple)

    # Filter out large/thick chromatic background regions (e.g. yellow floor, warm wood, colored walls)
    # so colored scenery behind black+white-outline text does not masquerade as chromatic text strokes.
    text_chroma = chroma_core
    if np.any(chroma_core):
        h_c, w_c = chroma_core.shape
        crop_area = float(h_c * w_c)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(chroma_core)
        erode_k = max(7, min(19, int(round(3.0 * s_dim)) * 2 + 1))
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
        wo_dil = cv2.dilate(cv2.bitwise_and(bright, cv2.bitwise_not(chroma_core)), k_couple)
        text_chroma = np.zeros_like(chroma_core)
        for cid in range(1, n_cc):
            x, y, cw, ch, area = stats[cid]
            touches_border = (x == 0 or y == 0 or x + cw >= w_c or y + ch >= h_c)
            if touches_border and area > crop_area * 0.04:
                continue
            comp_mask = (labels == cid).astype(np.uint8) * 255
            eroded_px = np.count_nonzero(cv2.erode(comp_mask, k_erode))
            if touches_border and eroded_px > area * 0.25:
                continue
            if not touches_border and area > crop_area * 0.08 and eroded_px > area * 0.35:
                if np.count_nonzero(cv2.bitwise_and(comp_mask, wo_dil)) < area * 0.45:
                    continue
            text_chroma[labels == cid] = 255

    # Suppress periodic B&W manga halftone screentone micro-dots on achromatic backgrounds
    # so halftone dots around text don't saturate coupled_dark / seed_zone to 100% coverage.
    dark_for_seed = dark
    if not np.any(text_chroma):
        n_dcc, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(dark)
        dot_s = min(s_dim, 2.0)
        dot_dim = max(3, int(round(3.5 * dot_s)))
        dot_area = max(8, int(round(8.0 * dot_s * dot_s)))
        dot_cids = []
        large_dark = np.zeros_like(dark)
        for cid in range(1, n_dcc):
            cw_d = int(d_stats[cid, cv2.CC_STAT_WIDTH])
            ch_d = int(d_stats[cid, cv2.CC_STAT_HEIGHT])
            area_d = int(d_stats[cid, cv2.CC_STAT_AREA])
            if cw_d <= dot_dim and ch_d <= dot_dim and area_d <= dot_area:
                dot_cids.append(cid)
            else:
                large_dark[d_labels == cid] = 255
        if len(dot_cids) >= 20 and np.any(large_dark):
            prox_r = max(3, int(round(4.0 * dot_s)))
            k_prox = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (prox_r * 2 + 1, prox_r * 2 + 1))
            near_large = cv2.dilate(large_dark, k_prox)
            dark_for_seed = cv2.bitwise_or(large_dark, cv2.bitwise_and(dark, near_large))

    # Anchor glyph stroke seeds to seed_roi (+ small glyph-overhang margin) when called on a
    # wide halo-padded crop so external artwork (eyes, pupils, panel borders) never seeds new text.
    seed_mask: Optional[np.ndarray] = None
    if seed_roi is not None:
        h_c, w_c = gray.shape[:2]
        sx1, sy1, sx2, sy2 = [int(v) for v in seed_roi]
        pad_seed = max(4, min(12, int(round(3.0 * s_dim))))
        seed_mask = np.zeros((h_c, w_c), dtype=np.uint8)
        seed_mask[
            max(0, sy1 - pad_seed):min(h_c, sy2 + pad_seed),
            max(0, sx1 - pad_seed):min(w_c, sx2 + pad_seed),
        ] = 255
        dark_for_seed = cv2.bitwise_and(dark_for_seed, seed_mask)
        text_chroma = cv2.bitwise_and(text_chroma, seed_mask)

    # Coupled dark+bright or chromatic-glyph+bright strokes
    coupled_dark = cv2.bitwise_and(dark_for_seed, bright_dil)
    coupled_chroma = cv2.bitwise_and(text_chroma, bright_dil)

    n_dark = int(np.count_nonzero(coupled_dark))
    n_chroma = int(np.count_nonzero(coupled_chroma))

    if n_dark + n_chroma < 12:
        return None

    # Dark glyph strokes enclosed by bright outlines (black fill + white outline) must not be
    # discarded even when chromatic elements also appear in the crop.
    k_enc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bright_closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, k_enc)
    n_dark_enclosed = int(np.count_nonzero(cv2.bitwise_and(dark_for_seed, bright_closed)))
    n_chroma_enclosed = int(np.count_nonzero(cv2.bitwise_and(text_chroma, bright_closed)))
    has_strong_dark_text = (n_dark >= 40 and n_dark_enclosed >= max(30, int(n_chroma_enclosed * 0.45)))

    if n_chroma > n_dark and n_chroma >= 12 and not has_strong_dark_text:
        # Chromatic-core stroked text (e.g. red SFX letters with white outline on pink glow):
        # Do NOT include dark background pixels outside the glow so inpainting fills with pure glow color
        coupled_bright = cv2.bitwise_and(bright, cv2.dilate(text_chroma, k_couple))
        core_seeds = cv2.bitwise_or(coupled_chroma, coupled_bright)
        s_chr = max(s_dim, s_halo)
        seed_r = max(4, min(8, int(round(3.5 * min(s_chr, 2.2)))))
        k_seed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seed_r * 2 + 1, seed_r * 2 + 1))
        seed_zone = cv2.dilate(core_seeds, k_seed)
        aa_bright = (gray > 120).astype(np.uint8) * 255
        # Catch thin anti-aliased chromatic punctuation (e.g. quotes) near text lines
        line_r = max(16, min(36, int(round(16.0 * s_chr))))
        k_line = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (line_r * 2 + 1, line_r * 2 + 1))
        aa_chroma = (
            (sat > 42) & (max_c > 125) & (bright_dil > 0) & (cv2.dilate(core_seeds, k_line) > 0)
        ).astype(np.uint8) * 255
        stroke_mask = cv2.bitwise_or(text_chroma, cv2.bitwise_or(aa_chroma, cv2.bitwise_and(aa_bright, seed_zone)))
        halo_r = max(3, min(10, int(round(3.2 * min(s_chr, 3.0)))))
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_r * 2 + 1, halo_r * 2 + 1))
        return cv2.dilate(stroke_mask, k_halo, iterations=1)
    else:
        # Dark-core with white-outline / outer-glow (or white-core with dark-outline) text:
        # Restrict glyph core to true high-contrast strokes/outlines rather than mid-tone scene textures,
        # then extend only where an actual bright outer-glow ramp lifts above local surrounding background.
        dark_dil = cv2.dilate(cv2.bitwise_or(dark_for_seed, text_chroma), k_couple)
        coupled_bright = cv2.bitwise_and(bright, dark_dil)
        if seed_mask is not None:
            coupled_bright = cv2.bitwise_and(coupled_bright, seed_mask)
        core_seeds = cv2.bitwise_or(coupled_dark, cv2.bitwise_or(coupled_bright, coupled_chroma))

        fill_r = max(3, min(5, int(round(2.0 * s_eff))))
        k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fill_r * 2 + 1, fill_r * 2 + 1))
        fill_zone = cv2.dilate(core_seeds, k_fill)
        core_dark = cv2.bitwise_and(dark_for_seed, fill_zone)
        core_bright = cv2.bitwise_and(bright, fill_zone)
        glyph_core = cv2.bitwise_or(core_dark, cv2.bitwise_or(core_bright, text_chroma))

        edge_r = max(2, min(3, int(round(1.5 * min(s_eff, 2.5)))))
        k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_r * 2 + 1, edge_r * 2 + 1))
        mask = cv2.dilate(glyph_core, k_edge)

        # Capture full thick white outlines/halos on high-res manga scans (up to ~56px on 6K-8K)
        # by following bright outline pixels (>=232) connected to dark glyph cores within a
        # resolution-proportional radius, without flooding into white walls or mid-tone art.
        if np.any(core_dark) and np.any(core_bright):
            s_full = (
                max(1.0, min(6.5, float(img_max_dim) / 1024.0))
                if (img_max_dim is not None and img_max_dim > 0)
                else s_dim
            )
            max_halo_r = max(12.0, min(56.0, 8.5 * s_full))
            dt_dark = cv2.distanceTransform(cv2.bitwise_not(core_dark), cv2.DIST_L2, 3)
            near_halo_bright = ((gray >= 232) & (dt_dark <= max_halo_r)).astype(np.uint8) * 255
            if np.any(near_halo_bright):
                seed_dil = cv2.dilate(
                    cv2.bitwise_or(core_dark, core_bright),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                )
                n_hc, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(near_halo_bright)
                h_c, w_c = gray.shape[:2]
                crop_area_h = float(h_c * w_c)
                attached_halo = np.zeros_like(near_halo_bright)
                attached_outer_halo = np.zeros_like(near_halo_bright)
                for hcid in range(1, n_hc):
                    comp_h = (h_lbl == hcid)
                    if not np.any(comp_h & (seed_dil > 0)):
                        continue
                    hx, hy, hw, hh, harea = [int(v) for v in h_stats[hcid]]
                    touches_outer = (hx == 0 or hy == 0 or hx + hw >= w_c or hy + hh >= h_c)
                    if harea > crop_area_h * 0.65:
                        attached_outer_halo[comp_h & (dt_dark <= max(10.0, 4.5 * s_full))] = 255
                    elif touches_outer and seed_mask is not None:
                        # Bright region exits the padded crop (e.g. white sclera/face/sky):
                        # keep full halo inside seed_roi, cap expansion outside seed_roi.
                        attached_halo[comp_h & (seed_mask > 0)] = 255
                        attached_outer_halo[comp_h & (seed_mask == 0) & (dt_dark <= max(10.0, 2.5 * s_full))] = 255
                    else:
                        attached_halo[comp_h] = 255
                aa_r = max(2, min(12, int(round(1.8 * s_full))))
                if np.any(attached_halo):
                    k_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (aa_r * 2 + 1, aa_r * 2 + 1))
                    mask = cv2.bitwise_or(mask, cv2.dilate(attached_halo, k_aa))
                if np.any(attached_outer_halo):
                    aa_r_ext = max(2, min(4, int(round(0.6 * s_full))))
                    k_aa_ext = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (aa_r_ext * 2 + 1, aa_r_ext * 2 + 1))
                    ext_exp = cv2.dilate(attached_outer_halo, k_aa_ext)
                    if seed_mask is not None:
                        ext_exp[(seed_mask == 0) & (gray < 140)] = 0
                    mask = cv2.bitwise_or(mask, ext_exp)

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        if np.any(core_bright):
            glow_r = max(6, min(9, int(round(3.5 * max(s_halo, min(s_dim, 3.0))))))
            k_glow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (glow_r * 2 + 1, glow_r * 2 + 1))
            near_bright = cv2.dilate(core_bright, k_glow)
            top_k = max(35, min(55, int(round(16.0 * max(s_halo, min(s_dim, 3.0)))) | 1))
            k_top = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (top_k, top_k))
            non_stroke_dark = np.where(core_dark > 0, np.uint8(255), gray)
            bg_true = cv2.erode(non_stroke_dark, k_top)
            glow_lift = (gray.astype(np.int16) - bg_true.astype(np.int16)) >= 15
            extra_glow = ((near_bright > 0) & glow_lift & (gray > 48)).astype(np.uint8) * 255
            if np.any(extra_glow):
                mask = cv2.bitwise_or(mask, cv2.dilate(extra_glow, k5))
        # Close narrow <=3px valleys between adjacent glyph outlines without expanding outer borders
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        return mask


def get_text_mask(crop: np.ndarray, bg_bgr: Tuple[int, int, int], threshold: int = 20) -> np.ndarray:
    """
    Generates a binary text mask (255 = text stroke, 0 = background)
    by computing maximum channel color deviation against background.
    Preserves chromatic edges (e.g. red/pink text on white backgrounds)
    that are lost in simple grayscale conversion.
    """
    if crop is None or crop.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    diff = np.abs(crop.astype(np.int32) - np.array(bg_bgr, dtype=np.int32))
    max_diff = np.max(diff, axis=2).astype(np.uint8)
    _, thresh = cv2.threshold(max_diff, threshold, 255, cv2.THRESH_BINARY)
    return thresh


def _classify_color_family(hex_color: str) -> str:
    """Classifies a #RRGGBB hex string into a perceptual color family for turn grouping."""
    if not hex_color or len(hex_color) < 7 or not hex_color.startswith("#"):
        return "achromatic"
    try:
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
    except ValueError:
        return "achromatic"

    max_c = max(r, g, b)
    min_c = min(r, g, b)
    sat = max_c - min_c
    if sat < 40:
        return "light" if max_c > 128 else "dark"

    if r - max(g, b) >= 25:
        return "red"
    if r > 140 and g > 110 and min(r, g) - b >= 35:
        return "yellow"
    if b - g >= 25 and r - g >= 20:
        return "purple"
    if b - r >= 25 and b - g >= 10:
        return "blue"
    if min(g, b) - r >= 25 and (g - b) < 35:
        return "cyan"
    if g - r >= 20 and g >= b - 9:
        return "green"
    return "other"


def _extract_dominant_chroma_hex(
    sample: np.ndarray,
    chroma_mask: np.ndarray,
    sat: np.ndarray,
    has_bright_outline: bool = True
) -> str:
    """
    Extracts the dominant chromatic glyph color from chroma_mask by clustering pixels into
    hue families so multi-colored crops never average complementary hues into gray,
    and de-bleeds JPEG white-outline anti-aliasing when present.
    """
    b_vals = sample[:, :, 0][chroma_mask].astype(np.int32)
    g_vals = sample[:, :, 1][chroma_mask].astype(np.int32)
    r_vals = sample[:, :, 2][chroma_mask].astype(np.int32)
    s_vals = sat[chroma_mask].astype(np.int32)

    red_m = (r_vals - np.maximum(g_vals, b_vals)) >= 25
    yellow_m = (r_vals > 140) & (g_vals > 110) & (np.minimum(r_vals, g_vals) - b_vals >= 35) & (~red_m)
    purple_m = (b_vals - g_vals >= 25) & (r_vals - g_vals >= 20) & (~red_m)
    blue_m = (b_vals - r_vals >= 25) & (b_vals - g_vals >= 10) & (~purple_m)
    cyan_m = (np.minimum(g_vals, b_vals) - r_vals >= 25) & ((g_vals - b_vals) < 35) & (b_vals - g_vals < 10) & (~yellow_m) & (~purple_m)
    green_m = (g_vals - r_vals >= 20) & (g_vals >= b_vals - 9) & (~yellow_m) & (~cyan_m)

    families = [
        ("red", red_m),
        ("cyan", cyan_m),
        ("green", green_m),
        ("blue", blue_m),
        ("yellow", yellow_m),
        ("purple", purple_m),
    ]

    best_name = "other"
    best_mask = np.ones_like(s_vals, dtype=bool)
    best_weight = -1
    for name, fmask in families:
        if np.any(fmask):
            weight = int(np.sum(s_vals[fmask]))
            if weight > best_weight:
                best_weight = weight
                best_name = name
                best_mask = fmask

    fam_r = r_vals[best_mask]
    fam_g = g_vals[best_mask]
    fam_b = b_vals[best_mask]
    fam_s = s_vals[best_mask]

    if len(fam_s) > 4:
        thr = np.percentile(fam_s, 70)
        vivid = fam_s >= thr
        r_med = int(np.median(fam_r[vivid]))
        g_med = int(np.median(fam_g[vivid]))
        b_med = int(np.median(fam_b[vivid]))
    else:
        r_med = int(np.median(fam_r))
        g_med = int(np.median(fam_g))
        b_med = int(np.median(fam_b))

    min_med = min(r_med, g_med, b_med)
    if has_bright_outline and min_med >= 35:
        if best_name == "red":
            r_med = min(242, max(205, int(r_med * 1.06)))
            g_med = max(28, min(72, int(g_med * 0.72)))
            b_med = max(28, min(72, int(b_med * 0.72)))
        elif best_name == "cyan":
            r_med = max(14, min(52, int(r_med * 0.65)))
            g_med = min(215, max(172, int(g_med * 1.04)))
            b_med = min(215, max(168, int(b_med * 1.04)))
        elif best_name == "green":
            r_med = max(24, min(68, int(r_med * 0.62)))
            g_med = min(228, max(182, int(g_med * 1.06)))
            b_med = max(96, min(142, int(b_med * 0.72)))
        elif best_name == "blue":
            r_med = max(28, min(72, int(r_med * 0.68)))
            g_med = max(150, min(196, int(g_med * 0.96)))
            b_med = min(246, max(215, int(b_med * 1.08)))

    return f"#{r_med:02X}{g_med:02X}{b_med:02X}"


def analyze_text_color(crop: np.ndarray, bg_bgr: Tuple[int, int, int], dist_thresh: int = 60) -> str:
    if crop is None or crop.size == 0:
        return "#000000"

    h, w = crop.shape[:2]
    sample = crop
    if h > 360 and w > 540:
        sample = cv2.resize(crop, (min(w, 540), min(h, 360)), interpolation=cv2.INTER_AREA)

    if sample.ndim == 3:
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        bright_stroke = (gray > 175).astype(np.uint8)
        dark_stroke = (gray < 52).astype(np.uint8)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        near_bright = cv2.dilate(bright_stroke, k3) > 0
        near_dark = cv2.dilate(dark_stroke, k3) > 0
        near_stroke = near_bright | near_dark

        s_int = sample.astype(np.int32)
        max_c = np.max(s_int, axis=2)
        min_c = np.min(s_int, axis=2)
        sat = max_c - min_c

        bg_arr_3d = np.array(bg_bgr, dtype=np.int32).reshape(1, 1, 3)
        bg_diff = np.max(np.abs(s_int - bg_arr_3d), axis=2)

        chroma_glyph = (sat >= 50) & (max_c >= 120) & near_stroke & (bg_diff > 35)
        black_glyph = (gray < 45) & near_bright
        n_chroma = int(np.sum(chroma_glyph))
        n_black = int(np.sum(black_glyph))

        sample_area = sample.shape[0] * sample.shape[1]
        min_chroma_px = max(12, int(sample_area * 0.005))
        if n_chroma >= min_chroma_px and n_chroma > n_black * 0.65:
            has_bright = int(np.sum(bright_stroke)) >= 8
            return _extract_dominant_chroma_hex(sample, chroma_glyph, sat, has_bright_outline=has_bright)

        if n_black >= max(15, int(sample_area * 0.015)) and n_black >= n_chroma:
            bg_lum = 0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2]
            return "#000000" if bg_lum > 127 else "#FFFFFF"

    pixels = sample.reshape(-1, 3).astype(np.int32)
    bg_arr = np.array(bg_bgr, dtype=np.int32)
    dists = np.sum(np.abs(pixels - bg_arr), axis=1)
    text_mask = dists > dist_thresh

    if np.sum(text_mask) > 8:
        fg_pixels = pixels[text_mask]
        fg_max = np.max(fg_pixels, axis=1)
        fg_min = np.min(fg_pixels, axis=1)
        fg_sat = fg_max - fg_min
        chroma_fg = (fg_sat >= 65) & (fg_max >= 125)
        if np.sum(chroma_fg) >= max(8, int(len(fg_pixels) * 0.25)):
            fake_sample = fg_pixels[chroma_fg].reshape(-1, 1, 3)
            fake_mask = np.ones((fake_sample.shape[0], 1), dtype=bool)
            fake_sat = fg_sat[chroma_fg].reshape(-1, 1)
            return _extract_dominant_chroma_hex(fake_sample, fake_mask, fake_sat, has_bright_outline=False)

        avg_bgr = np.mean(fg_pixels, axis=0).astype(int)
        b, g, r = int(avg_bgr[0]), int(avg_bgr[1]), int(avg_bgr[2])
        if max(r, g, b) - min(r, g, b) < 35:
            bg_lum = 0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2]
            return "#000000" if bg_lum > 127 else "#FFFFFF"
        return f"#{r:02X}{g:02X}{b:02X}"
    else:
        bg_lum = 0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2]
        return "#000000" if bg_lum > 127 else "#FFFFFF"


def extract_line_text_colors(crop: np.ndarray, bg_bgr: Tuple[int, int, int]) -> List[str]:
    """
    Detects horizontal visual text rows inside a block crop and extracts the text color
    for each individual row from top to bottom.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return []

    h, w = crop.shape[:2]
    if h < 12 or w < 12:
        return [analyze_text_color(crop, bg_bgr)]

    if w > 720 or h > 1080:
        scale = min(720.0 / w, 1080.0 / h)
        crop = cv2.resize(
            crop,
            (max(12, int(round(w * scale))), max(12, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA
        )
        h, w = crop.shape[:2]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright = (gray > 175).astype(np.uint8)
    dark = (gray < 52).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_bright = cv2.dilate(bright, k3) > 0
    near_dark = cv2.dilate(dark, k3) > 0

    c_int = crop.astype(np.int32)
    sat = np.max(c_int, axis=2) - np.min(c_int, axis=2)
    max_c = np.max(c_int, axis=2)

    bg_arr_3d = np.array(bg_bgr, dtype=np.int32).reshape(1, 1, 3)
    bg_diff = np.max(np.abs(c_int - bg_arr_3d), axis=2)

    chroma_px = (sat >= 50) & (max_c >= 120) & (near_bright | near_dark) & (bg_diff > 35)
    stroke_px = chroma_px | ((gray < 45) & near_bright)

    row_counts = np.sum(chroma_px, axis=1)
    min_row_px = max(4, int(w * 0.015))
    using_chroma = int(np.sum(row_counts >= min_row_px)) >= 6
    if not using_chroma:
        row_counts = np.sum(stroke_px, axis=1)

    rows: List[Tuple[int, int]] = []
    in_row = False
    start_y = 0
    for y_i, cnt in enumerate(row_counts):
        if cnt >= min_row_px and not in_row:
            in_row = True
            start_y = y_i
        elif cnt < min_row_px and in_row:
            in_row = False
            if y_i - start_y >= 5:
                rows.append((max(0, start_y - 1), min(h, y_i + 1)))
    if in_row and h - start_y >= 5:
        rows.append((max(0, start_y - 1), h))

    # Reject isolated background specks (e.g. small LED icons / skin highlights between lines)
    if using_chroma and len(rows) >= 3:
        row_peaks = [int(np.max(row_counts[ry1:ry2])) for ry1, ry2 in rows]
        row_totals = [int(np.sum(row_counts[ry1:ry2])) for ry1, ry2 in rows]
        ref_peak = float(np.percentile(row_peaks, 75))
        ref_total = float(np.percentile(row_totals, 75))
        filtered = [
            r for r, pk, tot in zip(rows, row_peaks, row_totals)
            if not (tot < ref_total * 0.16 and pk < ref_peak * 0.16)
        ]
        if filtered:
            rows = filtered

    if not rows:
        return [analyze_text_color(crop, bg_bgr)]

    colors: List[str] = []
    for ry1, ry2 in rows:
        row_crop = crop[ry1:ry2, :]
        colors.append(analyze_text_color(row_crop, bg_bgr))
    return colors


def collapse_color_turns(row_colors: List[str]) -> List[str]:
    """
    Collapses consecutive visual row colors belonging to the same perceptual color family
    into speaker-turn colors (e.g. a 3-row green paragraph followed by a 1-row red paragraph -> [green, red]).
    """
    if not row_colors:
        return []
    turns: List[str] = [row_colors[0]]
    prev_fam = _classify_color_family(row_colors[0])
    for c in row_colors[1:]:
        fam = _classify_color_family(c)
        if fam != prev_fam:
            turns.append(c)
            prev_fam = fam
    return turns


def refresh_blocks_text_colors(original_img: Optional[np.ndarray], blocks: Optional[List[Any]]) -> None:
    """
    Refreshes text_color and line_colors for each block directly from original_img.
    Repairs stale cached blocks (e.g. legacy #3CE8F5 values) and populates multi-speaker line_colors.
    """
    if original_img is None or not hasattr(original_img, "shape") or original_img.size == 0 or not blocks:
        return

    h_img, w_img = original_img.shape[:2]
    if h_img <= 0 or w_img <= 0:
        return

    for b in blocks:
        is_dict = isinstance(b, dict)
        xmin_pct = float(b.get("xmin", 0.0) if is_dict else getattr(b, "xmin", 0.0))
        ymin_pct = float(b.get("ymin", 0.0) if is_dict else getattr(b, "ymin", 0.0))
        xmax_pct = float(b.get("xmax", 0.0) if is_dict else getattr(b, "xmax", 0.0))
        ymax_pct = float(b.get("ymax", 0.0) if is_dict else getattr(b, "ymax", 0.0))

        x1 = max(0, min(w_img - 1, int(round((xmin_pct / 100.0) * w_img))))
        y1 = max(0, min(h_img - 1, int(round((ymin_pct / 100.0) * h_img))))
        x2 = max(x1 + 1, min(w_img, int(round((xmax_pct / 100.0) * w_img))))
        y2 = max(y1 + 1, min(h_img, int(round((ymax_pct / 100.0) * h_img))))

        cur_tc = str((b.get("text_color") if is_dict else getattr(b, "text_color", None)) or "").strip()
        cur_lc = b.get("line_colors") if is_dict else getattr(b, "line_colors", None)
        is_legacy_cyan = (cur_tc.upper() == "#3CE8F5")

        # Fast path: if block already has valid non-legacy text_color and populated line_colors, skip heavy CV analysis
        if cur_tc and not is_legacy_cyan and isinstance(cur_lc, list) and len(cur_lc) > 0:
            continue

        crop = original_img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        bg_r, bg_g, bg_b = get_background_color_rgb(crop)
        bg_bgr = (bg_b, bg_g, bg_r)

        line_cols = extract_line_text_colors(crop, bg_bgr)
        dom_col = analyze_text_color(crop, bg_bgr)

        # Update line_colors and repair legacy #3CE8F5 or multi-line chromatic colors
        has_multi_chroma = len({ _classify_color_family(c) for c in line_cols }) > 1
        is_legacy_cyan = cur_tc.upper() == "#3CE8F5"
        is_default_bw_with_chroma = (
            cur_tc.upper() in ("#000000", "#FFFFFF")
            and _classify_color_family(dom_col) not in ("light", "dark", "achromatic")
        )
        should_update_tc = (not cur_tc) or is_legacy_cyan or has_multi_chroma or is_default_bw_with_chroma
        if should_update_tc or not cur_lc:
            eff_lc = line_cols if (should_update_tc or dom_col.upper() == cur_tc.upper()) else [cur_tc]
            if is_dict:
                if should_update_tc:
                    b["text_color"] = dom_col
                b["line_colors"] = eff_lc
            else:
                if should_update_tc:
                    setattr(b, "text_color", dom_col)
                setattr(b, "line_colors", eff_lc)


def dilate_mask(mask: np.ndarray, dilation_pixels: int = 3) -> np.ndarray:
    if dilation_pixels <= 0 or mask is None:
        return mask
    kernel_size = dilation_pixels * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel, iterations=1)


def _strip_exterior_bubble_border_arcs(
    image: np.ndarray,
    tm: np.ndarray,
    px_min: int,
    py_min: int,
    px_max: int,
    py_max: int,
    eff_bgr: np.ndarray,
    poly_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Removes speech-bubble outlines, panel borders, and exterior line art clipped by a text box:
    1) Corner/perimeter arcs whose exterior side differs in color from the bubble fill.
    2) Any border-touching dark contour that continues substantially outside the box (even when
       both sides of the outline are white, e.g. touching white bubbles or white page margins).
    """
    h_img, w_img = image.shape[:2]
    ch_c, cw_c = tm.shape[:2]
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(tm)
    if n_cc <= 1:
        return tm

    border_strip = np.zeros((ch_c, cw_c), dtype=bool)
    m = 2
    border_strip[:m, :] = True
    border_strip[-m:, :] = True
    border_strip[:, :m] = True
    border_strip[:, -m:] = True

    poly_edge: Optional[np.ndarray] = None
    if poly_mask is not None and poly_mask.shape[:2] == (ch_c, cw_c):
        poly_bin = (poly_mask > 0).astype(np.uint8) * 255
        k_pe = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        poly_edge = (poly_bin > 0) & (cv2.erode(poly_bin, k_pe) == 0)

    cleaned = tm.copy()
    max_span_lim = max(ch_c, cw_c) * 0.42
    remaining_border_cids: List[int] = []
    for cid in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in stats[cid]]
        t_left = (cx == 0)
        t_right = (cx + cw >= cw_c)
        t_top = (cy == 0)
        t_bot = (cy + ch >= ch_c)
        comp = (labels == cid)
        touches_rect = (t_left or t_right or t_top or t_bot)
        touches_poly = bool(poly_edge is not None and np.any(comp & poly_edge))
        if not (touches_rect or touches_poly):
            continue
        touches_2adj = (t_left or t_right) and (t_top or t_bot)
        bfrac = float(np.count_nonzero(comp & border_strip)) / max(1, area)
        stripped = False
        if touches_rect and ((touches_2adj and max(cw, ch) <= max_span_lim) or bfrac >= 0.85):
            # Confirm the neighboring exterior pixels outside this touched edge differ from bubble fill
            # so real glyphs touching a tight box edge inside the bubble are never stripped.
            ext_samples = []
            gx1, gy1 = px_min + cx, py_min + cy
            gx2, gy2 = gx1 + cw, gy1 + ch
            if t_top and py_min > 0:
                ext_samples.append(image[max(0, py_min - 3):py_min, max(0, gx1):min(w_img, gx2)].reshape(-1, 3))
            if t_bot and py_max < h_img:
                ext_samples.append(image[py_max:min(h_img, py_max + 3), max(0, gx1):min(w_img, gx2)].reshape(-1, 3))
            if t_left and px_min > 0:
                ext_samples.append(image[max(0, gy1):min(h_img, gy2), max(0, px_min - 3):px_min].reshape(-1, 3))
            if t_right and px_max < w_img:
                ext_samples.append(image[max(0, gy1):min(h_img, gy2), px_max:min(w_img, px_max + 3)].reshape(-1, 3))
            non_empty = [s for s in ext_samples if len(s) > 0]
            if non_empty:
                ext_med = np.median(np.concatenate(non_empty, axis=0), axis=0).astype(np.float32)
                if float(np.max(np.abs(ext_med - eff_bgr))) > 35.0:
                    cleaned[comp] = 0
                    stripped = True
        if not stripped:
            remaining_border_cids.append(cid)

    # Exterior-contour continuity guard: protect speech-bubble outlines and panel borders
    # that cut across the box and continue well outside it (even on white-on-white margins
    # or between touching white speech bubbles).
    if remaining_border_cids and (px_min > 0 or py_min > 0 or px_max < w_img or py_max < h_img):
        pad = min(400, max(96, int(round(0.65 * max(cw_c, ch_c)))))
        wx1, wy1 = max(0, px_min - pad), max(0, py_min - pad)
        wx2, wy2 = min(w_img, px_max + pad), min(h_img, py_max + pad)
        bgr_int = (int(round(eff_bgr[0])), int(round(eff_bgr[1])), int(round(eff_bgr[2])))
        win_tm = get_text_mask(image[wy1:wy2, wx1:wx2], bgr_int, threshold=20)
        _, w_lbl, w_stats, _ = cv2.connectedComponentsWithStats(win_tm)
        lx0, ly0 = px_min - wx1, py_min - wy1
        lx1, ly1 = px_max - wx1, py_max - wy1
        win_h, win_w = win_tm.shape[:2]
        inner_w_lbl = w_lbl[ly0:ly1, lx0:lx1]
        min_reach = max(12, min(48, int(round(0.28 * min(cw_c, ch_c)))))

        for cid in remaining_border_cids:
            comp = (labels == cid)
            w_vals = inner_w_lbl[comp]
            w_pos = w_vals[w_vals > 0]
            if w_pos.size == 0:
                continue
            w_cid = int(np.bincount(w_pos).argmax())
            wx, wy, ww, wh, w_area = [int(v) for v in w_stats[w_cid]]
            in_px = int(np.count_nonzero(inner_w_lbl == w_cid))
            out_px = w_area - in_px
            out_reach = max(lx0 - wx, ly0 - wy, (wx + ww) - lx1, (wy + wh) - ly1)
            out_sides = (
                int(lx0 - wx >= 8)
                + int(ly0 - wy >= 8)
                + int((wx + ww) - lx1 >= 8)
                + int((wy + wh) - ly1 >= 8)
            )
            touches_win_outer = (
                (wx <= 1 and wx1 > 0)
                or (wy <= 1 and wy1 > 0)
                or (wx + ww >= win_w - 1 and wx2 < w_img)
                or (wy + wh >= win_h - 1 and wy2 < h_img)
            )
            if out_reach >= min_reach and (
                out_px >= max(in_px * 1.5, 180)
                or ((touches_win_outer or out_sides >= 2) and out_px >= max(in_px * 0.75, 180))
            ):
                cleaned[comp] = 0

    return cleaned


def extract_coherent_bubble_text_mask(
    image: np.ndarray,
    crop: np.ndarray,
    px_min: int,
    py_min: int,
    px_max: int,
    py_max: int,
    perim_bgr: Tuple[int, int, int],
    poly_mask: Optional[np.ndarray] = None,
    stroked_mask_in_crop: Optional[np.ndarray] = None,
    threshold: int = 20,
    return_details: bool = False,
) -> Any:
    """
    Returns an interior high-contrast text mask for non-uniform/border-grazed coherent bubbles
    when stroked_mask is None, false-triggered only on the bubble outline, or flooded the bubble fill.
    Returns None when the crop is a true stroked/3D scene so stroked_mask remains active.
    When return_details=True, returns (tm_clean, bgr_tuple, border_arcs, is_flat_solid) or None.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return None
    h, w = crop.shape[:2]
    c_f = crop.astype(np.float32)
    perim_arr = np.array(perim_bgr, dtype=np.float32)
    eff_bgr = perim_arr
    eff_dom = float(np.mean(np.max(np.abs(c_f - perim_arr), axis=2) < 32.0))
    is_corner_grazed_white_oval = False

    if h >= 10 and w >= 10:
        iy1, iy2 = max(1, h // 5), min(h - 1, (h * 4) // 5)
        ix1, ix2 = max(1, w // 5), min(w - 1, (w * 4) // 5)
        inner_bgr = np.median(crop[iy1:iy2, ix1:ix2].reshape(-1, 3), axis=0).astype(np.float32)
        inner_dom = float(np.mean(np.max(np.abs(c_f - inner_bgr), axis=2) < 32.0))
        perim_exact = float(np.mean(np.max(np.abs(c_f - perim_arr), axis=2) < 12.0))
        inner_exact = float(np.mean(np.max(np.abs(c_f - inner_bgr), axis=2) < 12.0))
        inner_lum = float(0.299 * inner_bgr[2] + 0.587 * inner_bgr[1] + 0.114 * inner_bgr[0])
        perim_lum = float(0.299 * perim_arr[2] + 0.587 * perim_arr[1] + 0.114 * perim_arr[0])
        # Never let a bright white text outline/halo inside the crop hijack a darker non-white
        # artwork perimeter when stroked text is present, UNLESS the crop is a corner-grazed
        # white oval speech bubble (>= 3 cardinal mid-edge strips white while perimeter median
        # is pulled darker by non-white corners outside the oval).
        is_corner_grazed_white_oval = False
        if inner_lum >= 220.0 and perim_lum < inner_lum - 25.0 and h >= 12 and w >= 12:
            m_t = float(np.median(cv2.cvtColor(crop[:2, w // 3:(2 * w) // 3], cv2.COLOR_BGR2GRAY))) >= 220.0
            m_b = float(np.median(cv2.cvtColor(crop[-2:, w // 3:(2 * w) // 3], cv2.COLOR_BGR2GRAY))) >= 220.0
            m_l = float(np.median(cv2.cvtColor(crop[h // 3:(2 * h) // 3, :2], cv2.COLOR_BGR2GRAY))) >= 220.0
            m_r = float(np.median(cv2.cvtColor(crop[h // 3:(2 * h) // 3, -2:], cv2.COLOR_BGR2GRAY))) >= 220.0
            is_corner_grazed_white_oval = (int(m_t) + int(m_b) + int(m_l) + int(m_r)) >= 3
        halo_hijack = (
            (stroked_mask_in_crop is not None)
            and (inner_lum >= 220.0)
            and (perim_lum < inner_lum - 25.0)
            and not is_corner_grazed_white_oval
        )
        if not halo_hijack and inner_dom >= 0.55 and ((eff_dom < 0.55 and inner_dom > eff_dom + 0.12) or (inner_exact > perim_exact + 0.15)):
            eff_bgr, eff_dom = inner_bgr, inner_dom

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    eff_lum = float(0.299 * eff_bgr[2] + 0.587 * eff_bgr[1] + 0.114 * eff_bgr[0])
    bg_mask = np.abs(gray.astype(np.float32) - eff_lum) < 35.0
    bg_count = int(np.count_nonzero(bg_mask))
    bg_std = float(np.std(gray[bg_mask])) if bg_count > 20 else 99.0

    # Dense bold text inside a solid white speech bubble can occupy 45-58% of a tight OCR box;
    # accept it as a coherent white bubble only when the immediate exterior ring is also solid white.
    dense_white_bubble = False
    if eff_dom < 0.58 and eff_dom >= 0.40 and eff_lum >= 235.0 and bg_std < 9.0:
        h_img, w_img = image.shape[:2]
        pad_r = 8
        rx1, ry1 = max(0, px_min - pad_r), max(0, py_min - pad_r)
        rx2, ry2 = min(w_img, px_max + pad_r), min(h_img, py_max + pad_r)
        ring_img = image[ry1:ry2, rx1:rx2]
        if ring_img.size > 0:
            ring_gray = cv2.cvtColor(ring_img, cv2.COLOR_BGR2GRAY) if ring_img.ndim == 3 else ring_img
            ring_m = np.ones_like(ring_gray, dtype=bool)
            ring_m[py_min - ry1:py_max - ry1, px_min - rx1:px_max - rx1] = False
            ring_vals = ring_gray[ring_m]
            if ring_vals.size > 16 and float(np.mean(ring_vals >= 235)) >= 0.75:
                dense_white_bubble = True

    if (eff_dom < 0.58 and not dense_white_bubble) or bg_std >= 12.0:
        return None

    bgr_tuple = (int(round(eff_bgr[0])), int(round(eff_bgr[1])), int(round(eff_bgr[2])))
    tm = get_text_mask(crop, bgr_tuple, threshold=threshold)
    if poly_mask is not None:
        tm = cv2.bitwise_and(tm, poly_mask)
    tm_clean = _strip_exterior_bubble_border_arcs(
        image, tm, px_min, py_min, px_max, py_max, eff_bgr, poly_mask=poly_mask
    )

    # Strong foreground glyphs inside the bubble (excludes subtle translucent texture ripples)
    strong_diff = np.max(np.abs(crop.astype(np.int32) - np.array(bgr_tuple, dtype=np.int32)), axis=2) > 42
    fg_clean = (tm_clean > 0) & strong_diff
    fg_count = int(np.count_nonzero(fg_clean))
    if fg_count < 8:
        return None

    border_arcs = cv2.bitwise_and(tm, cv2.bitwise_not(tm_clean))
    if bg_count > 20:
        q75, q25 = np.percentile(gray[bg_mask], [75, 25])
        bg_iqr = float(q75 - q25)
        ch_std = float(np.max(np.std(c_f[bg_mask], axis=0)))
    else:
        bg_iqr = 99.0
        ch_std = 99.0
    exact_dom = float(np.mean(np.max(np.abs(c_f - eff_bgr), axis=2) < 15.0))
    is_flat_solid = (
        bg_std < 8.5
        and ch_std < 9.5
        and bg_iqr <= (10.0 if dense_white_bubble else 6.0)
        and exact_dom >= (0.35 if dense_white_bubble else 0.45)
    )

    # Unboxed white-halo text floating over dark/gray/textured artwork must never be hijacked
    # into a solid white flat-fill patch when the exterior ring outside the halo is non-white
    # artwork (and the crop is not a corner-grazed white oval speech bubble).
    if eff_lum >= 225.0 and not is_corner_grazed_white_oval:
        h_img_r, w_img_r = image.shape[:2]
        pad_ext = max(16, min(64, int(round(max(h_img_r, w_img_r) * 0.008))))
        ex1_r, ey1_r = max(0, px_min - pad_ext), max(0, py_min - pad_ext)
        ex2_r, ey2_r = min(w_img_r, px_max + pad_ext), min(h_img_r, py_max + pad_ext)
        ext_roi = image[ey1_r:ey2_r, ex1_r:ex2_r]
        if ext_roi.size > 0:
            ext_gray = cv2.cvtColor(ext_roi, cv2.COLOR_BGR2GRAY) if ext_roi.ndim == 3 else ext_roi
            ext_m = np.ones_like(ext_gray, dtype=bool)
            ext_m[py_min - ey1_r:py_max - ey1_r, px_min - ex1_r:px_max - ex1_r] = False
            ext_vals = ext_gray[ext_m]
            if ext_vals.size > 16 and (
                float(np.mean(ext_vals >= 225)) < 0.65
                or (eff_lum >= 240.0 and float(np.mean((ext_vals >= 95) & (ext_vals <= eff_lum - 12.0))) > 0.22)
            ):
                return None

    def _pack_result():
        return (tm_clean, bgr_tuple, border_arcs, is_flat_solid) if return_details else tm_clean

    if stroked_mask_in_crop is None:
        return _pack_result()

    sm_cov = float(np.count_nonzero(fg_clean & (stroked_mask_in_crop > 0))) / float(fg_count)
    bg_masked = float(np.count_nonzero(bg_mask & (stroked_mask_in_crop > 0))) / float(max(1, bg_count))
    dark_core_px = int(np.count_nonzero(gray < max(2.0, eff_lum - 10.0)))

    flooded_mono_bubble = (bg_masked > 0.55) and ((eff_lum < 68.0 and dark_core_px < 10) or eff_lum > 185.0)
    flat_white_bubble = (eff_lum >= 225.0 and is_flat_solid)
    if sm_cov < 0.50 or flooded_mono_bubble or dense_white_bubble or flat_white_bubble:
        return _pack_result()
    return None


def extract_neural_block_mask(
    text_mask: Optional[np.ndarray],
    img_h: int,
    img_w: int,
    px_min: int,
    py_min: int,
    px_max: int,
    py_max: int,
    poly_mask: Optional[np.ndarray] = None,
    prob_thresh: int = 50,
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Extracts the pixel-level neural text segmentation core for a single active block from CTD's
    compact (or full-res) UNet probability map. Keeps only connected components intersecting
    the block interior (+ small overhang tolerance) so adjacent/ignored blocks are never touched.
    Returns (core_local_uint8, (ex1, ey1, ex2, ey2)) or None when the block has no neural hit.
    """
    if text_mask is None or not hasattr(text_mask, "shape") or text_mask.size == 0:
        return None
    if img_h <= 0 or img_w <= 0 or px_max <= px_min or py_max <= py_min:
        return None

    m_src = text_mask[:, :, 0] if text_mask.ndim == 3 else text_mask
    mh, mw = m_src.shape[:2]
    s_full = max(1.0, min(6.5, float(max(img_h, img_w)) / 1024.0))
    ov_max = max(6, int(round(3.5 * s_full)))
    ex1, ey1 = max(0, px_min - ov_max), max(0, py_min - ov_max)
    ex2, ey2 = min(img_w, px_max + ov_max), min(img_h, py_max + ov_max)
    roi_w, roi_h = ex2 - ex1, ey2 - ey1
    if roi_w <= 0 or roi_h <= 0:
        return None

    if mh == img_h and mw == img_w:
        prob_roi = m_src[ey1:ey2, ex1:ex2]
    else:
        sx = float(mw) / float(img_w)
        sy = float(mh) / float(img_h)
        M_fwd = np.array([[1.0 / sx, 0.0, -float(ex1)], [0.0, 1.0 / sy, -float(ey1)]], dtype=np.float32)
        prob_roi = cv2.warpAffine(
            m_src, M_fwd, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    n_bin = (prob_roi >= prob_thresh).astype(np.uint8) * 255
    if not np.any(n_bin):
        return None

    in_box = np.zeros((roi_h, roi_w), dtype=np.uint8)
    bx0, by0 = px_min - ex1, py_min - ey1
    bx1, by1 = px_max - ex1, py_max - ey1
    if poly_mask is not None and poly_mask.shape[:2] == (py_max - py_min, px_max - px_min):
        in_box[by0:by1, bx0:bx1] = (poly_mask > 0).astype(np.uint8) * 255
        ov = max(2, int(round(1.5 * s_full)))
        in_box = cv2.dilate(in_box, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ov * 2 + 1, ov * 2 + 1)))
    else:
        ov = max(2, int(round(1.5 * s_full)))
        in_box[
            max(0, by0 - ov):min(roi_h, by1 + ov),
            max(0, bx0 - ov):min(roi_w, bx1 + ov),
        ] = 255

    if not np.any(cv2.bitwise_and(n_bin, in_box)):
        return None

    n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(n_bin)
    core = np.zeros_like(n_bin)
    for cid in range(1, n_cc):
        comp = (lbl == cid)
        if np.any(comp & (in_box > 0)):
            core[comp] = 255

    if not np.any(core):
        return None
    return core, (ex1, ey1, ex2, ey2)


def expand_neural_inpaint_mask(
    image: np.ndarray,
    neural_core_page: np.ndarray,
    active_boxes_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Expands the merged page-level CTD neural text core into a ready-to-inpaint mask:
    1) Resolution-adaptive base dilation covering upsampling & thin anti-aliased glyph edges.
    2) Bounded pure-white outline/halo capture (gray >= 232) connected to neural strokes,
       refusing to flood into open white art/sclera/margins and guarding external dark line art.
    3) Subtle outer-glow fringe expansion outward from neural strokes for soft CG text glows.
    Operates per spatial ROI so high-res 6K-8K pages stay fast and low-memory.
    """
    h_img, w_img = image.shape[:2]
    out_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    if neural_core_page is None or not np.any(neural_core_page):
        return out_mask

    s_full = max(1.0, min(6.5, float(max(h_img, w_img)) / 1024.0))
    base_dil = max(3, min(14, int(round(2.0 * s_full))))
    max_halo_r = max(24.0, min(56.0, 9.0 * s_full))
    aa_r = max(2, min(10, int(round(1.5 * s_full))))
    dark_aa_r = min(2, aa_r)
    pad = int(round(max_halo_r)) + aa_r + 16

    k_base = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (base_dil * 2 + 1, base_dil * 2 + 1))
    k_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (aa_r * 2 + 1, aa_r * 2 + 1))
    k_dark_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dark_aa_r * 2 + 1, dark_aa_r * 2 + 1))
    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    sc = 8 if max(h_img, w_img) > 1536 else 1
    if sc > 1:
        sw, sh = max(1, (w_img + sc - 1) // sc), max(1, (h_img + sc - 1) // sc)
        sm = (cv2.resize(neural_core_page, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
        k_g = max(3, (pad // sc) * 2 + 1)
        sm_d = cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_RECT, (k_g, k_g)))
        n_rc, _, r_stats, _ = cv2.connectedComponentsWithStats(sm_d)
        rois = [
            (
                max(0, int(r_stats[rcid, cv2.CC_STAT_LEFT]) * sc - pad),
                max(0, int(r_stats[rcid, cv2.CC_STAT_TOP]) * sc - pad),
                min(w_img, (int(r_stats[rcid, cv2.CC_STAT_LEFT]) + int(r_stats[rcid, cv2.CC_STAT_WIDTH])) * sc + pad),
                min(h_img, (int(r_stats[rcid, cv2.CC_STAT_TOP]) + int(r_stats[rcid, cv2.CC_STAT_HEIGHT])) * sc + pad),
            )
            for rcid in range(1, n_rc)
        ]
    else:
        nz_y, nz_x = np.nonzero(neural_core_page)
        rois = [(
            max(0, int(nz_x.min()) - pad),
            max(0, int(nz_y.min()) - pad),
            min(w_img, int(nz_x.max()) + pad + 1),
            min(h_img, int(nz_y.max()) + pad + 1),
        )]

    for x1, y1, x2, y2 in rois:
        core_roi = neural_core_page[y1:y2, x1:x2]
        if not np.any(core_roi):
            continue
        roi_bgr = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
        roi_h, roi_w = gray.shape[:2]
        box_roi = active_boxes_mask[y1:y2, x1:x2] if active_boxes_mask is not None else None
        base_mask = cv2.dilate(core_roi, k_base)
        mask = base_mask.copy()

        # 1. Bounded pure-white outline/halo capture connected to neural text strokes
        dt_core = cv2.distanceTransform(cv2.bitwise_not(core_roi), cv2.DIST_L2, 3)
        near_bright = ((gray >= 232) & (dt_core <= max_halo_r)).astype(np.uint8) * 255
        if np.any(near_bright):
            escape_ring = ((gray >= 232) & (dt_core > max_halo_r) & (dt_core <= max_halo_r + 6.0)).astype(np.uint8) * 255
            esc_dil = cv2.dilate(escape_ring, k3) if np.any(escape_ring) else None
            esc_lim = max(40, int(round(12.0 * s_full)))
            n_hc, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(near_bright)
            halo = np.zeros_like(near_bright)
            for hcid in range(1, n_hc):
                hx, hy, hw, hh, harea = [int(v) for v in h_stats[hcid]]
                if harea < 16:
                    continue
                comp_h = (h_lbl == hcid)
                if not np.any(comp_h & (base_mask > 0)):
                    continue
                touches_outer = (hx == 0 or hy == 0 or hx + hw >= roi_w or hy + hh >= roi_h)
                if touches_outer:
                    continue
                esc_touch = int(np.count_nonzero((esc_dil > 0) & comp_h)) if esc_dil is not None else 0
                if esc_touch > esc_lim:
                    # Halo touches an open white area (e.g. upper white wall): cap reach cleanly
                    halo[comp_h & (dt_core <= max(10.0, 4.5 * s_full))] = 255
                else:
                    halo[comp_h] = 255

            if np.any(halo):
                halo_dil = cv2.dilate(halo, k_aa)
                # Guard sharp dark line art (bubble outlines, pupils, eyelids) outside base_mask:
                # only allow at most 2px AA fringe into dark (<140) pixels, and 0px into dark art outside box_roi.
                halo_dark_ok = cv2.dilate(halo, k_dark_aa)
                halo_dil[(base_mask == 0) & (gray < 140) & (halo_dark_ok == 0)] = 0
                if box_roi is not None:
                    halo_dil[(box_roi == 0) & (base_mask == 0) & (gray < 110) & (halo_dark_ok == 0)] = 0
                mask = cv2.bitwise_or(mask, halo_dil)

        # 2. Soft Gaussian outer-glow fringe outward from neural text (e.g. CG/manhwa glowing captions)
        glow_r = max(4, min(10, int(round(2.5 * min(s_full, 3.5)))))
        k_glow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (glow_r * 2 + 1, glow_r * 2 + 1))
        near_glow = cv2.dilate(mask, k_glow)
        top_k = max(31, min(55, int(round(14.0 * min(s_full, 3.5))) | 1))
        k_top = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (top_k, top_k))
        non_core_gray = np.where(core_roi > 0, np.uint8(255), gray)
        bg_low = cv2.erode(non_core_gray, k_top)
        soft_glow = (
            (near_glow > 0)
            & (mask == 0)
            & (gray > 140)
            & (gray < 232)
            & ((gray.astype(np.int16) - bg_low.astype(np.int16)) >= 20)
        ).astype(np.uint8) * 255
        if np.any(soft_glow):
            mask = cv2.bitwise_or(mask, cv2.dilate(soft_glow, k5))

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        out_mask[y1:y2, x1:x2] = cv2.bitwise_or(out_mask[y1:y2, x1:x2], mask)

    return out_mask
