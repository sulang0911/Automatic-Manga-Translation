import cv2
import math
import numpy as np
from typing import List, Dict, Any, Optional

def get_background_color_rgb(crop: np.ndarray) -> List[int]:
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return [255, 255, 255]
    border_pixels = []
    border_pixels.extend(crop[0, :])
    border_pixels.extend(crop[h - 1, :])
    if h > 2:
        border_pixels.extend(crop[1:h - 1, 0])
        border_pixels.extend(crop[1:h - 1, w - 1])
    border_pixels = np.array(border_pixels)
    if len(border_pixels) == 0:
        return [255, 255, 255]
    median_color = np.median(border_pixels, axis=0).astype(int)
    return [int(c) for c in median_color]

def get_text_mask(crop: np.ndarray, bg_color: List[int], threshold: int = 20) -> np.ndarray:
    if crop is None or crop.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    diff = np.abs(crop.astype(np.int32) - np.array(bg_color, dtype=np.int32))
    max_diff = np.max(diff, axis=2).astype(np.uint8)
    _, thresh = cv2.threshold(max_diff, threshold, 255, cv2.THRESH_BINARY)
    return thresh

def dilate_mask(mask: np.ndarray, dilation_pixels: int = 4) -> np.ndarray:
    if dilation_pixels <= 0:
        return mask
    kernel_size = dilation_pixels * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel, iterations=1)

def blend_inpainted_image(original_img: np.ndarray, inpainted_img: np.ndarray, mask: np.ndarray, feather_radius: int = 4) -> np.ndarray:
    if original_img is None:
        return None
    if inpainted_img is None or mask is None or not np.any(mask):
        return original_img.copy() if original_img is not None else None
    if feather_radius <= 0:
        result = original_img.copy()
        result[mask > 0] = inpainted_img[mask > 0]
        return result

    h_img, w_img = original_img.shape[:2]
    # Bound float32 blending strictly to the active mask bounding box (+ feather margin)
    # Outside this padded box, GaussianBlur of mask is 0.0 and output is 100% original_img.
    nz_y, nz_x = np.nonzero(mask)
    if len(nz_y) == 0:
        return original_img.copy()
    pad = feather_radius * 3 + 2
    y1 = max(0, int(nz_y.min()) - pad)
    y2 = min(h_img, int(nz_y.max()) + pad + 1)
    x1 = max(0, int(nz_x.min()) - pad)
    x2 = min(w_img, int(nz_x.max()) + pad + 1)

    orig_roi = original_img[y1:y2, x1:x2]
    inp_roi = inpainted_img[y1:y2, x1:x2]
    mask_roi = mask[y1:y2, x1:x2]

    ksize = feather_radius * 2 + 1
    mask_f = mask_roi.astype(np.float32) * (1.0 / 255.0)
    alpha = cv2.GaussianBlur(mask_f, (ksize, ksize), 0)
    # Ensure core mask regions retain full inpainting opacity so thin text strokes don't bleed original text
    np.maximum(alpha, mask_f, out=alpha)
    del mask_f

    alpha_3d = np.expand_dims(alpha, axis=2)
    blended_roi = inp_roi.astype(np.float32) * alpha_3d + orig_roi.astype(np.float32) * (1.0 - alpha_3d)
    blended_roi = np.clip(blended_roi, 0, 255).astype(np.uint8)
    del alpha_3d

    # Inverted dark/mid-tone/gray background protection:
    # Ensure Gaussian alpha feathering does NOT bleed original bright white text halos into shaded regions
    orig_gray = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2GRAY)
    inpaint_gray = cv2.cvtColor(inp_roi, cv2.COLOR_BGR2GRAY)
    dark_inpaint = inpaint_gray < 225
    bright_orig = orig_gray > (inpaint_gray + 15)
    bleed_mask = (alpha > 0.05) & dark_inpaint & bright_orig
    blended_roi[bleed_mask] = inp_roi[bleed_mask]
    del alpha, orig_gray, inpaint_gray, dark_inpaint, bright_orig, bleed_mask

    result = original_img.copy()
    result[y1:y2, x1:x2] = blended_roi
    return result

def _fill_flat_bubble_with_overhang(
    erased_img: np.ndarray,
    qr_mask: np.ndarray,
    px_min: int,
    py_min: int,
    px_max: int,
    py_max: int,
    inner_mask: np.ndarray,
    fill_color: List[int],
    dil_pixels: int,
    border_arcs: Optional[np.ndarray] = None,
) -> None:
    """
    Solid-fills a flat-color speech bubble while safely absorbing clipped 1-6px glyph overhangs
    and tiny detached punctuation dots just outside tight OCR box bounds without ever touching
    enclosing speech bubble borders or QR regions.
    """
    h_img, w_img = erased_img.shape[:2]
    s_res = max(1.0, min(4.0, float(max(h_img, w_img)) / 2048.0))
    pad = max(6, min(32, int(round((dil_pixels + 6) * s_res))))
    ox1 = max(0, px_min - pad)
    oy1 = max(0, py_min - pad)
    ox2 = min(w_img, px_max + pad)
    oy2 = min(h_img, py_max + pad)

    ov_crop = erased_img[oy1:oy2, ox1:ox2]
    oh, ow = ov_crop.shape[:2]
    ix0, iy0 = px_min - ox1, py_min - oy1
    ix1, iy1 = px_max - ox1, py_max - oy1

    core_ov = np.zeros((oh, ow), dtype=np.uint8)
    core_ov[iy0:iy1, ix0:ix1] = inner_mask

    protect = np.zeros((oh, ow), dtype=np.uint8)
    if border_arcs is not None and np.any(border_arcs):
        protect[iy0:iy1, ix0:ix1] = border_arcs

    ov_tm = get_text_mask(ov_crop, fill_color, threshold=20)
    if np.any(protect):
        ov_tm[protect > 0] = 0

    merged = core_ov.copy()
    if np.any(ov_tm):
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(ov_tm)
        # Allow tiny detached punctuation dots (e.g. '！' dot, '…', '。') strictly inside margin
        max_dot_dim = max(10, min(36, int(round(max(14, dil_pixels * 4) * s_res))))
        for cid in range(1, n_cc):
            lx, ly, lw_c, lh_c, area_c = [int(v) for v in cc_stats[cid]]
            touches_outer = (lx == 0 or ly == 0 or lx + lw_c >= ow or ly + lh_c >= oh)
            comp = (cc_lbl == cid)
            if touches_outer:
                # Never expand into exterior lines/bubble borders touching the outer window edge
                if not np.any(comp & (core_ov > 0)):
                    protect[comp] = 255
                continue
            overlaps_core = bool(np.any(comp & (core_ov > 0)))
            is_small_punct = (lw_c <= max_dot_dim and lh_c <= max_dot_dim and area_c <= max_dot_dim * max_dot_dim)
            if overlaps_core or is_small_punct:
                merged[comp] = 255
            else:
                # Non-overlapping exterior foreground (e.g. nearby bubble stroke) stays protected
                if not np.any(comp[iy0:iy1, ix0:ix1]):
                    protect[comp] = 255

    dilated = dilate_mask(merged, dil_pixels)
    if np.any(protect):
        aa_protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        dilated[(protect > 0) | ((aa_protect > 0) & (merged == 0))] = 0

    qr_ov = qr_mask[oy1:oy2, ox1:ox2]
    ov_crop[(dilated == 255) & (qr_ov == 0)] = fill_color
    erased_img[oy1:oy2, ox1:ox2] = ov_crop


_GLOBAL_SIMPLE_LAMA = None

class InpaintEngine:
    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self._lama = None
        self._lama_available = False
        self._init_lama()

    def _init_lama(self):
        global _GLOBAL_SIMPLE_LAMA
        if _GLOBAL_SIMPLE_LAMA is not None:
            self._lama = _GLOBAL_SIMPLE_LAMA
            self._lama_available = True
            return
        try:
            import torch
            from app.core.inpaint.lama_engine import load_anime_lama_model
            has_cuda = torch.cuda.is_available()
            print(f"[*] Loading Anime-Manga Big-LaMa inpainter (CUDA: {has_cuda})...")
            _GLOBAL_SIMPLE_LAMA = load_anime_lama_model()
            self._lama = _GLOBAL_SIMPLE_LAMA
            self._lama_available = True
            print("[+] Anime-Manga Big-LaMa inpainter loaded successfully.")
        except Exception as e:
            print(f"[*] Info: Anime-Manga Big-LaMa not active: {e}. Using high-fidelity OpenCV inpainting.")
            self._lama_available = False

    def inpaint(self, image: np.ndarray, blocks: List[Dict[str, Any]], 
                bubble_dilation: int = 3, onomatopoeia_dilation: int = 6, 
                feather_radius: int = 4, progress_callback=None,
                qr_mask: Optional[np.ndarray] = None,
                manual_mask: Optional[np.ndarray] = None,
                onomatopoeia_mode: str = "normal",
                max_font_size_pct: float = 0.0,
                skip_interjections: bool = False,
                skip_in_scene_props: bool = True,
                text_mask: Optional[np.ndarray] = None,
                use_neural_mask: bool = True, **kwargs) -> np.ndarray:
        if image is None or image.size == 0 or not blocks:
            return image.copy() if image is not None else None

        h_img, w_img = image.shape[:2]

        # Detect or use QR protection mask
        if qr_mask is None:
            try:
                from app.core.ocr.qr_filter import QRCodeFilter
                filt = QRCodeFilter()
                qr_regs = filt.detect_regions(image)
                qr_mask = filt.get_protection_mask((h_img, w_img), qr_regs)
            except Exception:
                qr_mask = np.zeros((h_img, w_img), dtype=np.uint8)

        if manual_mask is not None:
            qr_mask = cv2.bitwise_or(qr_mask, manual_mask)

        erased_img = image.copy()
        inpaint_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        neural_core_page: Optional[np.ndarray] = None
        neural_boxes_page: Optional[np.ndarray] = None
        neural_mask_resolved = (text_mask is not None)
        resolved_text_mask: Optional[np.ndarray] = text_mask

        base_dim = max(h_img, w_img)

        def _get_neural_text_mask() -> Optional[np.ndarray]:
            nonlocal neural_mask_resolved, resolved_text_mask
            if neural_mask_resolved:
                return resolved_text_mask
            neural_mask_resolved = True
            if (
                use_neural_mask
                and self.mode == "auto"
                and base_dim >= 320
            ):
                try:
                    from app.core.ocr.ctd_engine import predict_shared_ctd_text_mask
                    resolved_text_mask = predict_shared_ctd_text_mask(image)
                except Exception:
                    resolved_text_mask = None
            return resolved_text_mask

        def _ensure_neural_buffers() -> None:
            nonlocal neural_core_page, neural_boxes_page
            if neural_core_page is None:
                neural_core_page = np.zeros((h_img, w_img), dtype=np.uint8)
                neural_boxes_page = np.zeros((h_img, w_img), dtype=np.uint8)

        from app.core.inpaint.unboxed_text_eraser import is_unboxed_text_block, erase_unboxed_text_block
        prop_indices: set = set()
        if skip_in_scene_props and len(blocks) >= 2:
            from app.core.pipeline.utils import detect_in_scene_prop_block_indices
            prop_indices = detect_in_scene_prop_block_indices(blocks, img_w=w_img, img_h=h_img)

        total_blocks = len(blocks)
        for idx, block in enumerate(blocks):
            if progress_callback:
                progress_callback(int((idx / max(1, total_blocks)) * 40), f"正在分析第 {idx+1}/{total_blocks} 个气泡区域背景...")

            block_type = block.get("type", "bubble") if isinstance(block, dict) else getattr(block, "type", "bubble")
            erase_override = block.get("force_erase", False) if isinstance(block, dict) else getattr(block, "force_erase", False)
            has_trans = bool(block.get("translated_text", "") if isinstance(block, dict) else getattr(block, "translated_text", ""))

            # Skip in-scene tables, questionnaires, and held book/newspaper pages (unless force_erase=True)
            if idx in prop_indices and not erase_override:
                continue

            # Only skip if explicitly configured to ignore onomatopoeia AND not forced to erase AND has no translation
            if block_type == "onomatopoeia" and onomatopoeia_mode == "ignore" and not erase_override and not has_trans:
                continue

            # Skip pure interjections/symbols when skip_interjections is active (unless force_erase=True)
            if skip_interjections and not erase_override:
                from app.core.pipeline.utils import is_block_ignored_interjection
                if is_block_ignored_interjection(block, skip_interjections):
                    continue

            # Skip oversized display/title/SFX lettering so original artwork stays intact
            if max_font_size_pct > 0.0 and not erase_override:
                from app.core.pipeline.utils import is_block_oversized_font
                if is_block_oversized_font(block, max_font_size_pct, img_w=w_img, img_h=h_img):
                    continue

            if is_unboxed_text_block(block, erased_img):
                _ensure_neural_buffers()
                erased_img, unboxed_mask = erase_unboxed_text_block(
                    erased_img, block, qr_mask=qr_mask, min_dilation=max(3, onomatopoeia_dilation),
                    neural_text_mask=_get_neural_text_mask,
                    neural_core_out=neural_core_page,
                    neural_boxes_out=neural_boxes_page,
                )
                if unboxed_mask is not None and np.any(unboxed_mask):
                    inpaint_mask = cv2.bitwise_or(inpaint_mask, unboxed_mask)
                continue

            poly = None
            if hasattr(block, "to_pixel_polygon"):
                poly = block.to_pixel_polygon(w_img, h_img)
            elif isinstance(block, dict):
                if block.get("polygon") and len(block["polygon"]) >= 3:
                    poly = [[int(round(p[0])), int(round(p[1]))] for p in block["polygon"]]
                else:
                    bx1 = int((block.get("xmin", 0) / 100.0) * w_img)
                    by1 = int((block.get("ymin", 0) / 100.0) * h_img)
                    bx2 = int((block.get("xmax", 0) / 100.0) * w_img)
                    by2 = int((block.get("ymax", 0) / 100.0) * h_img)
                    eff_angle = float(block.get("angle_override") if block.get("angle_override") is not None else block.get("angle", 0.0) or 0.0)
                    if abs(eff_angle) < 2.5:
                        poly = [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]
                    else:
                        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                        rect = ((cx, cy), (bw, bh), eff_angle)
                        box = cv2.boxPoints(rect)
                        poly = [[int(round(p[0])), int(round(p[1]))] for p in box]

            if poly is None:
                continue

            poly_pts = np.array(poly, dtype=np.int32)
            px_min = max(0, int(np.min(poly_pts[:, 0])))
            py_min = max(0, int(np.min(poly_pts[:, 1])))
            px_max = min(w_img, int(np.max(poly_pts[:, 0])))
            py_max = min(h_img, int(np.max(poly_pts[:, 1])))

            if px_max <= px_min or py_max <= py_min:
                continue

            w = px_max - px_min
            h = py_max - py_min

            crop = erased_img[py_min:py_max, px_min:px_max]
            bg_color = get_background_color_rgb(crop)
            text_mask = get_text_mask(crop, bg_color)

            # Local polygon mask
            local_poly = poly_pts - np.array([px_min, py_min], dtype=np.int32)
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [local_poly], 255)

            if len(poly_pts) >= 4:
                side1 = float(np.linalg.norm(poly_pts[1] - poly_pts[0]))
                side2 = float(np.linalg.norm(poly_pts[3] - poly_pts[0]))
                min_dim = min(side1, side2)
                if min_dim < 1.0:
                    min_dim = min(w, h)
            else:
                min_dim = min(w, h)
            adaptive_dil = max(2, min(8, int(round(min_dim * 0.08))))

            text_mask = cv2.bitwise_and(text_mask, poly_mask)

            from app.core.inpaint.color_analyzer import (
                is_background_uniform,
                get_stroked_text_mask,
                extract_coherent_bubble_text_mask,
            )
            is_uniform = is_background_uniform(crop, std_thresh=16.0)

            qr_mask_crop = qr_mask[py_min:py_max, px_min:px_max]

            block_bg = block.get("bg_color_override") or block.get("bg_color") if isinstance(block, dict) else (getattr(block, "bg_color_override", None) or getattr(block, "bg_color", None))
            bg_hex_lum = None
            hex_bgr = None
            if block_bg and isinstance(block_bg, str):
                s_clean = block_bg.strip()
                if s_clean.startswith("#") and len(s_clean) >= 7:
                    try:
                        hr = int(s_clean[1:3], 16)
                        hg = int(s_clean[3:5], 16)
                        hb = int(s_clean[5:7], 16)
                        hex_bgr = [hb, hg, hr]
                        bg_hex_lum = 0.299 * hr + 0.587 * hg + 0.114 * hb
                    except ValueError:
                        pass

            crop_bg_lum = 0.299 * bg_color[2] + 0.587 * bg_color[1] + 0.114 * bg_color[0]

            is_dark_bg = False
            if block_bg and isinstance(block_bg, str) and block_bg.strip().lower() == "#000000":
                is_dark_bg = True
            elif bg_hex_lum is not None and bg_hex_lum < 50.0:
                is_dark_bg = True
            elif crop_bg_lum < 50.0:
                is_dark_bg = True

            if is_dark_bg:
                if block_bg and isinstance(block_bg, str) and block_bg.strip().lower() == "#000000":
                    target_bg_color = [0, 0, 0]
                elif bg_hex_lum is not None and bg_hex_lum < 50.0 and (crop_bg_lum >= 50.0 or crop_bg_lum > bg_hex_lum + 30):
                    target_bg_color = hex_bgr
                elif crop_bg_lum < 50.0:
                    target_bg_color = bg_color
                else:
                    target_bg_color = hex_bgr if hex_bgr is not None else bg_color

                text_mask = get_text_mask(crop, target_bg_color)
                text_mask = cv2.bitwise_and(text_mask, poly_mask)

            block_type = block.get("type", "bubble") if isinstance(block, dict) else getattr(block, "type", "bubble")
            explicit_black_box = bool(block_bg and isinstance(block_bg, str) and block_bg.strip().lower() == "#000000")
            # Guard against tight OCR boxes sitting entirely inside a pure-white text halo floating
            # over shaded gray / dark artwork (so Route A + LaMa removes the halo instead of flat-filling white).
            if is_uniform and not is_dark_bg and not explicit_black_box and crop_bg_lum >= 240.0:
                pad_ext = max(16, min(64, int(round(base_dim * 0.008))))
                ex1_u, ey1_u = max(0, px_min - pad_ext), max(0, py_min - pad_ext)
                ex2_u, ey2_u = min(w_img, px_max + pad_ext), min(h_img, py_max + pad_ext)
                ext_roi_u = erased_img[ey1_u:ey2_u, ex1_u:ex2_u]
                if ext_roi_u.size > 0:
                    ext_g_u = cv2.cvtColor(ext_roi_u, cv2.COLOR_BGR2GRAY) if ext_roi_u.ndim == 3 else ext_roi_u
                    ext_m_u = np.ones_like(ext_g_u, dtype=bool)
                    ext_m_u[py_min - ey1_u:py_max - ey1_u, px_min - ex1_u:px_max - ex1_u] = False
                    ev_u = ext_g_u[ext_m_u]
                    if ev_u.size > 16 and (
                        float(np.mean(ev_u >= 225)) < 0.65
                        or float(np.mean((ev_u >= 95) & (ev_u <= crop_bg_lum - 12.0))) > 0.22
                    ):
                        is_uniform = False
            if explicit_black_box or is_uniform or (block_type == "bubble" and is_uniform):
                fill_color = target_bg_color if is_dark_bg else bg_color
                base_mask = text_mask if np.any(text_mask) else poly_mask
                _fill_flat_bubble_with_overhang(
                    erased_img, qr_mask, px_min, py_min, px_max, py_max,
                    base_mask, fill_color, adaptive_dil,
                )
            else:
                from app.core.inpaint.color_analyzer import extract_neural_block_mask
                ntm = _get_neural_text_mask()
                neural_hit = (
                    extract_neural_block_mask(
                        ntm, h_img, w_img, px_min, py_min, px_max, py_max, poly_mask=poly_mask
                    )
                    if ntm is not None
                    else None
                )
                # Fast-path flat solid monochrome speech bubbles (zero LaMa, zero speckles)
                # before routing non-uniform / shaded / artwork-overlaid blocks to Route A.
                coherent_flat = (
                    extract_coherent_bubble_text_mask(
                        erased_img, crop, px_min, py_min, px_max, py_max,
                        tuple(int(c) for c in bg_color),
                        poly_mask=poly_mask,
                        return_details=True,
                    )
                    if neural_hit is not None
                    else None
                )
                if coherent_flat is not None and coherent_flat[3]:
                    coherent_mask, coh_bgr, border_arcs, _ = coherent_flat
                    has_border_arcs = bool(border_arcs is not None and np.any(border_arcs))
                    dil_r = min(adaptive_dil, 3) if has_border_arcs else min(adaptive_dil, 4)
                    _fill_flat_bubble_with_overhang(
                        erased_img, qr_mask, px_min, py_min, px_max, py_max,
                        coherent_mask, list(coh_bgr), dil_r, border_arcs=border_arcs,
                    )
                elif neural_hit is not None:
                    # Route A primary path: let CTD's neural segmentation define exact text pixels,
                    # merged across active blocks before unified halo expansion & Big-LaMa inpainting.
                    core_loc, (nx1, ny1, nx2, ny2) = neural_hit
                    _ensure_neural_buffers()
                    neural_core_page[ny1:ny2, nx1:nx2] = cv2.bitwise_or(
                        neural_core_page[ny1:ny2, nx1:nx2], core_loc
                    )
                    neural_boxes_page[py_min:py_max, px_min:px_max] = cv2.bitwise_or(
                        neural_boxes_page[py_min:py_max, px_min:px_max], poly_mask
                    )
                else:
                    # Fallback when neural text mask is unavailable or missed a rare tiny/stylized block
                    pad_s = max(12, min(64, int(round(max(h_img, w_img) * 0.007))))
                    epx_min = max(0, px_min - pad_s)
                    epy_min = max(0, py_min - pad_s)
                    epx_max = min(w_img, px_max + pad_s)
                    epy_max = min(h_img, py_max + pad_s)
                    exp_crop = erased_img[epy_min:epy_max, epx_min:epx_max]
                    eff_max_dim = max(h_img, w_img) if h_img <= w_img * 2.2 else max(w_img, int(round(w_img * 1.6)))
                    stroked_mask = get_stroked_text_mask(
                        exp_crop,
                        img_max_dim=eff_max_dim,
                        seed_roi=(px_min - epx_min, py_min - epy_min, px_max - epx_min, py_max - epy_min),
                    )
                    stroked_in_crop = (
                        stroked_mask[(py_min - epy_min):(py_max - epy_min), (px_min - epx_min):(px_max - epx_min)]
                        if stroked_mask is not None
                        else None
                    )
                    coherent_res = extract_coherent_bubble_text_mask(
                        erased_img, crop, px_min, py_min, px_max, py_max,
                        tuple(int(c) for c in bg_color),
                        poly_mask=poly_mask,
                        stroked_mask_in_crop=stroked_in_crop,
                        return_details=True,
                    )
                    if coherent_res is not None:
                        coherent_mask, coh_bgr, border_arcs, is_flat_solid = coherent_res
                        has_border_arcs = bool(border_arcs is not None and np.any(border_arcs))
                        dil_r = min(adaptive_dil, 3) if has_border_arcs else min(adaptive_dil, 4)
                        if is_flat_solid:
                            _fill_flat_bubble_with_overhang(
                                erased_img, qr_mask, px_min, py_min, px_max, py_max,
                                coherent_mask, list(coh_bgr), dil_r, border_arcs=border_arcs,
                            )
                        else:
                            dilated = dilate_mask(coherent_mask, dil_r)
                            if has_border_arcs:
                                dilated = cv2.bitwise_and(dilated, cv2.bitwise_not(border_arcs))
                            inpaint_mask[py_min:py_max, px_min:px_max] = cv2.bitwise_or(
                                inpaint_mask[py_min:py_max, px_min:px_max], dilated
                            )
                    elif stroked_mask is not None:
                        qr_exp = qr_mask[epy_min:epy_max, epx_min:epx_max]
                        stroked_mask[qr_exp > 0] = 0
                        inpaint_mask[epy_min:epy_max, epx_min:epx_max] = cv2.bitwise_or(
                            inpaint_mask[epy_min:epy_max, epx_min:epx_max], stroked_mask
                        )
                    else:
                        dilated = dilate_mask(text_mask, adaptive_dil)
                        if not np.any(text_mask):
                            dilated = dilate_mask(poly_mask, adaptive_dil)
                        inpaint_mask[py_min:py_max, px_min:px_max] = cv2.bitwise_or(
                            inpaint_mask[py_min:py_max, px_min:px_max], dilated
                        )

        # Expand unified page-level Route A neural mask (with bounded white halo capture)
        if neural_core_page is not None and np.any(neural_core_page):
            from app.core.inpaint.color_analyzer import expand_neural_inpaint_mask
            neural_inpaint = expand_neural_inpaint_mask(erased_img, neural_core_page, neural_boxes_page)
            inpaint_mask = cv2.bitwise_or(inpaint_mask, neural_inpaint)
            del neural_inpaint
        del neural_core_page, neural_boxes_page

        # Explicitly zero out QR code regions from inpaint_mask
        inpaint_mask[qr_mask > 0] = 0
        erased_img[qr_mask > 0] = image[qr_mask > 0]

        if np.any(inpaint_mask):
            if progress_callback:
                progress_callback(50, "正在执行深度智能背景修复与羽化消除...")

            dyn_feather = max(2, int(base_dim * 0.003)) if feather_radius <= 0 else feather_radius
            pad_roi = max(48, dyn_feather * 4 + 16, min(280, int(round(base_dim * 0.035))))

            # Group disjoint masked regions on large high-res pages (>1536px) into per-region ROIs
            # so each dialogue region runs LaMa near native resolution instead of full-page downscaling.
            rois = []
            if max(h_img, w_img) > 1536:
                scale_c = 8
                sw, sh = max(1, (w_img + scale_c - 1) // scale_c), max(1, (h_img + scale_c - 1) // scale_c)
                small_m = (cv2.resize(inpaint_mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
                _, small_m = cv2.threshold(small_m, 1, 255, cv2.THRESH_BINARY)
                k_grp = max(3, (pad_roi // scale_c) * 2 + 1)
                small_dil = cv2.dilate(small_m, cv2.getStructuringElement(cv2.MORPH_RECT, (k_grp, k_grp)))
                n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(small_dil)
                for cid in range(1, n_cc):
                    cx, cy, cw, ch = cc_stats[cid, cv2.CC_STAT_LEFT], cc_stats[cid, cv2.CC_STAT_TOP], cc_stats[cid, cv2.CC_STAT_WIDTH], cc_stats[cid, cv2.CC_STAT_HEIGHT]
                    rois.append((
                        max(0, cx * scale_c - pad_roi // 2),
                        max(0, cy * scale_c - pad_roi // 2),
                        min(w_img, (cx + cw) * scale_c + pad_roi // 2),
                        min(h_img, (cy + ch) * scale_c + pad_roi // 2),
                    ))

            if not rois:
                nz_y, nz_x = np.nonzero(inpaint_mask)
                rois = [(
                    max(0, int(nz_x.min()) - pad_roi),
                    max(0, int(nz_y.min()) - pad_roi),
                    min(w_img, int(nz_x.max()) + pad_roi + 1),
                    min(h_img, int(nz_y.max()) + pad_roi + 1),
                )]

            inpaint_flag = cv2.INPAINT_NS if self.mode == "opencv_ns" else cv2.INPAINT_TELEA

            for rx1, ry1, rx2, ry2 in rois:
                roi_h = ry2 - ry1
                roi_w = rx2 - rx1
                if roi_h <= 0 or roi_w <= 0:
                    continue

                erased_roi = erased_img[ry1:ry2, rx1:rx2]
                mask_roi = inpaint_mask[ry1:ry2, rx1:rx2]
                if not np.any(mask_roi):
                    continue
                qr_roi = qr_mask[ry1:ry2, rx1:rx2]
                orig_roi = image[ry1:ry2, rx1:rx2]

                inpainted_roi = None
                if self.mode != "opencv_telea" and self.mode != "opencv_ns" and self._lama_available and self._lama:
                    try:
                        from PIL import Image as PILImage
                        try:
                            import torch
                            grad_ctx = torch.no_grad()
                        except Exception:
                            from contextlib import nullcontext
                            grad_ctx = nullcontext()

                        # VRAM-safe downscale cap respecting 1536x1536 pixel budget and 2048px max side
                        # so wide high-res blocks run at native 1:1 clarity without VRAM spill.
                        max_lama_pixels = 1536 * 1536
                        max_lama_dim = 2048
                        roi_pixels = roi_h * roi_w
                        roi_max_dim = max(roi_h, roi_w)
                        scale_factor = 1.0
                        if roi_max_dim > max_lama_dim or roi_pixels > max_lama_pixels:
                            scale_dim = float(max_lama_dim) / float(roi_max_dim)
                            scale_area = math.sqrt(float(max_lama_pixels) / float(roi_pixels))
                            scale_factor = min(1.0, scale_dim, scale_area)
                            infer_w = max(8, int(round(roi_w * scale_factor)))
                            infer_h = max(8, int(round(roi_h * scale_factor)))
                            infer_img = cv2.resize(erased_roi, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
                            infer_mask = cv2.resize(mask_roi, (infer_w, infer_h), interpolation=cv2.INTER_NEAREST)
                        else:
                            infer_img = erased_roi
                            infer_mask = mask_roi

                        img_rgb = cv2.cvtColor(infer_img, cv2.COLOR_BGR2RGB)
                        img_pil = PILImage.fromarray(img_rgb)
                        mask_pil = PILImage.fromarray(infer_mask)
                        del img_rgb

                        with grad_ctx:
                            res_pil = self._lama(img_pil, mask_pil)

                        inpainted_rgb = np.array(res_pil)
                        del res_pil, img_pil, mask_pil
                        res_bgr = cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2BGR)
                        del inpainted_rgb

                        infer_h_actual, infer_w_actual = infer_img.shape[:2]
                        if res_bgr.shape[:2] != (infer_h_actual, infer_w_actual):
                            res_bgr = res_bgr[:infer_h_actual, :infer_w_actual]

                        if scale_factor < 1.0:
                            inpainted_roi = cv2.resize(res_bgr, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)
                        else:
                            inpainted_roi = res_bgr
                        del res_bgr
                    except Exception as e:
                        print(f"[-] LaMa execution error: {e}. Fallback to OpenCV.")
                        inpainted_roi = None
                    finally:
                        try:
                            from app.core.hardware import cleanup_gpu_memory
                            cleanup_gpu_memory(trim_ram=False)
                        except Exception:
                            pass

                if inpainted_roi is None:
                    inpainted_roi = cv2.inpaint(erased_roi, mask_roi, 4, inpaint_flag)
                    inpainted_roi[qr_roi > 0] = orig_roi[qr_roi > 0]

                inpainted_filtered = cv2.bilateralFilter(inpainted_roi, 5, 50, 50)
                blended_roi = blend_inpainted_image(erased_roi, inpainted_filtered, mask_roi, dyn_feather)
                blended_roi[qr_roi > 0] = orig_roi[qr_roi > 0]
                erased_img[ry1:ry2, rx1:rx2] = blended_roi
                del inpainted_roi, inpainted_filtered, blended_roi

        if progress_callback:
            progress_callback(100, "图像背景修复完成")

        return erased_img
