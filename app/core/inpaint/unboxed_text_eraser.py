"""
app/core/inpaint/unboxed_text_eraser.py
High-precision erasure algorithm for unboxed / free text (chapter titles, page margin notes,
sound effects / onomatopoeia, and floating text without explicit speech bubbles).
"""
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np


def _parse_block_coordinates(block: Any, w_img: int, h_img: int) -> Optional[np.ndarray]:
    """Extracts integer pixel polygon points (N, 2) from a block or dict."""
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
            poly = [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]
    else:
        return None

    if poly is None or len(poly) < 3:
        return None
    return np.array(poly, dtype=np.int32)


def _is_enclosed_in_speech_bubble(
    image: np.ndarray,
    px_min: int,
    py_min: int,
    px_max: int,
    py_max: int,
    med_lum: float,
) -> bool:
    """
    Returns True when a margin-positioned block with uniform interior sits inside an
    enclosed speech bubble outline (bounded on opposite sides or >= 3 cardinal sides by
    contrasting border ink), rather than sitting freely in an open page margin.
    """
    h_img, w_img = image.shape[:2]
    bw = max(1, px_max - px_min)
    bh = max(1, py_max - py_min)
    if med_lum > 210.0:
        is_ink = lambda arr: bool(np.any(arr < 110))
    elif med_lum < 45.0:
        is_ink = lambda arr: bool(np.any(arr > 180))
    else:
        return False

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    reach_x = max(45, min(140, int(round(max(bw, bh) * 0.85))))
    reach_y = max(45, min(140, int(round(max(bw, bh) * 0.85))))
    cy = max(0, min(h_img - 1, (py_min + py_max) // 2))
    cx = max(0, min(w_img - 1, (px_min + px_max) // 2))
    half_y = max(2, min(12, bh // 4))
    half_x = max(2, min(12, bw // 4))

    hit_left = px_min > 0 and is_ink(gray[max(0, cy - half_y):min(h_img, cy + half_y + 1), max(0, px_min - reach_x):px_min])
    hit_right = px_max < w_img and is_ink(gray[max(0, cy - half_y):min(h_img, cy + half_y + 1), px_max:min(w_img, px_max + reach_x)])
    hit_top = py_min > 0 and is_ink(gray[max(0, py_min - reach_y):py_min, max(0, cx - half_x):min(w_img, cx + half_x + 1)])
    hit_bot = py_max < h_img and is_ink(gray[py_max:min(h_img, py_max + reach_y), max(0, cx - half_x):min(w_img, cx + half_x + 1)])

    return (hit_left and hit_right) or (hit_top and hit_bot) or (sum((hit_left, hit_right, hit_top, hit_bot)) >= 3)


def is_unboxed_text_block(block: Any, image: Optional[np.ndarray] = None) -> bool:
    """
    Determines whether a block represents text without an explicit speech bubble or text box.
    """
    b_type = block.get("type", "bubble") if isinstance(block, dict) else getattr(block, "type", "bubble")
    if b_type != "bubble":
        return True
    if isinstance(block, dict) and block.get("is_unboxed"):
        return True
    if hasattr(block, "is_unboxed") and getattr(block, "is_unboxed"):
        return True

    # Image-aware heuristic for blocks that lack an explicit speech bubble
    if image is not None and image.size > 0:
        h_img, w_img = image.shape[:2]
        poly_pts = _parse_block_coordinates(block, w_img, h_img)
        if poly_pts is not None and len(poly_pts) >= 3:
            px_min = max(0, int(np.min(poly_pts[:, 0])))
            py_min = max(0, int(np.min(poly_pts[:, 1])))
            px_max = min(w_img, int(np.max(poly_pts[:, 0])))
            py_max = min(h_img, int(np.max(poly_pts[:, 1])))
            bw = max(1, px_max - px_min)
            bh = max(1, py_max - py_min)
            aspect = bw / bh

            # Check if block is positioned in outer page margins (typical for chapter titles & notes)
            is_top_margin = py_max <= 0.16 * h_img
            is_bottom_margin = py_min >= 0.88 * h_img
            is_side_margin = (px_max <= 0.08 * w_img) or (px_min >= 0.92 * w_img)
            is_extreme_aspect = (aspect >= 4.0) or (aspect <= 0.08)

            if is_top_margin or is_bottom_margin or is_side_margin or is_extreme_aspect:
                pad = 4
                s_ymin, s_ymax = max(0, py_min - pad), min(h_img, py_max + pad)
                s_xmin, s_xmax = max(0, px_min - pad), min(w_img, px_max + pad)
                crop = image[s_ymin:s_ymax, s_xmin:s_xmax]
                if crop.size > 0:
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    perim = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
                    if len(perim) > 0:
                        med = float(np.median(perim))
                        clean_perim = perim[np.abs(perim - med) < 35]
                        std = float(np.std(clean_perim)) if len(clean_perim) > 4 else float(np.std(perim))
                        if std < 25.0 or med > 225 or med < 40:
                            if not _is_enclosed_in_speech_bubble(image, px_min, py_min, px_max, py_max, med):
                                return True

    return False


def erase_unboxed_text_block(
    image: np.ndarray,
    block: Any,
    qr_mask: Optional[np.ndarray] = None,
    border_stop_threshold: int = 80,
    min_dilation: int = 3,
    neural_text_mask: Optional[np.ndarray] = None,
    neural_core_out: Optional[np.ndarray] = None,
    neural_boxes_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Erases text without an explicit text box from the given image.
    """
    if image is None or image.size == 0:
        return image, None

    h_img, w_img = image.shape[:2]
    poly_pts = _parse_block_coordinates(block, w_img, h_img)
    if poly_pts is None or len(poly_pts) < 3:
        return image, None

    px_min = max(0, int(np.min(poly_pts[:, 0])))
    py_min = max(0, int(np.min(poly_pts[:, 1])))
    px_max = min(w_img, int(np.max(poly_pts[:, 0])))
    py_max = min(h_img, int(np.max(poly_pts[:, 1])))

    if px_max <= px_min or py_max <= py_min:
        return image, None

    bw = px_max - px_min
    bh = py_max - py_min
    char_dim = max(10, min(bw, bh))

    # Orientation-aware adaptive expansion margins
    if bw >= bh:
        pad_x = max(10, int(round(bw * 0.05)), int(round(bh * 0.30)))
        pad_y = max(8, int(round(bh * 0.35)))
    else:
        pad_y = max(10, int(round(bh * 0.05)), int(round(bw * 0.30)))
        pad_x = max(8, int(round(bw * 0.35)))

    gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # Initial background luminance estimate from block properties or surrounding corners
    bg_lum_est = 255.0
    block_bg = block.get("bg_color_override") or block.get("bg_color") if isinstance(block, dict) else (
        getattr(block, "bg_color_override", None) or getattr(block, "bg_color", None)
    )
    if block_bg and isinstance(block_bg, str) and block_bg.strip().startswith("#") and len(block_bg.strip()) >= 7:
        try:
            hr = int(block_bg.strip()[1:3], 16)
            hg = int(block_bg.strip()[3:5], 16)
            hb = int(block_bg.strip()[5:7], 16)
            bg_lum_est = 0.299 * hr + 0.587 * hg + 0.114 * hb
        except ValueError:
            pass
    else:
        corner_pts = [
            (max(0, px_min - 2), max(0, py_min - 2)),
            (min(w_img - 1, px_max + 2), max(0, py_min - 2)),
            (max(0, px_min - 2), min(h_img - 1, py_max + 2)),
            (min(w_img - 1, px_max + 2), min(h_img - 1, py_max + 2)),
        ]
        corner_vals = [float(gray_full[cy, cx]) for cx, cy in corner_pts]
        bg_lum_est = float(np.median(corner_vals))

    is_dark_bg = (bg_lum_est < 90.0)

    if is_dark_bg:
        barrier_val = max(150, min(235, int(bg_lum_est + 60)))
        def is_barrier(slice_arr):
            return len(slice_arr) > 0 and np.mean(slice_arr > barrier_val) > 0.60
    else:
        barrier_val = min(100, max(20, int(bg_lum_est - 60)))
        def is_barrier(slice_arr):
            return len(slice_arr) > 0 and np.mean(slice_arr < barrier_val) > 0.60

    # 1. Search upwards: halt if a strong frame border barrier is encountered
    exp_y_min = py_min
    for y in range(py_min - 1, max(0, py_min - pad_y) - 1, -1):
        row_slice = gray_full[y, max(0, px_min - pad_x):min(w_img, px_max + pad_x)]
        if is_barrier(row_slice):
            break
        exp_y_min = y

    # 2. Search downwards: halt if a strong frame border barrier is encountered
    exp_y_max = py_max
    for y in range(py_max, min(h_img, py_max + pad_y)):
        row_slice = gray_full[y, max(0, px_min - pad_x):min(w_img, px_max + pad_x)]
        if is_barrier(row_slice):
            break
        exp_y_max = y + 1

    # 3. Search leftwards: halt if a strong border barrier is encountered
    exp_x_min = px_min
    for x in range(px_min - 1, max(0, px_min - pad_x) - 1, -1):
        col_slice = gray_full[exp_y_min:exp_y_max, x]
        if is_barrier(col_slice):
            break
        exp_x_min = x

    # 4. Search rightwards: halt if a strong border barrier is encountered
    exp_x_max = px_max
    for x in range(px_max, min(w_img, px_max + pad_x)):
        col_slice = gray_full[exp_y_min:exp_y_max, x]
        if is_barrier(col_slice):
            break
        exp_x_max = x + 1

    crop = image[exp_y_min:exp_y_max, exp_x_min:exp_x_max].copy()
    crop_gray = gray_full[exp_y_min:exp_y_max, exp_x_min:exp_x_max]
    ch, cw = crop.shape[:2]

    if ch < 2 or cw < 2:
        return image, None

    border_pixels = []
    border_pixels.extend(crop[0, :])
    border_pixels.extend(crop[-1, :])
    if ch > 2:
        border_pixels.extend(crop[1:-1, 0])
        border_pixels.extend(crop[1:-1, -1])
    border_pixels = np.array(border_pixels)

    if len(border_pixels) == 0:
        med_bgr = [255, 255, 255] if not is_dark_bg else [20, 20, 20]
    else:
        med_bgr = np.median(border_pixels, axis=0).astype(int)

    bg_color = [int(c) for c in med_bgr]
    border_gray = 0.299 * border_pixels[:, 2] + 0.587 * border_pixels[:, 1] + 0.114 * border_pixels[:, 0]
    bg_lum = 0.299 * bg_color[2] + 0.587 * bg_color[1] + 0.114 * bg_color[0]

    if block_bg and isinstance(block_bg, str) and block_bg.strip().startswith("#") and len(block_bg.strip()) >= 7:
        try:
            hr = int(block_bg.strip()[1:3], 16)
            hg = int(block_bg.strip()[3:5], 16)
            hb = int(block_bg.strip()[5:7], 16)
            override_lum = 0.299 * hr + 0.587 * hg + 0.114 * hb
            if block_bg.strip().lower() == "#000000" or override_lum < 30.0:
                bg_color = [hb, hg, hr]
                bg_lum = override_lum
        except ValueError:
            pass

    clean_border = border_gray[np.abs(border_gray - bg_lum) < 35.0]
    outlier_ratio = 1.0 - (len(clean_border) / max(1, len(border_gray)))
    raw_border_std = float(np.std(border_gray))
    border_std = float(np.std(clean_border)) if (len(clean_border) > 4 and outlier_ratio < 0.22) else raw_border_std

    bg_candidates = crop_gray[np.abs(crop_gray.astype(np.float32) - bg_lum) < 35.0]
    interior_std = float(np.std(bg_candidates)) if len(bg_candidates) > 20 else border_std

    is_uniform = (
        outlier_ratio < 0.22
        and interior_std < 9.5
        and ((border_std < 14.0) or (bg_lum > 225 and border_std < 20.0) or (bg_lum < 40 and border_std < 14.0))
    )

    # Route A: For non-uniform unboxed text (artwork/shaded backgrounds), prefer CTD neural
    # text segmentation over OpenCV stroke heuristics whenever available and matching.
    if not is_uniform and neural_text_mask is not None and crop.ndim == 3:
        ntm_arr = neural_text_mask() if callable(neural_text_mask) else neural_text_mask
        if ntm_arr is not None:
            from app.core.inpaint.color_analyzer import (
                extract_coherent_bubble_text_mask,
                extract_neural_block_mask,
                expand_neural_inpaint_mask,
            )
            coh_check = extract_coherent_bubble_text_mask(
                image, image[py_min:py_max, px_min:px_max], px_min, py_min, px_max, py_max,
                tuple(bg_color), threshold=25, return_details=True,
            )
            if not (coh_check is not None and bool(coh_check[3])):
                neural_hit = extract_neural_block_mask(
                    ntm_arr, h_img, w_img, px_min, py_min, px_max, py_max
                )
                if neural_hit is not None:
                    core_loc, (nx1, ny1, nx2, ny2) = neural_hit
                    if neural_core_out is not None:
                        neural_core_out[ny1:ny2, nx1:nx2] = cv2.bitwise_or(
                            neural_core_out[ny1:ny2, nx1:nx2], core_loc
                        )
                        if neural_boxes_out is not None:
                            neural_boxes_out[py_min:py_max, px_min:px_max] = 255
                        return image, None
                    tmp_core = np.zeros((h_img, w_img), dtype=np.uint8)
                    tmp_boxes = np.zeros((h_img, w_img), dtype=np.uint8)
                    tmp_core[ny1:ny2, nx1:nx2] = core_loc
                    tmp_boxes[py_min:py_max, px_min:px_max] = 255
                    contrib = expand_neural_inpaint_mask(image, tmp_core, tmp_boxes)
                    if qr_mask is not None:
                        contrib[qr_mask > 0] = 0
                    return image, contrib

    # On non-uniform 3D/CG/shaded backgrounds, guarantee resolution-adaptive expansion around
    # OCR box so thick white text outlines/halos are never clipped by barrier checks.
    if not is_uniform:
        pad_u = max(12, min(64, int(round(max(h_img, w_img) * 0.007))))
        exp_x_min = min(exp_x_min, max(0, px_min - pad_u))
        exp_y_min = min(exp_y_min, max(0, py_min - pad_u))
        exp_x_max = max(exp_x_max, min(w_img, px_max + pad_u))
        exp_y_max = max(exp_y_max, min(h_img, py_max + pad_u))
        crop = image[exp_y_min:exp_y_max, exp_x_min:exp_x_max].copy()
        crop_gray = gray_full[exp_y_min:exp_y_max, exp_x_min:exp_x_max]

    from app.core.inpaint.color_analyzer import (
        get_stroked_text_mask,
        get_text_mask,
        extract_coherent_bubble_text_mask,
    )
    stroked_mask = (
        get_stroked_text_mask(
            crop,
            img_max_dim=max(h_img, w_img),
            seed_roi=(px_min - exp_x_min, py_min - exp_y_min, px_max - exp_x_min, py_max - exp_y_min),
        )
        if (not is_uniform and crop.ndim == 3)
        else None
    )
    coherent_res = (
        extract_coherent_bubble_text_mask(
            image, crop, exp_x_min, exp_y_min, exp_x_max, exp_y_max,
            tuple(bg_color), stroked_mask_in_crop=stroked_mask, threshold=25,
            return_details=True,
        )
        if (not is_uniform and crop.ndim == 3)
        else None
    )
    coherent_mask = coherent_res[0] if coherent_res is not None else None
    coh_bgr = list(coherent_res[1]) if coherent_res is not None else bg_color
    coh_border_arcs = coherent_res[2] if coherent_res is not None else None
    coh_flat_solid = bool(coherent_res[3]) if coherent_res is not None else False

    if stroked_mask is not None and coherent_mask is None:
        dilated_mask = stroked_mask
    else:
        if coherent_mask is not None:
            thresh = coherent_mask
        elif crop.ndim == 3:
            thresh = get_text_mask(crop, tuple(bg_color), threshold=18 if is_uniform else 25)
        else:
            bg_gray_val = int(round(bg_lum))
            diff = cv2.absdiff(crop_gray, bg_gray_val)
            thresh_val = 18 if is_uniform else 25
            _, thresh = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)

        # Drop exterior border-touching long arcs/panel frames lying strictly outside the core OCR box
        # so curved speech bubble outlines are never wiped out while overhanging letters still erase cleanly.
        border_protect = np.zeros_like(thresh)
        if is_uniform and np.any(thresh):
            ch_t, cw_t = thresh.shape[:2]
            cx0 = max(0, (px_min - exp_x_min) - 2)
            cy0 = max(0, (py_min - exp_y_min) - 2)
            cx1 = min(cw_t, (px_max - exp_x_min) + 2)
            cy1 = min(ch_t, (py_max - exp_y_min) + 2)
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(thresh)
            for cid in range(1, n_cc):
                lx, ly, lw_c, lh_c, _ = [int(v) for v in cc_stats[cid]]
                t_lr = (lx == 0 or lx + lw_c >= cw_t)
                t_tb = (ly == 0 or ly + lh_c >= ch_t)
                is_border_arc = (
                    (t_lr and lh_c >= ch_t * 0.55)
                    or (t_tb and lw_c >= cw_t * 0.55)
                    or (t_lr and t_tb and max(lw_c, lh_c) >= min(cw_t, ch_t) * 0.35)
                )
                if not is_border_arc:
                    continue
                comp = (cc_lbl == cid)
                if not np.any(comp[cy0:cy1, cx0:cx1]):
                    thresh[comp] = 0
                    border_protect[comp] = 255

        dil_size = max(min_dilation, int(round(char_dim * 0.12)))
        dil_size = max(2, min(dil_size, 8))
        if coherent_mask is not None:
            dil_size = min(dil_size, 3 if (coh_border_arcs is not None and np.any(coh_border_arcs)) else 4)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_size * 2 + 1, dil_size * 2 + 1))
        dilated_mask = cv2.dilate(thresh, kernel)
        if np.any(border_protect):
            dilated_mask[border_protect > 0] = 0
        if coh_border_arcs is not None and np.any(coh_border_arcs):
            dilated_mask[coh_border_arcs > 0] = 0

    qr_crop = None
    if qr_mask is not None:
        qr_crop = qr_mask[exp_y_min:exp_y_max, exp_x_min:exp_x_max]

    if is_uniform or coh_flat_solid:
        out_img = image.copy()
        fill_mask = (dilated_mask > 0)
        if qr_crop is not None:
            fill_mask = fill_mask & (qr_crop == 0)
        crop[fill_mask] = coh_bgr if coh_flat_solid else bg_color
        out_img[exp_y_min:exp_y_max, exp_x_min:exp_x_max] = crop
        return out_img, None
    else:
        contrib = np.zeros((h_img, w_img), dtype=np.uint8)
        if qr_crop is not None:
            dilated_mask[qr_crop > 0] = 0
        contrib[exp_y_min:exp_y_max, exp_x_min:exp_x_max] = dilated_mask
        return image, contrib
