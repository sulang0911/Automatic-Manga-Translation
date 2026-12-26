"""
app/core/ocr/ctd_engine.py
Comic-Text-Detector (CTD) engine for comic balloon, dialogue, and slanted text detection.
Pure PyTorch implementation optimized for manga layouts and low-VRAM / 8GB RAM stability.
"""
import os
import sys
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import math
import numpy as np
import cv2
try:
    import torch
except ImportError:
    torch = None

from app.core.ocr.base import calculate_polygon_angle, compute_bubble_labels, _has_bubble_waist_pinch

logger = logging.getLogger(__name__)

# Default search locations for comictextdetector.pt
DEFAULT_CTD_WEIGHT_PATHS = [
    Path.home() / ".cache" / "manga-ocr" / "comictextdetector.pt",
    Path("models") / "comictextdetector.pt",
    Path("weights") / "comictextdetector.pt",
]


def _get_line_angle(ln_pts: Any) -> float:
    ln_arr = np.asarray(ln_pts, dtype=np.float32)
    if len(ln_arr) < 3:
        return 0.0
    return calculate_polygon_angle(ln_arr.astype(int).tolist(), threshold=3.5)


def _has_dark_boundary_barrier_lines(
    image_src: Optional[np.ndarray],
    l1: Any,
    l2: Any,
    luminance_threshold: float = 90.0,
) -> bool:
    if image_src is None or not hasattr(image_src, "shape") or image_src.size == 0:
        return False
    try:
        gray = cv2.cvtColor(image_src, cv2.COLOR_BGR2GRAY) if image_src.ndim == 3 else image_src
        a1 = np.asarray(l1, dtype=np.float32)
        a2 = np.asarray(l2, dtype=np.float32)
        if len(a1) == 0 or len(a2) == 0:
            return False

        h_img_loc, w_img_loc = gray.shape[:2]
        y1_min, y1_max = float(a1[:, 1].min()), float(a1[:, 1].max())
        y2_min, y2_max = float(a2[:, 1].min()), float(a2[:, 1].max())
        x1_min, x1_max = float(a1[:, 0].min()), float(a1[:, 0].max())
        x2_min, x2_max = float(a2[:, 0].min()), float(a2[:, 0].max())

        # A dark boundary barrier (< 90) only separates two LIGHT speech bubbles.
        # If the local background around the lines is already dark (< 115), dark pixels in the gap
        # are the background itself, NOT a bubble outline barrier!
        bx_min = max(0, int(round(min(x1_min, x2_min))))
        bx_max = min(w_img_loc, int(round(max(x1_max, x2_max))))
        by_min = max(0, int(round(min(y1_min, y2_min))))
        by_max = min(h_img_loc, int(round(max(y1_max, y2_max))))
        if by_max > by_min and bx_max > bx_min:
            region_gray = gray[by_min:by_max, bx_min:bx_max]
            if region_gray.size > 0 and float(np.median(region_gray)) < 115.0:
                return False

        # Check horizontal overlap strip between l1 and l2 so outer jagged bubble borders are ignored
        ov_x_start = max(0, int(round(max(x1_min, x2_min))))
        ov_x_end = min(w_img_loc, int(round(min(x1_max, x2_max))))
        if ov_x_end <= ov_x_start:
            ov_x_start = max(0, int(round(min(x1_min, x2_min))))
            ov_x_end = min(w_img_loc, int(round(max(x1_max, x2_max))))

        if y2_min > y1_max:
            y_start = max(0, int(round(y1_max)))
            y_end = min(h_img_loc, int(round(y2_min)))
            if y_end > y_start and ov_x_end > ov_x_start:
                strip = gray[y_start:y_end, ov_x_start:ov_x_end]
                if strip.size > 0 and bool(np.any(np.mean(strip < luminance_threshold, axis=1) > 0.35)):
                    return True
        elif y1_min > y2_max:
            y_start = max(0, int(round(y2_max)))
            y_end = min(h_img_loc, int(round(y1_min)))
            if y_end > y_start and ov_x_end > ov_x_start:
                strip = gray[y_start:y_end, ov_x_start:ov_x_end]
                if strip.size > 0 and bool(np.any(np.mean(strip < luminance_threshold, axis=1) > 0.35)):
                    return True

        # Symmetric horizontal gap strip check for side-by-side vertical columns
        ov_y_start = max(0, int(round(max(y1_min, y2_min))))
        ov_y_end = min(h_img_loc, int(round(min(y1_max, y2_max))))
        if ov_y_end <= ov_y_start:
            ov_y_start = max(0, int(round(min(y1_min, y2_min))))
            ov_y_end = min(h_img_loc, int(round(max(y1_max, y2_max))))

        if x2_min > x1_max:
            x_start = max(0, int(round(x1_max)))
            x_end = min(w_img_loc, int(round(x2_min)))
            if x_end > x_start and ov_y_end > ov_y_start:
                strip = gray[ov_y_start:ov_y_end, x_start:x_end]
                if strip.size > 0 and bool(np.any(np.mean(strip < luminance_threshold, axis=0) > 0.35)):
                    return True
        elif x1_min > x2_max:
            x_start = max(0, int(round(x2_max)))
            x_end = min(w_img_loc, int(round(x1_min)))
            if x_end > x_start and ov_y_end > ov_y_start:
                strip = gray[ov_y_start:ov_y_end, x_start:x_end]
                if strip.size > 0 and bool(np.any(np.mean(strip < luminance_threshold, axis=0) > 0.35)):
                    return True

        # Ray-casting between centroids
        cx1, cy1 = float(a1[:, 0].mean()), float(a1[:, 1].mean())
        cx2, cy2 = float(a2[:, 0].mean()), float(a2[:, 1].mean())
        dist = math.hypot(cx2 - cx1, cy2 - cy1)
        if dist > 2.0:
            num_samples = max(10, int(dist))
            xs = np.linspace(cx1, cx2, num_samples)
            ys = np.linspace(cy1, cy2, num_samples)
            for x, y in zip(xs, ys):
                in_l1 = (x1_min <= x <= x1_max) and (y1_min <= y <= y1_max)
                in_l2 = (x2_min <= x <= x2_max) and (y2_min <= y <= y2_max)
                if not in_l1 and not in_l2:
                    ix = int(round(x))
                    iy = int(round(y))
                    if 0 <= iy < h_img_loc and 0 <= ix < w_img_loc:
                        if float(gray[iy, ix]) < luminance_threshold:
                            return True
        return False
    except Exception:
        return False


def _cluster_lines_by_angle(lines_list: List[Any], img_src: Optional[np.ndarray] = None) -> List[List[Any]]:
    if len(lines_list) <= 1:
        return [lines_list]
    line_angles = [_get_line_angle(ln) for ln in lines_list]
    clusters: List[List[Any]] = []
    cluster_angles: List[float] = []
    for ln, ang in zip(lines_list, line_angles):
        matched = False
        for c_idx, c_ang in enumerate(cluster_angles):
            diff = abs(ang - c_ang)
            if diff > 90.0:
                diff = abs(diff - 180.0)
            if diff <= 11.0:
                clusters[c_idx].append(ln)
                matched = True
                break
        if not matched:
            clusters.append([ln])
            cluster_angles.append(ang)

    # Sub-split each angle cluster by spatial gaps and dark boundary barriers
    final_groups: List[List[Any]] = []
    for c_idx, cl_lines in enumerate(clusters):
        if len(cl_lines) <= 1:
            final_groups.append(cl_lines)
            continue

        c_ang = cluster_angles[c_idx]
        # Upright vertical Japanese columns have horizontal top/bottom edges so calculate_polygon_angle
        # returns 0.0; inspect actual line polygon aspect ratios in addition to angle.
        v_geom, h_geom = 0, 0
        for ln in cl_lines:
            la = np.asarray(ln, dtype=np.float32)
            if len(la) >= 3:
                lw_i = float(la[:, 0].max() - la[:, 0].min())
                lh_i = float(la[:, 1].max() - la[:, 1].min())
                if lh_i >= lw_i * 1.25:
                    v_geom += 1
                elif lw_i >= lh_i * 1.25:
                    h_geom += 1
        is_vertical = (abs(c_ang) > 45.0) or (v_geom > h_geom)

        if not is_vertical:
            sorted_lines = sorted(cl_lines, key=lambda ln: np.asarray(ln, dtype=np.float32)[:, 1].min())
            cur_group = [sorted_lines[0]]
            for ln in sorted_lines[1:]:
                prev_ln = cur_group[-1]
                p_arr = np.asarray(prev_ln, dtype=np.float32)
                c_arr = np.asarray(ln, dtype=np.float32)
                p_h = p_arr[:, 1].max() - p_arr[:, 1].min()
                c_h = c_arr[:, 1].max() - c_arr[:, 1].min()
                avg_h = (p_h + c_h) / 2.0
                y_gap = c_arr[:, 1].min() - p_arr[:, 1].max()
                has_barrier = _has_dark_boundary_barrier_lines(img_src, prev_ln, ln) if img_src is not None else False
                should_split = (y_gap > max(20, int(1.2 * avg_h))) or (has_barrier and y_gap > 2)
                if should_split:
                    final_groups.append(cur_group)
                    cur_group = [ln]
                else:
                    cur_group.append(ln)
            if cur_group:
                final_groups.append(cur_group)
        else:
            # Connected-component clustering over vertical columns handles both side-by-side
            # AND vertically-stacked/diagonal adjacent vertical bubbles without interleaving.
            sorted_lines = sorted(cl_lines, key=lambda ln: -np.asarray(ln, dtype=np.float32)[:, 0].max())
            m = len(sorted_lines)
            bounds = []
            for ln in sorted_lines:
                arr = np.asarray(ln, dtype=np.float32)
                x0, x1 = float(arr[:, 0].min()), float(arr[:, 0].max())
                y0, y1 = float(arr[:, 1].min()), float(arr[:, 1].max())
                bounds.append((x0, y0, x1, y1, max(1.0, x1 - x0), max(1.0, y1 - y0)))
            adj_v = [[] for _ in range(m)]
            for i in range(m):
                x1_0, y1_0, x1_1, y1_1, w_i, _ = bounds[i]
                for j in range(i + 1, m):
                    x2_0, y2_0, x2_1, y2_1, w_j, _ = bounds[j]
                    avg_w = (w_i + w_j) / 2.0
                    x_gap = max(0.0, max(x1_0, x2_0) - min(x1_1, x2_1))
                    y_gap = max(0.0, max(y1_0, y2_0) - min(y1_1, y2_1))
                    x_ov = max(0.0, min(x1_1, x2_1) - max(x1_0, x2_0))
                    y_ov = max(0.0, min(y1_1, y2_1) - max(y1_0, y2_0))
                    side_by_side = (y_ov > 0.0) and (x_gap <= max(20.0, 1.2 * avg_w))
                    same_col_frag = (x_ov >= 0.40 * min(w_i, w_j)) and (y_gap <= max(20.0, 1.2 * avg_w))
                    if not (side_by_side or same_col_frag):
                        continue
                    if img_src is not None and (x_gap > 2.0 or y_gap > 2.0):
                        if _has_dark_boundary_barrier_lines(img_src, sorted_lines[i], sorted_lines[j]):
                            continue
                    adj_v[i].append(j)
                    adj_v[j].append(i)

            seen_v = [False] * m
            for i in range(m):
                if seen_v[i]:
                    continue
                comp_idx = []
                q = [i]
                seen_v[i] = True
                while q:
                    cur = q.pop(0)
                    comp_idx.append(cur)
                    for nb in adj_v[cur]:
                        if not seen_v[nb]:
                            seen_v[nb] = True
                            q.append(nb)
                comp_idx.sort()
                final_groups.append([sorted_lines[k] for k in comp_idx])

    return final_groups


def _refine_light_bubble_boxes(
    raw_boxes: List[Dict[str, Any]],
    image: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    """
    Refines light speech-bubble detector boxes that cross exterior dark outlines (bubble
    borders or panel lines):
    1) Splits a single box spanning multiple distinct enclosed white bubbles.
    2) Splits a single box spanning diagonally-disjoint lobes of a conjoined peanut bubble
       whose opposite empty corners fall outside the bubble contour.
    3) Tightens a sloppy/tilted box that overshot across a border into an adjacent bubble
       back onto its actual enclosed ink (with accurate upright column count & angle).
    Leaves clean interior boxes untouched with negligible overhead.
    """
    if not raw_boxes or image is None or not hasattr(image, "shape") or image.size == 0:
        return raw_boxes

    h_img, w_img = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bubble_labels: Optional[np.ndarray] = None

    def _cluster_vertical_columns(gs: List[Tuple[int, int, int, int, int]]) -> List[List[Tuple[int, int, int, int, int]]]:
        if len(gs) <= 1:
            return [list(gs)] if gs else []
        med_cc = max(8.0, float(np.median([max(g[2] - g[0], g[3] - g[1]) for g in gs])))
        m = len(gs)
        adj = [[] for _ in range(m)]
        for i in range(m):
            ax1, ay1, ax2, ay2, _ = gs[i]
            for j in range(i + 1, m):
                bx1, by1, bx2, by2, _ = gs[j]
                x_ov = min(ax2, bx2) - max(ax1, bx1)
                y_ov = min(ay2, by2) - max(ay1, by1)
                x_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
                if x_ov > 0 or (y_ov > 0 and x_gap <= max(8.0, 0.35 * med_cc)):
                    adj[i].append(j)
                    adj[j].append(i)
        seen = [False] * m
        cols: List[List[Tuple[int, int, int, int, int]]] = []
        for i in range(m):
            if seen[i]:
                continue
            comp: List[Tuple[int, int, int, int, int]] = []
            q = [i]
            seen[i] = True
            while q:
                cur = q.pop(0)
                comp.append(gs[cur])
                for nb in adj[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
            cols.append(comp)
        cols.sort(key=lambda col: -max(g[2] for g in col))
        return cols

    def _build_sub_box(
        orig_box: Dict[str, Any],
        gs: List[Tuple[int, int, int, int, int]],
        cols: List[List[Tuple[int, int, int, int, int]]],
        owner: int,
        outline_mask_full: np.ndarray,
        rx1: int,
        ry1: int,
        bx1: int,
        by1: int,
        bx2: int,
        by2: int,
    ) -> Dict[str, Any]:
        tx1 = max(bx1, min(g[0] for g in gs))
        ty1 = max(by1, min(g[1] for g in gs))
        tx2 = min(bx2, max(g[2] for g in gs))
        ty2 = min(by2, max(g[3] for g in gs))
        tw = max(1, tx2 - tx1)
        th = max(1, ty2 - ty1)
        pad_in = max(6, min(20, int(round(0.10 * min(tw, th)))))

        oh, ow = outline_mask_full.shape[:2]

        def _strip_safe(sx1: int, sy1: int, sx2: int, sy2: int) -> bool:
            if sx2 <= sx1 or sy2 <= sy1:
                return False
            lbl_s = bubble_labels[sy1:sy2, sx1:sx2]
            if np.any((lbl_s > 0) & (lbl_s != owner)):
                return False
            oy1_s, oy2_s = max(0, sy1 - ry1), min(oh, sy2 - ry1)
            ox1_s, ox2_s = max(0, sx1 - rx1), min(ow, sx2 - rx1)
            if oy2_s > oy1_s and ox2_s > ox1_s and np.any(outline_mask_full[oy1_s:oy2_s, ox1_s:ox2_s]):
                return False
            return True

        nx1, ny1, nx2, ny2 = tx1, ty1, tx2, ty2
        for _ in range(pad_in):
            if nx1 > bx1 and _strip_safe(nx1 - 1, ny1, nx1, ny2):
                nx1 -= 1
            else:
                break
        for _ in range(pad_in):
            if nx2 < bx2 and _strip_safe(nx2, ny1, nx2 + 1, ny2):
                nx2 += 1
            else:
                break
        for _ in range(pad_in):
            if ny1 > by1 and _strip_safe(nx1, ny1 - 1, nx2, ny1):
                ny1 -= 1
            else:
                break
        for _ in range(pad_in):
            if ny2 < by2 and _strip_safe(nx1, ny2, nx2, ny2 + 1):
                ny2 += 1
            else:
                break

        col_rects = [
            (min(g[0] for g in col), min(g[1] for g in col), max(g[2] for g in col), max(g[3] for g in col))
            for col in cols if col
        ]
        tall_cols = sum(1 for c in col_rects if (c[3] - c[1]) >= (c[2] - c[0]) * 1.15)
        is_vert_cols = ((ny2 - ny1) >= (nx2 - nx1) * 0.85) and (tall_cols >= max(1, len(col_rects) // 2))
        if is_vert_cols and col_rects:
            sub_lines = [
                [[c[0], c[1]], [c[2], c[1]], [c[2], c[3]], [c[0], c[3]]]
                for c in col_rects
            ]
            sub_lc = len(col_rects)
        else:
            sub_lines = []
            sub_lc = max(1, int(orig_box.get("line_count", 1) or 1))

        new_b = dict(orig_box)
        new_b.update({
            "xmin": int(nx1),
            "ymin": int(ny1),
            "xmax": int(nx2),
            "ymax": int(ny2),
            "polygon": [[int(nx1), int(ny1)], [int(nx2), int(ny1)], [int(nx2), int(ny2)], [int(nx1), int(ny2)]],
            "angle": 0.0,
            "lines": sub_lines,
            "line_count": sub_lc,
        })
        return new_b

    refined: List[Dict[str, Any]] = []
    for box in raw_boxes:
        bx1 = max(0, min(w_img - 1, int(box.get("xmin", 0))))
        by1 = max(0, min(h_img - 1, int(box.get("ymin", 0))))
        bx2 = max(bx1 + 1, min(w_img, int(box.get("xmax", 0))))
        by2 = max(by1 + 1, min(h_img, int(box.get("ymax", 0))))
        bw, bh = bx2 - bx1, by2 - by1
        ang = float(box.get("angle", 0.0) or 0.0)

        if bw < 30 or bh < 30 or abs(ang) >= 15.0:
            refined.append(box)
            continue

        crop_g = gray[by1:by2, bx1:bx2]
        if crop_g.size == 0 or float(np.median(crop_g)) < 215.0:
            refined.append(box)
            continue

        b_ring = np.concatenate([crop_g[0, :], crop_g[-1, :], crop_g[:, 0], crop_g[:, -1]])
        if float(np.mean(b_ring < 140)) < 0.005:
            refined.append(box)
            continue

        pad = min(400, max(96, int(round(0.65 * max(bw, bh)))))
        rx1, ry1 = max(0, bx1 - pad), max(0, by1 - pad)
        rx2, ry2 = min(w_img, bx2 + pad), min(h_img, by2 + pad)
        sub_dark = (gray[ry1:ry2, rx1:rx2] < 160).astype(np.uint8) * 255
        n_cc, dlbl, dstats, _ = cv2.connectedComponentsWithStats(sub_dark)
        lx1, ly1, lx2, ly2 = bx1 - rx1, by1 - ry1, bx2 - rx1, by2 - ry1
        win_h, win_w = sub_dark.shape[:2]
        inner_dlbl = dlbl[ly1:ly2, lx1:lx2]
        inner_cids = np.unique(inner_dlbl)
        min_reach = max(12, min(48, int(round(0.28 * min(bw, bh)))))

        outline_cids = set()
        glyph_ccs: List[Tuple[int, int, int, int, int]] = []
        for cid in inner_cids:
            if cid == 0:
                continue
            cx, cy, cw, ch, area = [int(v) for v in dstats[cid]]
            in_px = int(np.count_nonzero(inner_dlbl == cid))
            out_px = area - in_px
            out_reach = max(lx1 - cx, ly1 - cy, (cx + cw) - lx2, (cy + ch) - ly2)
            out_sides = (
                int(lx1 - cx >= 8)
                + int(ly1 - cy >= 8)
                + int((cx + cw) - lx2 >= 8)
                + int((cy + ch) - ly2 >= 8)
            )
            touches_win_outer = (
                (cx <= 1 and rx1 > 0)
                or (cy <= 1 and ry1 > 0)
                or (cx + cw >= win_w - 1 and rx2 < w_img)
                or (cy + ch >= win_h - 1 and ry2 < h_img)
            )
            if out_reach >= min_reach and (
                out_px >= max(in_px * 1.5, 180)
                or ((touches_win_outer or out_sides >= 2) and out_px >= max(in_px * 0.75, 180))
            ):
                outline_cids.add(int(cid))
            elif in_px >= 8:
                gx1 = max(bx1, rx1 + cx)
                gy1 = max(by1, ry1 + cy)
                gx2 = min(bx2, rx1 + cx + cw)
                gy2 = min(by2, ry1 + cy + ch)
                if gx2 > gx1 and gy2 > gy1:
                    glyph_ccs.append((gx1, gy1, gx2, gy2, in_px))

        if not outline_cids or not glyph_ccs:
            refined.append(box)
            continue

        if bubble_labels is None:
            bubble_labels = compute_bubble_labels(image)
        if bubble_labels is None:
            refined.append(box)
            continue

        by_owner: Dict[int, List[Tuple[int, int, int, int, int]]] = {}
        for g in glyph_ccs:
            gx1, gy1, gx2, gy2, _ = g
            rx_g1, ry_g1 = max(0, gx1 - 6), max(0, gy1 - 6)
            rx_g2, ry_g2 = min(w_img, gx2 + 6), min(h_img, gy2 + 6)
            patch = bubble_labels[ry_g1:ry_g2, rx_g1:rx_g2]
            # Sample ONLY the outer 6px perimeter ring around the glyph (excluding its interior)
            # so hollow symbols like '♡', '○', '◎', or 'O' never get hijacked by their own interior hole label.
            ring_mask = np.ones(patch.shape, dtype=bool)
            ring_mask[gy1 - ry_g1:gy2 - ry_g1, gx1 - rx_g1:gx2 - rx_g1] = False
            ring_vals = patch[ring_mask]
            pos = ring_vals[ring_vals > 0]
            if pos.size == 0:
                pos = patch[patch > 0]
            owner = int(np.bincount(pos).argmax()) if pos.size > 0 else 0
            if owner > 0:
                by_owner.setdefault(owner, []).append(g)

        if not by_owner:
            refined.append(box)
            continue

        tot_area = sum(sum(g[4] for g in gs) for gs in by_owner.values())
        min_owner_area = max(80, int(round(tot_area * 0.04)))
        valid_owners = {
            ow: gs for ow, gs in by_owner.items()
            if sum(g[4] for g in gs) >= min_owner_area
        }
        if not valid_owners:
            refined.append(box)
            continue

        outline_mask_full = np.isin(dlbl, list(outline_cids))

        # Case 1: Box spans 2+ distinct enclosed white speech bubbles -> split per bubble
        if len(valid_owners) >= 2:
            owner_items = sorted(
                valid_owners.items(),
                key=lambda kv: (-max(g[2] for g in kv[1]), min(g[1] for g in kv[1]))
            )
            for ow, gs in owner_items:
                cols = _cluster_vertical_columns(gs)
                refined.append(_build_sub_box(box, gs, cols, ow, outline_mask_full, rx1, ry1, bx1, by1, bx2, by2))
            continue

        # Case 2: Single enclosing white bubble label
        owner, gs = next(iter(valid_owners.items()))
        cols = _cluster_vertical_columns(gs)

        # Case 2a: Conjoined diagonal multi-lobe peanut bubble split
        did_lobe_split = False
        if len(cols) >= 2 and bh >= bw * 0.80:
            col_bounds = [
                (min(g[0] for g in c), min(g[1] for g in c), max(g[2] for g in c), max(g[3] for g in c))
                for c in cols
            ]
            ref_col_w = max(16.0, float(np.median([cb[2] - cb[0] for cb in col_bounds])))
            k_cols = len(cols)
            lobe_adj = [[] for _ in range(k_cols)]
            for i in range(k_cols):
                ax1, ay1, ax2, ay2 = col_bounds[i]
                for j in range(i + 1, k_cols):
                    bx1_c, by1_c, bx2_c, by2_c = col_bounds[j]
                    y_ov = min(ay2, by2_c) - max(ay1, by1_c)
                    x_gap = max(0, max(ax1, bx1_c) - min(ax2, bx2_c))
                    min_col_h = max(1, min(ay2 - ay1, by2_c - by1_c))
                    diag_disjoint = (y_ov <= 0) and (x_gap >= max(24.0, 1.2 * ref_col_w))
                    waist_split = (
                        not diag_disjoint
                        and x_gap >= max(16.0, 0.45 * ref_col_w)
                        and y_ov < 0.45 * min_col_h
                        and _has_bubble_waist_pinch(
                            bubble_labels, owner,
                            ax1, ay1, ax2, ay2,
                            bx1_c, by1_c, bx2_c, by2_c,
                            is_norm=False,
                        )
                    )
                    if not (diag_disjoint or waist_split):
                        lobe_adj[i].append(j)
                        lobe_adj[j].append(i)

            seen_c = [False] * k_cols
            lobe_groups: List[List[int]] = []
            for i in range(k_cols):
                if seen_c[i]:
                    continue
                grp: List[int] = []
                q = [i]
                seen_c[i] = True
                while q:
                    cur = q.pop(0)
                    grp.append(cur)
                    for nb in lobe_adj[cur]:
                        if not seen_c[nb]:
                            seen_c[nb] = True
                            q.append(nb)
                grp.sort()
                lobe_groups.append(grp)

            if len(lobe_groups) >= 2:
                lobe_rects = [
                    (
                        min(col_bounds[ci][0] for ci in grp),
                        min(col_bounds[ci][1] for ci in grp),
                        max(col_bounds[ci][2] for ci in grp),
                        max(col_bounds[ci][3] for ci in grp),
                    )
                    for grp in lobe_groups
                ]
                all_pairs_exterior = True
                for i in range(len(lobe_rects)):
                    for j in range(i + 1, len(lobe_rects)):
                        a = lobe_rects[i]
                        b_r = lobe_rects[j]
                        c1 = bubble_labels[a[1]:a[3], b_r[0]:b_r[2]]
                        c2 = bubble_labels[b_r[1]:b_r[3], a[0]:a[2]]
                        out1 = float(np.mean(c1 != owner)) if c1.size > 0 else 0.0
                        out2 = float(np.mean(c2 != owner)) if c2.size > 0 else 0.0
                        if max(out1, out2) < 0.35:
                            all_pairs_exterior = False
                            break
                    if not all_pairs_exterior:
                        break

                if all_pairs_exterior:
                    lobe_groups.sort(key=lambda grp: (-max(col_bounds[ci][2] for ci in grp), min(col_bounds[ci][1] for ci in grp)))
                    for grp in lobe_groups:
                        sub_cols = [cols[ci] for ci in grp]
                        sub_gs = [g for c in sub_cols for g in c]
                        refined.append(
                            _build_sub_box(box, sub_gs, sub_cols, owner, outline_mask_full, rx1, ry1, bx1, by1, bx2, by2)
                        )
                    did_lobe_split = True

        if did_lobe_split:
            continue

        # Case 2b: Oversized/tilted box that crossed a border into a neighboring bubble or exterior
        tx1, ty1 = min(g[0] for g in gs), min(g[1] for g in gs)
        tx2, ty2 = max(g[2] for g in gs), max(g[3] for g in gs)
        sub_lbl = bubble_labels[by1:by2, bx1:bx2]
        foreign_frac = float(np.mean((sub_lbl > 0) & (sub_lbl != owner))) if sub_lbl.size > 0 else 0.0
        if foreign_frac >= 0.08 or (tx2 - tx1) < bw * 0.78 or (ty2 - ty1) < bh * 0.78:
            refined.append(_build_sub_box(box, gs, cols, owner, outline_mask_full, rx1, ry1, bx1, by1, bx2, by2))
        else:
            refined.append(box)

    return refined


def _compact_text_mask(mask: Optional[np.ndarray], max_dim: int = 1024) -> Optional[np.ndarray]:
    """Keeps CTD neural text probability map compact (<= 1024px, <1 MB RAM) for fast ROI upsampling."""
    if mask is None or not hasattr(mask, "shape") or mask.size == 0:
        return None
    m = mask[:, :, 0] if mask.ndim == 3 else mask
    if m.dtype != np.uint8:
        m = np.clip(m, 0, 255).astype(np.uint8)
    mh, mw = m.shape[:2]
    if max(mh, mw) > max_dim:
        sc = float(max_dim) / float(max(mh, mw))
        m = cv2.resize(
            m,
            (max(1, int(round(mw * sc))), max(1, int(round(mh * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(m)


_SHARED_CTD_ENGINES: Dict[bool, "ComicTextDetectorEngine"] = {}


def get_shared_ctd_engine(use_gpu: bool = True) -> "ComicTextDetectorEngine":
    """Returns a process-shared ComicTextDetectorEngine instance so OCR and Inpaint share one model in VRAM."""
    key = bool(use_gpu and (torch is not None and torch.cuda.is_available()))
    eng = _SHARED_CTD_ENGINES.get(key)
    if eng is None:
        eng = ComicTextDetectorEngine(use_gpu=key)
        _SHARED_CTD_ENGINES[key] = eng
    return eng


def predict_shared_ctd_text_mask(image: np.ndarray, use_gpu: bool = True) -> Optional[np.ndarray]:
    """Lazily runs CTD's UNet segmentation branch (~0.11s GPU) to obtain a compact neural text probability map."""
    if image is None or not hasattr(image, "shape") or image.size == 0:
        return None
    if not ComicTextDetectorEngine.is_available():
        return None
    try:
        eng = get_shared_ctd_engine(use_gpu=use_gpu)
        return eng.predict_text_mask(image)
    except Exception as e:
        logger.debug(f"Shared CTD neural mask prediction skipped: {e}")
        return None


class ComicTextDetectorEngine:
    """
    Wrapper around comic_text_detector.inference.TextDetector.
    Detects dialogue bubbles, onomatopoeia, and slanted text lines with high recall.
    """

    _cluster_lines_by_angle = staticmethod(_cluster_lines_by_angle)
    _has_dark_boundary_barrier_lines = staticmethod(_has_dark_boundary_barrier_lines)
    _refine_light_bubble_boxes = staticmethod(_refine_light_bubble_boxes)

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_gpu: bool = True,
        input_size: int = 1024,
        conf_thresh: float = 0.40,
        nms_thresh: float = 0.35,
    ):
        self.use_gpu = use_gpu and (torch is not None and torch.cuda.is_available())
        self.device = "cuda" if self.use_gpu else "cpu"
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

        self.model_path = self._resolve_model_path(model_path)
        self._detector = None

    @staticmethod
    def _resolve_model_path(model_path: Optional[str]) -> Optional[Path]:
        if model_path:
            p = Path(model_path)
            if p.is_file():
                return p

        for candidate in DEFAULT_CTD_WEIGHT_PATHS:
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def is_available(cls) -> bool:
        """Checks if comic_text_detector package and weights are both present."""
        try:
            import comic_text_detector
            for candidate in DEFAULT_CTD_WEIGHT_PATHS:
                if candidate.is_file():
                    return True
            return False
        except ImportError:
            return False

    def _ensure_loaded(self):
        if self._detector is not None:
            return
        if not self.model_path or not self.model_path.is_file():
            raise FileNotFoundError(
                f"Comic-Text-Detector weights not found at {self.model_path}. "
                f"Searched: {[str(p) for p in DEFAULT_CTD_WEIGHT_PATHS]}"
            )

        try:
            from comic_text_detector.inference import TextDetector
            logger.info(f"Loading Comic-Text-Detector from '{self.model_path}' on device '{self.device}'...")
            self._detector = TextDetector(
                str(self.model_path),
                input_size=self.input_size,
                device=self.device,
                act="leaky",
                conf_thresh=self.conf_thresh,
                nms_thresh=self.nms_thresh,
            )
            logger.info("Comic-Text-Detector loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Comic-Text-Detector: {e}", exc_info=True)
            raise

    def predict_text_mask(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Runs only CTD's neural UNet text-segmentation branch (skipping YOLO NMS, DBNet polygons,
        and OpenCV refine_mask) and returns a compact (<=1024px) uint8 probability map [0..255].
        """
        if image is None or not hasattr(image, "shape") or image.size == 0:
            return None
        self._ensure_loaded()
        det = self._detector
        if det is None or not hasattr(det, "net"):
            return None
        try:
            from comic_text_detector.inference import preprocess_img, postprocess_mask
            img_in, _, dw, dh = preprocess_img(
                image,
                input_size=det.input_size,
                device=det.device,
                half=getattr(det, "half", False),
                to_tensor=(getattr(det, "backend", "torch") == "torch"),
            )
            grad_ctx = torch.no_grad() if torch is not None else nullcontext()
            with grad_ctx:
                _, mask, _ = det.net(img_in)
            del img_in
            mask_np = postprocess_mask(mask)
            del mask
            h_m, w_m = mask_np.shape[:2]
            mask_np = mask_np[:max(1, h_m - int(dh)), :max(1, w_m - int(dw))]
            return _compact_text_mask(mask_np, max_dim=1024)
        except Exception as e:
            logger.warning(f"CTD neural mask-only inference error: {e}")
            return None
        finally:
            try:
                from app.core.hardware import cleanup_gpu_memory
                cleanup_gpu_memory(trim_ram=False)
            except Exception:
                pass

    def detect(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
        if image is None or image.size == 0:
            return [], None

        self._ensure_loaded()
        h_img, w_img = image.shape[:2]

        try:
            grad_ctx = torch.no_grad() if torch is not None else nullcontext()
            with grad_ctx:
                mask, mask_refined, blk_list = self._detector(image)
            del mask_refined
            mask_compact = _compact_text_mask(mask, max_dim=1024)
            del mask
        except Exception as e:
            logger.warning(f"CTD inference error: {e}", exc_info=True)
            return [], None

        raw_boxes = []
        for blk in blk_list:
            xyxy = getattr(blk, "xyxy", None)
            if not xyxy or len(xyxy) < 4:
                continue

            conf = float(getattr(blk, "prob", 1.0) or 1.0)
            blk_angle = float(getattr(blk, "angle", 0.0) or 0.0)
            lines = getattr(blk, "lines", [])

            if len(lines) == 0:
                bx1 = int(round(max(0, min(w_img - 1, xyxy[0]))))
                by1 = int(round(max(0, min(h_img - 1, xyxy[1]))))
                bx2 = int(round(max(bx1 + 1, min(w_img, xyxy[2]))))
                by2 = int(round(max(by1 + 1, min(h_img, xyxy[3]))))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                eff_angle = round(blk_angle, 1) if abs(blk_angle) >= 3.5 else 0.0
                poly = [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]
                raw_boxes.append({
                    "xmin": bx1,
                    "ymin": by1,
                    "xmax": bx2,
                    "ymax": by2,
                    "text": "",
                    "conf": conf,
                    "polygon": poly,
                    "angle": eff_angle,
                    "lines": [],
                    "line_count": 1,
                })
                continue

            line_clusters = _cluster_lines_by_angle(lines, img_src=image)
            for cl_lines in line_clusters:
                cl_line_data = []
                all_line_pts = []
                for ln in cl_lines:
                    ln_arr = np.asarray(ln, dtype=np.int32)
                    if len(ln_arr) >= 4:
                        cl_line_data.append(ln_arr.tolist())
                        all_line_pts.extend(ln_arr.tolist())

                if len(line_clusters) == 1:
                    bx1 = int(round(max(0, min(w_img - 1, xyxy[0]))))
                    by1 = int(round(max(0, min(h_img - 1, xyxy[1]))))
                    bx2 = int(round(max(bx1 + 1, min(w_img, xyxy[2]))))
                    by2 = int(round(max(by1 + 1, min(h_img, xyxy[3]))))
                else:
                    if not all_line_pts:
                        continue
                    all_arr = np.asarray(all_line_pts, dtype=np.int32)
                    bx1 = int(round(max(0, min(w_img - 1, all_arr[:, 0].min()))))
                    by1 = int(round(max(0, min(h_img - 1, all_arr[:, 1].min()))))
                    bx2 = int(round(max(bx1 + 1, min(w_img, all_arr[:, 0].max()))))
                    by2 = int(round(max(by1 + 1, min(h_img, all_arr[:, 1].max()))))

                if bx2 <= bx1 or by2 <= by1:
                    continue

                cl_angles = [_get_line_angle(ln) for ln in cl_lines]
                if len(line_clusters) == 1 and abs(blk_angle) >= 3.5:
                    eff_angle = round(blk_angle, 1)
                else:
                    med = float(np.median(cl_angles))
                    eff_angle = round(med, 1) if abs(med) >= 3.5 else 0.0

                if abs(eff_angle) >= 3.5 and len(all_line_pts) >= 4:
                    rect = cv2.minAreaRect(np.array(all_line_pts, dtype=np.float32))
                    box_pts = cv2.boxPoints(rect).astype(int).tolist()
                    poly = box_pts
                else:
                    poly = [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]

                raw_boxes.append({
                    "xmin": bx1,
                    "ymin": by1,
                    "xmax": bx2,
                    "ymax": by2,
                    "text": "",
                    "conf": conf,
                    "polygon": poly,
                    "angle": eff_angle,
                    "lines": cl_line_data,
                    "line_count": max(1, len(cl_line_data)),
                })

        raw_boxes = _refine_light_bubble_boxes(raw_boxes, image)
        return raw_boxes, mask_compact
