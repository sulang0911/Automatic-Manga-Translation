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

from app.core.ocr.base import calculate_polygon_angle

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


class ComicTextDetectorEngine:
    """
    Wrapper around comic_text_detector.inference.TextDetector.
    Detects dialogue bubbles, onomatopoeia, and slanted text lines with high recall.
    """

    _cluster_lines_by_angle = staticmethod(_cluster_lines_by_angle)
    _has_dark_boundary_barrier_lines = staticmethod(_has_dark_boundary_barrier_lines)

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

    def detect(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
        if image is None or image.size == 0:
            return [], None

        self._ensure_loaded()
        h_img, w_img = image.shape[:2]

        try:
            grad_ctx = torch.no_grad() if torch is not None else nullcontext()
            with grad_ctx:
                mask, mask_refined, blk_list = self._detector(image)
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

        return raw_boxes, mask_refined
