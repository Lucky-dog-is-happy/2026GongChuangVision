"""Solid black cylindrical obstacle detector calibrated for upside-down track QR camera."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .yaml_config import load_yaml_file

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class ZonePolygon:
    zone_id: int
    name: str
    points: np.ndarray  # shape (N, 2) float32 in top-down pixel coordinates
    color_bgr: tuple[int, int, int] = (0, 220, 0)
    centroid: tuple[int, int] = (0, 0)


@dataclass
class ObstacleInfo:
    cx: int
    cy: int
    x: int
    y: int
    width: int
    height: int
    area: float
    base_x: int
    base_y: int
    core_v: float
    rot_fill: float
    solidity: float
    topdown_xy: tuple[float, float] | None = None
    zone_id: int | None = None
    zone_name: str | None = None


@dataclass
class ObstacleDetectorConfig:
    flip_180: bool = True
    v_max: int = 70
    s_max: int = 130
    h_min: int = 0
    h_max: int = 180
    roi_y_min: int = 85
    roi_left_x_max: int = 260
    roi_left_y_min: int = 105
    morph_kernel: int = 3
    open_ite: int = 1
    close_ite: int = 1
    min_area: float = 160.0
    max_area: float = 30000.0
    min_hw_ratio: float = 0.90
    min_rot_fill: float = 0.42
    min_solidity: float = 0.55
    max_core_v: float = 32.0

    @classmethod
    def from_dict(cls, data: dict) -> "ObstacleDetectorConfig":
        obs = data.get("obstacle", data) if isinstance(data, dict) else {}
        if not isinstance(obs, dict):
            return cls()
        defaults = cls()
        return cls(
            flip_180=bool(obs.get("flip_180", defaults.flip_180)),
            v_max=int(obs.get("v_max", defaults.v_max)),
            s_max=int(obs.get("s_max", defaults.s_max)),
            h_min=int(obs.get("h_min", defaults.h_min)),
            h_max=int(obs.get("h_max", defaults.h_max)),
            roi_y_min=int(obs.get("roi_y_min", defaults.roi_y_min)),
            roi_left_x_max=int(obs.get("roi_left_x_max", defaults.roi_left_x_max)),
            roi_left_y_min=int(obs.get("roi_left_y_min", defaults.roi_left_y_min)),
            morph_kernel=int(obs.get("morph_kernel", defaults.morph_kernel)),
            open_ite=int(obs.get("open_ite", defaults.open_ite)),
            close_ite=int(obs.get("close_ite", defaults.close_ite)),
            min_area=float(obs.get("min_area", defaults.min_area)),
            max_area=float(obs.get("max_area", defaults.max_area)),
            min_hw_ratio=float(obs.get("min_hw_ratio", defaults.min_hw_ratio)),
            min_rot_fill=float(obs.get("min_rot_fill", defaults.min_rot_fill)),
            min_solidity=float(obs.get("min_solidity", defaults.min_solidity)),
            max_core_v=float(obs.get("max_core_v", defaults.max_core_v)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "ObstacleDetectorConfig":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(load_yaml_file(p))


def build_perspective_homography(yaml_data: dict | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """Build 3x3 bird's-eye homography from perspective config (or calibrated zero-border defaults)."""
    persp = (yaml_data or {}).get("perspective", {}) or {}
    if "src_quad" in persp and "dst_quad" in persp:
        src = persp["src_quad"]
        dst = persp["dst_quad"]
        default_w, default_h = 480, 763
    elif "src_diamond" in persp and "dst_diamond" in persp:
        src = persp["src_diamond"]
        dst = persp["dst_diamond"]
        default_w, default_h = 640, 480
    else:
        src = [[218.92, 160.06], [484.84, 160.85], [634.22, 335.57], [6.80, 327.29]]
        dst = [[0, 0], [479, 0], [479, 762], [0, 762]]
        default_w, default_h = 480, 763
    out_w = int(persp.get("out_width", default_w))
    out_h = int(persp.get("out_height", default_h))
    matrix = cv2.getPerspectiveTransform(
        np.asarray(src, dtype=np.float32),
        np.asarray(dst, dtype=np.float32),
    )
    return matrix, (out_w, out_h)


def build_homography_from_ipm_json(
    calib_path: str | Path,
    frame_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Build 3x3 homography from ipm_calibration.json, scaling src_pts to frame_size if needed."""
    data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    src = np.asarray(data["src_pts"], dtype=np.float32).reshape(4, 2)
    dst = np.asarray(data["dst_pts"], dtype=np.float32).reshape(4, 2)
    out_w = int(data["out_width"])
    out_h = int(data["out_height"])

    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
        ref_w = int(data.get("ref_width", fw))
        ref_h = int(data.get("ref_height", fh))
        if ref_w > 0 and ref_h > 0 and (fw, fh) != (ref_w, ref_h):
            src = src.copy()
            src[:, 0] *= fw / float(ref_w)
            src[:, 1] *= fh / float(ref_h)

    matrix = cv2.getPerspectiveTransform(src, dst)
    return matrix, (out_w, out_h)


def apply_ipm_obstacle_overrides(
    cfg: ObstacleDetectorConfig,
    calib_path: str | Path,
) -> ObstacleDetectorConfig:
    """Apply optional obstacle_overrides stored in ipm_calibration.json."""
    data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    ov = data.get("obstacle_overrides")
    if not isinstance(ov, dict):
        return cfg
    if "flip_180" in ov:
        cfg.flip_180 = bool(ov["flip_180"])
    if "roi_y_min" in ov:
        cfg.roi_y_min = int(ov["roi_y_min"])
    if "roi_left_x_max" in ov:
        cfg.roi_left_x_max = int(ov["roi_left_x_max"])
    if "roi_left_y_min" in ov:
        cfg.roi_left_y_min = int(ov["roi_left_y_min"])
    if "max_core_v" in ov:
        cfg.max_core_v = float(ov["max_core_v"])
    if "v_max" in ov:
        cfg.v_max = int(ov["v_max"])
    if "s_max" in ov:
        cfg.s_max = int(ov["s_max"])
    return cfg


def load_zones_from_yaml(
    zones_yaml: str | Path,
    target_size: tuple[int, int] | None = None,
) -> list[ZonePolygon]:
    """Load named polygon zones from polygon_zones.py YAML output."""
    data = load_yaml_file(zones_yaml)
    src_w = int(data.get("image_width", target_size[0] if target_size else 1200))
    src_h = int(data.get("image_height", target_size[1] if target_size else 1000))
    sx = (target_size[0] / float(src_w)) if (target_size and src_w > 0) else 1.0
    sy = (target_size[1] / float(src_h)) if (target_size and src_h > 0) else 1.0

    zones: list[ZonePolygon] = []
    for idx, z in enumerate(data.get("zones", []) or [], start=1):
        raw_pts = z.get("points", [])
        if len(raw_pts) < 3:
            continue
        pts = np.asarray(raw_pts, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= sx
        pts[:, 1] *= sy

        raw_col = z.get("color_bgr", [0, 220, 0])
        color = (int(raw_col[0]), int(raw_col[1]), int(raw_col[2])) if len(raw_col) >= 3 else (0, 220, 0)
        raw_cent = z.get("centroid")
        if raw_cent and len(raw_cent) >= 2:
            cent = (int(round(float(raw_cent[0]) * sx)), int(round(float(raw_cent[1]) * sy)))
        else:
            cent = (int(round(float(pts[:, 0].mean()))), int(round(float(pts[:, 1].mean()))))

        zones.append(
            ZonePolygon(
                zone_id=int(z.get("id", idx)),
                name=str(z.get("name", f"zone_{idx}")),
                points=pts,
                color_bgr=color,
                centroid=cent,
            )
        )
    return zones


def locate_point_in_zones(
    point_xy: tuple[float, float],
    zones: list[ZonePolygon],
) -> ZonePolygon | None:
    """Return the first ZonePolygon containing point_xy (top-down coordinates), or None."""
    pt = (float(point_xy[0]), float(point_xy[1]))
    for zone in zones:
        if cv2.pointPolygonTest(zone.points, pt, False) >= 0.0:
            return zone
    return None


def load_zone_mask_from_yaml(zones_yaml: str | Path, width: int = 640, height: int = 480) -> np.ndarray:
    """Create a binary mask from polygon_zones.py YAML output."""
    data = load_yaml_file(zones_yaml)
    mask_w = int(data.get("image_width", width))
    mask_h = int(data.get("image_height", height))
    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for z in data.get("zones", []) or []:
        pts = z.get("points", [])
        if len(pts) >= 3:
            arr = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [arr], 255)
    if (mask_w, mask_h) != (width, height):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def detect_black_obstacles(
    frame: np.ndarray,
    cfg: ObstacleDetectorConfig | None = None,
    homography: np.ndarray | None = None,
    zone_mask_topdown: np.ndarray | None = None,
    zones: list[ZonePolygon] | None = None,
    filter_by_zones: bool = False,
    max_obstacles: int | None = None,
) -> tuple[list[ObstacleInfo], np.ndarray, np.ndarray]:
    """Detect solid black cylindrical obstacles in a frame.

    Returns (obstacles_sorted_by_area, upright_frame, binary_mask).
    """
    if cfg is None:
        cfg = ObstacleDetectorConfig()

    work = cv2.flip(frame, -1) if cfg.flip_180 else frame.copy()
    h_img, w_img = work.shape[:2]
    scale_y = h_img / 480.0
    scale_x = w_img / 640.0
    area_scale = scale_x * scale_y
    min_area_scaled = cfg.min_area * area_scale
    max_area_scaled = cfg.max_area * area_scale

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    lower = np.array([min(cfg.h_min, cfg.h_max), 0, 0], dtype=np.uint8)
    upper = np.array([max(cfg.h_min, cfg.h_max), cfg.s_max, cfg.v_max], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    y_min = int(round(cfg.roi_y_min * scale_y))
    left_x = int(round(cfg.roi_left_x_max * scale_x))
    left_y = int(round(cfg.roi_left_y_min * scale_y))
    if y_min > 0:
        mask[:y_min, :] = 0
    if left_y > 0 and left_x > 0:
        mask[:left_y, :left_x] = 0

    k_sz = max(1, int(cfg.morph_kernel))
    if k_sz % 2 == 0:
        k_sz += 1
    if k_sz > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
        if cfg.open_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=cfg.open_ite)
        if cfg.close_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=cfg.close_ite)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    erode_kernel = np.ones((5, 5), dtype=np.uint8)
    obstacles: list[ObstacleInfo] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_scaled or area > max_area_scaled:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 0 or h < int(w * cfg.min_hw_ratio):
            continue

        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rot_fill = area / max(1.0, float(rw * rh))
        if rot_fill < cfg.min_rot_fill:
            continue

        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(1.0, hull_area)
        if solidity < cfg.min_solidity:
            continue

        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = cnt - np.array([[[x, y]]], dtype=np.int32)
        cv2.drawContours(cnt_mask, [shifted], -1, 255, -1)
        eroded = cv2.erode(cnt_mask, erode_kernel, iterations=1)
        core_mask = eroded if np.any(eroded) else cnt_mask
        core_v = float(cv2.mean(hsv[y:y + h, x:x + w, 2], mask=core_mask)[0])
        if core_v > cfg.max_core_v:
            continue

        base_x = int(x + w // 2)
        base_y = int(y + h)
        topdown_xy: tuple[float, float] | None = None
        zone_id: int | None = None
        zone_name: str | None = None
        if homography is not None:
            pt = np.array([[[float(base_x), float(base_y)]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pt, homography)[0][0]
            tx, ty = float(mapped[0]), float(mapped[1])
            topdown_xy = (tx, ty)
            if zone_mask_topdown is not None:
                zh, zw = zone_mask_topdown.shape[:2]
                ix, iy = int(round(tx)), int(round(ty))
                if not (0 <= ix < zw and 0 <= iy < zh and zone_mask_topdown[iy, ix] > 0):
                    continue
            if zones:
                matched_zone = locate_point_in_zones(topdown_xy, zones)
                if matched_zone is not None:
                    zone_id = matched_zone.zone_id
                    zone_name = matched_zone.name
                elif filter_by_zones:
                    continue

        obstacles.append(
            ObstacleInfo(
                cx=int(x + w // 2),
                cy=int(y + h // 2),
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                area=area,
                base_x=base_x,
                base_y=base_y,
                core_v=core_v,
                rot_fill=rot_fill,
                solidity=solidity,
                topdown_xy=topdown_xy,
                zone_id=zone_id,
                zone_name=zone_name,
            )
        )

    obstacles.sort(key=lambda o: o.area, reverse=True)
    if max_obstacles is not None and max_obstacles > 0:
        obstacles = obstacles[:max_obstacles]
    return obstacles, work, mask


def draw_obstacles(display: np.ndarray, obstacles: list[ObstacleInfo]) -> None:
    """Draw detected black cylindrical obstacles onto display image in place."""
    for idx, ob in enumerate(obstacles, start=1):
        color = (0, 255, 0) if idx == 1 else (0, 180, 255)
        cv2.rectangle(display, (ob.x, ob.y), (ob.x + ob.width, ob.y + ob.height), color, 2)
        cv2.circle(display, (ob.base_x, ob.base_y), 4, (0, 0, 255), -1)
        zone_tag = f" [{ob.zone_name}]" if ob.zone_name else ""
        label = f"Obs#{idx}{zone_tag} {ob.width}x{ob.height} A={ob.area:.0f} V={ob.core_v:.0f}"
        cv2.putText(display, label, (ob.x, max(16, ob.y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
        if ob.topdown_xy is not None:
            tx, ty = ob.topdown_xy
            td_label = f"TD=({tx:.0f},{ty:.0f})" + (f" -> {ob.zone_name}" if ob.zone_name else "")
            cv2.putText(display, td_label,
                        (ob.x, min(display.shape[0] - 6, ob.y + ob.height + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)


def draw_topdown_zones(
    topdown_img: np.ndarray,
    zones: list[ZonePolygon],
    obstacles: list[ObstacleInfo],
) -> np.ndarray:
    """Overlay annotated polygon zones and obstacle top-down projections on BEV image."""
    vis = topdown_img.copy()
    occupied_ids = {ob.zone_id for ob in obstacles if ob.zone_id is not None}

    if zones:
        overlay = vis.copy()
        for zone in zones:
            pts_i = np.round(zone.points).astype(np.int32).reshape((-1, 1, 2))
            if zone.zone_id in occupied_ids:
                cv2.fillPoly(overlay, [pts_i], (0, 0, 255))
            else:
                cv2.fillPoly(overlay, [pts_i], zone.color_bgr)
        cv2.addWeighted(overlay, 0.28, vis, 0.72, 0.0, vis)

        for zone in zones:
            pts_i = np.round(zone.points).astype(np.int32).reshape((-1, 1, 2))
            is_occ = zone.zone_id in occupied_ids
            edge_col = (0, 0, 255) if is_occ else zone.color_bgr
            cv2.polylines(vis, [pts_i], isClosed=True, color=edge_col, thickness=3 if is_occ else 1)
            cx, cy = zone.centroid
            cv2.putText(vis, zone.name, (max(4, cx - 28), max(16, cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            cv2.putText(vis, zone.name, (max(4, cx - 28), max(16, cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, edge_col, 1)

    for idx, ob in enumerate(obstacles, start=1):
        if ob.topdown_xy is None:
            continue
        tx, ty = int(round(ob.topdown_xy[0])), int(round(ob.topdown_xy[1]))
        cv2.circle(vis, (tx, ty), 9, (0, 255, 255), -1)
        cv2.circle(vis, (tx, ty), 10, (0, 0, 0), 2)
        tag = f"#{idx} {ob.zone_name or 'outside'}"
        cv2.putText(vis, tag, (tx + 12, max(20, ty + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3)
        cv2.putText(vis, tag, (tx + 12, max(20, ty + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)

    return vis
