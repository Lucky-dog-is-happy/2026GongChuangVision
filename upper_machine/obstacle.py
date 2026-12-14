"""倒装 QR 摄像头黑色圆柱障碍物检测、IPM 俯视投影与赛道分区查找模块。

功能说明:
    1. 加载 `config.yaml` 与 `ipm_calibration.json` 中的障碍物阈值及单应性变换矩阵；
    2. 在 QR 摄像头画面中分割低亮度黑色连通域，通过面积、高宽比、旋转矩形填充度、凸包实心度与内部核心均值 V 筛选出黑色圆柱障碍物；
    3. 将障碍物底部接地中心 `(base_x, base_y)` 投影至俯视鸟瞰图（BEV）坐标，并查询 `track_zones.yaml` 所属赛道区域编号；
    4. 提供原图与俯视图上的检测框、分区多边形覆盖及落点高亮绘制。

使用示例:
    >>> import cv2
    >>> from upper_machine.obstacle import (
    ...     ObstacleDetectorConfig, apply_ipm_obstacle_overrides,
    ...     build_homography_from_ipm_json, load_zones_from_yaml, detect_black_obstacles
    ... )
    >>> # frame = cv2.imread("raw_images/digits_74.jpeg")
    >>> # cfg = ObstacleDetectorConfig.from_yaml("config.yaml")
    >>> # apply_ipm_obstacle_overrides(cfg, "ipm_calibration.json")
    >>> # H, td_size = build_homography_from_ipm_json("ipm_calibration.json", (frame.shape[1], frame.shape[0]))
    >>> # zones = load_zones_from_yaml("track_zones.yaml", td_size)
    >>> # obs, vis, mask = detect_black_obstacles(frame, cfg, H, zones=zones)
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .yaml_config import load_yaml_file

# DEFAULT_CONFIG_PATH: 仓库根目录默认 config.yaml 路径
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class ZonePolygon:
    """俯视图（BEV）中单个赛道多边形分区的几何描述。

    属性说明:
        zone_id (int): 分区数字编号（如 1~13，对应下位机协议 0x09）。
        name (str): 分区名称（如 'zone_4'）。
        points (np.ndarray): 多边形顶点坐标数组，shape 为 `(N, 2)` float32（俯视图空间）。
        color_bgr (tuple[int, int, int]): 可视化绘制时的 BGR 边框/填充色。
        centroid (tuple[int, int]): 俯视图内分区质心坐标 `(cx, cy)`，用于绘制名称标签。
    """
    zone_id: int
    name: str
    points: np.ndarray  # shape (N, 2) float32，俯视图像素坐标系
    color_bgr: tuple[int, int, int] = (0, 220, 0)
    centroid: tuple[int, int] = (0, 0)


@dataclass
class ObstacleInfo:
    """单个检测到的黑色圆柱障碍物详细信息。

    属性说明:
        cx, cy (int): 图像外接矩形中心点坐标（像素）。
        x, y, width, height (int): 图像轴对齐外接矩形框。
        area (float): 轮廓像素面积。
        base_x, base_y (int): 柱体底部接地中心点 `(x + w//2, y + h)`，作为单应性地面投影参考点。
        core_v (float): 轮廓内部腐蚀核区的平均亮度 V（越低越纯黑）。
        rot_fill (float): 轮廓面积与最小外接旋转矩形面积之比。
        solidity (float): 轮廓面积与凸包面积之比（实心度）。
        topdown_xy (tuple[float, float] | None): 经单应性映射后的俯视图坐标 `(tx, ty)`。
        zone_id (int | None): 落入的多边形分区 ID，未配置或落在区域外时为 None。
        zone_name (str | None): 落入的多边形分区名称。
    """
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
    """黑色圆柱障碍物检测算法参数配置（基准分辨率 640x480，大分辨率自动按比例缩放）。

    属性说明:
        flip_180 (bool): 是否将输入帧先旋转 180°（适配倒装 QR 摄像头）。
        v_max, s_max, h_min, h_max (int): HSV 黑色提取阈值。
        roi_y_min (int): 顶部有效区起始 Y 坐标（屏蔽远端背景杂物）。
        roi_left_x_max, roi_left_y_min (int): 左上角矩形屏蔽区（排除车体/支架边缘遮挡）。
        morph_kernel, open_ite, close_ite (int): 形态学矩形核尺寸及开/闭运算迭代次数。
        min_area, max_area (float): 640x480 基准下的最小/最大轮廓面积。
        min_hw_ratio (float): 最小高宽比 `h / w`（圆柱体呈竖直柱状）。
        min_rot_fill (float): 最小旋转矩形填充度。
        min_solidity (float): 最小凸包实心度。
        max_core_v (float): 内部腐蚀核区允许的最大平均亮度 V。
    """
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
        """从配置字典（完整 YAML 字典或其 `obstacle` 子节点）构建检测器参数对象。

        参数:
            data (dict): 解析后的配置字典。

        返回值:
            ObstacleDetectorConfig: 填充默认回退值后的配置实例。
        """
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
        """从 YAML 文件路径加载障碍物配置，若文件不存在则返回默认配置。

        参数:
            path (str | Path): YAML 配置文件路径，默认 `config.yaml`。

        返回值:
            ObstacleDetectorConfig: 加载的配置对象。
        """
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(load_yaml_file(p))


def build_perspective_homography(yaml_data: dict | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """根据 YAML 中的 `perspective` 四点标定参数构建 3x3 俯视单应性矩阵。

    支持 `src_quad`/`dst_quad`（无黑边矩形视角）或 `src_diamond`/`dst_diamond`（菱形全景），
    未配置时使用实测标定默认值。

    参数:
        yaml_data (dict | None): 解析后的 `config.yaml` 字典。

    返回值:
        tuple[np.ndarray, tuple[int, int]]: `(3x3 单应性矩阵, (输出俯视图宽, 输出俯视图高))`。
    """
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
    """从 `ipm_calibration.json` 读取四点标定并构建 3x3 俯视单应性矩阵。

    若当前相机分辨率 `frame_size` 与标定时的参考分辨率 `(ref_width, ref_height)` 不同，
    会自动按比例缩放源图像标定点 `src_pts`。

    参数:
        calib_path (str | Path): IPM 标定 JSON 文件路径。
        frame_size (tuple[int, int] | None): 当前输入视频帧的 `(宽, 高)`。

    返回值:
        tuple[np.ndarray, tuple[int, int]]: `(3x3 单应性矩阵, (BEV 宽, BEV 高))`。
    """
    data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    src = np.asarray(data["src_pts"], dtype=np.float32).reshape(4, 2)
    dst = np.asarray(data["dst_pts"], dtype=np.float32).reshape(4, 2)
    out_w = int(data["out_width"])
    out_h = int(data["out_height"])

    # 当运行时相机分辨率与标定基准分辨率不一致时，等比例缩放 src_pts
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
    """将 `ipm_calibration.json` 内附带的 `obstacle_overrides` 覆写参数应用到检测配置。

    用于使摄像头倒装标志、ROI 屏蔽框与 `max_core_v` 等参数随特定标定视角联动生效。

    参数:
        cfg (ObstacleDetectorConfig): 待更新的障碍物检测配置对象（原地修改）。
        calib_path (str | Path): IPM 标定 JSON 文件路径。

    返回值:
        ObstacleDetectorConfig: 更新后的 `cfg` 对象本身。
    """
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
    """从 `polygon_zones.py` 导出的 YAML（如 `track_zones.yaml`）加载命名多边形分区列表。

    若目标俯视图尺寸 `target_size` 与 YAML 标注尺寸不一致，会自动按比例缩放顶点与质心。

    参数:
        zones_yaml (str | Path): 分区 YAML 文件路径。
        target_size (tuple[int, int] | None): 目标俯视图尺寸 `(宽, 高)`，为 None 则按原尺寸加载。

    返回值:
        list[ZonePolygon]: 解析后的分区多边形对象列表。
    """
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
    """判断俯视图坐标点 `point_xy` 落入哪一个分区多边形内。

    参数:
        point_xy (tuple[float, float]): 俯视图坐标系下的点 `(tx, ty)`。
        zones (list[ZonePolygon]): 候选分区多边形列表。

    返回值:
        ZonePolygon | None: 第一个包含该点的分区对象（含边界）；均未命中返回 None。
    """
    pt = (float(point_xy[0]), float(point_xy[1]))
    for zone in zones:
        if cv2.pointPolygonTest(zone.points, pt, False) >= 0.0:
            return zone
    return None


def load_zone_mask_from_yaml(zones_yaml: str | Path, width: int = 640, height: int = 480) -> np.ndarray:
    """将多边形分区 YAML 栅格化为俯视图空间的二值有效区域掩码（255=区域内，0=区域外）。

    参数:
        zones_yaml (str | Path): 分区 YAML 文件路径。
        width (int): 目标掩码宽度（像素），默认 640。
        height (int): 目标掩码高度（像素），默认 480。

    返回值:
        np.ndarray: 尺寸为 `(height, width)` 的 uint8 二值掩码。
    """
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
    """在单帧图像中检测黑色圆柱障碍物，并可选计算俯视图落点与所在分区。

    参数:
        frame (np.ndarray): 输入 BGR 图像帧。
        cfg (ObstacleDetectorConfig | None): 检测配置对象，默认使用默认参数。
        homography (np.ndarray | None): 可选 3x3 俯视单应性矩阵（将接地底边点映射到 BEV）。
        zone_mask_topdown (np.ndarray | None): 可选 BEV 二值有效掩码，用于丢弃区域外误检。
        zones (list[ZonePolygon] | None): 可选命名多边形分区列表，用于判定 `zone_id` 与 `zone_name`。
        filter_by_zones (bool): 为 True 时仅保留落入 `zones` 内的障碍物。
        max_obstacles (int | None): 最多返回的障碍物数量（按面积降序截断）。

    返回值:
        tuple[list[ObstacleInfo], np.ndarray, np.ndarray]:
            `(按面积降序排列的障碍物列表, 摆正后的工作图像 work, 黑色二值掩码 mask)`。
    """
    if cfg is None:
        cfg = ObstacleDetectorConfig()

    # ── 1. 画面方向矫正与分辨率自适应缩放因子计算 ──
    work = cv2.flip(frame, -1) if cfg.flip_180 else frame.copy()
    h_img, w_img = work.shape[:2]
    scale_y = h_img / 480.0
    scale_x = w_img / 640.0
    area_scale = scale_x * scale_y
    min_area_scaled = cfg.min_area * area_scale
    max_area_scaled = cfg.max_area * area_scale

    # ── 2. HSV 黑色阈值分割 + ROI 顶部/左上角物理屏蔽 ──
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

    # ── 3. 形态学开闭运算去噪并连通孔洞 ──
    k_sz = max(1, int(cfg.morph_kernel))
    if k_sz % 2 == 0:
        k_sz += 1
    if k_sz > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
        if cfg.open_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=cfg.open_ite)
        if cfg.close_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=cfg.close_ite)

    # ── 4. 轮廓几何形态与内部核心纯黑度校验 ──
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

        # 最小外接旋转矩形填充度，剔除细长斜线阴影
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rot_fill = area / max(1.0, float(rw * rh))
        if rot_fill < cfg.min_rot_fill:
            continue

        # 凸包实心度校验
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(1.0, hull_area)
        if solidity < cfg.min_solidity:
            continue

        # 向内腐蚀 1 圈提取核心纯黑区域均值 V（排除边缘抗锯齿/地面阴影）
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = cnt - np.array([[[x, y]]], dtype=np.int32)
        cv2.drawContours(cnt_mask, [shifted], -1, 255, -1)
        eroded = cv2.erode(cnt_mask, erode_kernel, iterations=1)
        core_mask = eroded if np.any(eroded) else cnt_mask
        core_v = float(cv2.mean(hsv[y:y + h, x:x + w, 2], mask=core_mask)[0])
        if core_v > cfg.max_core_v:
            continue

        # ── 5. 底部接地中心点俯视透视映射与分区归属查询 ──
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

    # ── 6. 按面积从大到小排序并可选截断数量上限 ──
    obstacles.sort(key=lambda o: o.area, reverse=True)
    if max_obstacles is not None and max_obstacles > 0:
        obstacles = obstacles[:max_obstacles]
    return obstacles, work, mask


def draw_obstacles(display: np.ndarray, obstacles: list[ObstacleInfo]) -> None:
    """在原视画面上原地绘制障碍物矩形框、底边接地点与俯视分区标签。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        obstacles (list[ObstacleInfo]): 检测到的障碍物列表。
    """
    for idx, ob in enumerate(obstacles, start=1):
        # 最大目标使用绿色，其余目标使用橙黄色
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
    """在鸟瞰俯视图（BEV）上叠加半透明多边形分区，并高亮标记障碍物命中位置。

    参数:
        topdown_img (np.ndarray): 经透视变换后的鸟瞰 BGR 图像。
        zones (list[ZonePolygon]): 赛道分区多边形列表。
        obstacles (list[ObstacleInfo]): 含俯视图投影坐标的障碍物列表。

    返回值:
        np.ndarray: 叠加分区填色与障碍物标记的新可视化图像。
    """
    vis = topdown_img.copy()
    # occupied_ids: 当前有障碍物落入的分区 ID 集合（绘制时红色高亮）
    occupied_ids = {ob.zone_id for ob in obstacles if ob.zone_id is not None}

    # ── 1. 半透明填充分区并勾勒边界与分区名称 ──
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

    # ── 2. 绘制障碍物在俯视图中的投影圆点及所属分区标签 ──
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
