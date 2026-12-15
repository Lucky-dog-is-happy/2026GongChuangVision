#!/usr/bin/env python3
"""Interactive polygon zone划分 (partitioning) tool for rectified perspective images,
exporting polygon regions and geometry parameters to a YAML file.

Controls (Clickable Toolbar + Keyboard / Mouse):
  - Left Click       : Add polygon vertex (click near 1st vertex when >=3 pts to close)
  - Right Click / z  : Undo last vertex of current polygon
  - Enter / Space    : Finish & close current polygon (>=3 pts)
  - n / [Rename]     : Rename the latest completed polygon zone
  - c / [Clear]      : Cancel current unfinished polygon vertices
  - d / [Delete]     : Delete the latest completed polygon zone
  - s / [Save YAML]  : Save all polygon zones to YAML file
  - a / [Save As...] : Choose custom YAML path via file dialog and save
  - p / [Print]      : Print YAML content to terminal
  - ESC / q          : Quit

Usage examples:
  uv run python polygon_zones.py path/to/warped.png
  uv run python polygon_zones.py --image warped.png --output zones.yaml
  uv run python polygon_zones.py   # opens file chooser dialog to pick an image
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import cv2
import numpy as np


def _configure_qt_fontdir() -> None:
    """Point Qt5 OpenCV backend to an existing system font dir after `import cv2`."""
    current = os.environ.get("QT_QPA_FONTDIR", "")
    if current and os.path.isdir(current):
        return
    candidates = [
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/liberation",
        "/usr/share/fonts/TTF",
        "/usr/share/fonts/truetype/freefont",
        "/usr/share/fonts/truetype/noto",
        "/usr/share/fonts/truetype",
    ]
    for path in candidates:
        if os.path.isdir(path):
            os.environ["QT_QPA_FONTDIR"] = path
            return


_configure_qt_fontdir()

WIN_POLY = "Polygon Zone Editor (Left=add | Right/z=undo | Enter=close | s=save | a=save as | q=quit)"
TOOLBAR_HEIGHT = 44
ZONE_PALETTE = [
    (0, 220, 0),
    (255, 190, 0),
    (0, 165, 255),
    (220, 80, 255),
    (255, 255, 0),
    (60, 80, 255),
    (180, 255, 120),
    (255, 120, 180),
]


@dataclass
class PolygonZone:
    zone_id: int
    name: str
    points: list[tuple[int, int]]
    color_bgr: tuple[int, int, int]
    area_px: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    centroid: tuple[int, int]


def ensure_yaml_extension(path: Path) -> Path:
    if path.suffix.lower() in {".yaml", ".yml"}:
        return path
    return path.with_suffix(".yaml")


def choose_open_image_dialog(title: str = "选择透视校正后的图片") -> Path | None:
    """Open native file dialog to pick an image file."""
    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--file-selection",
            f"--title={title}",
            "--file-filter=Image files (*.png *.jpg *.jpeg *.bmp) | *.png *.jpg *.jpeg *.bmp",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip())
        return None

    tk_script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r=tk.Tk(); r.withdraw(); "
        "p=filedialog.askopenfilename(title=sys.argv[1], "
        "filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp'), ('All', '*.*')]); "
        "print(p or '')"
    )
    res = subprocess.run([sys.executable, "-c", tk_script, title], capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip())
    return None


def choose_save_yaml_dialog(default_path: Path, title: str = "另存为区块参数 YAML") -> Path | None:
    """Open native Save-As file dialog for YAML output."""
    initial = str(default_path.resolve())
    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            f"--title={title}",
            f"--filename={initial}",
            "--file-filter=YAML files (*.yaml *.yml) | *.yaml *.yml",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return ensure_yaml_extension(Path(res.stdout.strip()))
        return None

    tk_script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r=tk.Tk(); r.withdraw(); "
        "p=filedialog.asksaveasfilename(title=sys.argv[1], initialdir=sys.argv[2], "
        "initialfile=sys.argv[3], defaultextension='.yaml', "
        "filetypes=[('YAML', '*.yaml *.yml'), ('All', '*.*')]); "
        "print(p or '')"
    )
    res = subprocess.run(
        [sys.executable, "-c", tk_script, title, str(default_path.resolve().parent), default_path.name],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return ensure_yaml_extension(Path(res.stdout.strip()))
    return None


def prompt_zone_name_dialog(current_name: str) -> str | None:
    """Ask user for a custom polygon zone name via zenity or tkinter subprocess."""
    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--entry",
            "--title=重命名区块",
            "--text=请输入该多边形区块的名称 (例如 pick_area / lane_left):",
            f"--entry-text={current_name}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        return None

    tk_script = (
        "import sys, tkinter as tk; from tkinter import simpledialog; "
        "r=tk.Tk(); r.withdraw(); "
        "v=simpledialog.askstring('Rename Zone', 'Zone name:', initialvalue=sys.argv[1]); "
        "print(v.strip() if v else '')"
    )
    res = subprocess.run([sys.executable, "-c", tk_script, current_name], capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return None


def build_polygon_zone(
    zone_id: int,
    name: str,
    points: list[tuple[int, int]],
    color_bgr: tuple[int, int, int] | None = None,
) -> PolygonZone:
    """Compute polygon area, bounding box, and centroid from >=3 vertices."""
    if len(points) < 3:
        raise ValueError(f"Polygon requires at least 3 points, got {len(points)}")

    pts_arr = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
    area = float(cv2.contourArea(pts_arr))
    x, y, w, h = cv2.boundingRect(pts_arr)
    moments = cv2.moments(pts_arr)
    if moments["m00"] > 1e-6:
        cx = int(round(moments["m10"] / moments["m00"]))
        cy = int(round(moments["m01"] / moments["m00"]))
    else:
        cx = int(round(sum(p[0] for p in points) / len(points)))
        cy = int(round(sum(p[1] for p in points) / len(points)))

    chosen_color = color_bgr or ZONE_PALETTE[(zone_id - 1) % len(ZONE_PALETTE)]
    return PolygonZone(
        zone_id=zone_id,
        name=name,
        points=[(int(px), int(py)) for px, py in points],
        color_bgr=tuple(int(c) for c in chosen_color),
        area_px=area,
        bbox=(int(x), int(y), int(w), int(h)),
        centroid=(cx, cy),
    )


def serialize_zones_yaml(
    zones: list[PolygonZone],
    image_width: int,
    image_height: int,
    image_path: str = "",
) -> str:
    """Serialize polygon zones into clean, standard YAML text (no external pyyaml needed)."""
    w_safe = max(1, int(image_width))
    h_safe = max(1, int(image_height))
    lines = [
        "# Perspective Image Polygon Zones",
        f"image_path: {json.dumps(str(image_path), ensure_ascii=False)}",
        f"image_width: {int(image_width)}",
        f"image_height: {int(image_height)}",
        f"zone_count: {len(zones)}",
        "zones:",
    ]
    if not zones:
        lines[-1] = "zones: []"
        return "\n".join(lines) + "\n"

    for z in zones:
        bx, by, bw, bh = z.bbox
        cx, cy = z.centroid
        b, g, r = z.color_bgr
        lines.extend([
            f"  - id: {z.zone_id}",
            f"    name: {json.dumps(z.name, ensure_ascii=False)}",
            f"    color_bgr: [{b}, {g}, {r}]",
            f"    area_px: {round(z.area_px, 2)}",
            f"    bbox: [{bx}, {by}, {bw}, {bh}]",
            f"    centroid: [{cx}, {cy}]",
            "    points:",
        ])
        for px, py in z.points:
            lines.append(f"      - [{px}, {py}]")
        lines.append("    normalized_points:")
        for px, py in z.points:
            lines.append(f"      - [{px / w_safe:.6f}, {py / h_safe:.6f}]")

    return "\n".join(lines) + "\n"


def save_zones_yaml(
    yaml_path: Path,
    zones: list[PolygonZone],
    image_width: int,
    image_height: int,
    image_path: str = "",
) -> Path:
    """Write serialized polygon zones YAML to disk."""
    target = ensure_yaml_extension(Path(yaml_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    text = serialize_zones_yaml(zones, image_width, image_height, image_path=image_path)
    target.write_text(text, encoding="utf-8")
    return target


def render_polygon_editor(
    base_img: np.ndarray,
    zones: list[PolygonZone],
    current_pts: list[tuple[int, int]],
    hover_pt: tuple[int, int] | None,
    toast_text: str = "",
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Render filled polygons, active drawing preview, and clickable bottom toolbar."""
    h, w = base_img.shape[:2]
    vis = base_img.copy()

    # Semi-transparent fill for completed polygons
    if zones:
        overlay = vis.copy()
        for z in zones:
            pts_arr = np.asarray(z.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts_arr], z.color_bgr)
        cv2.addWeighted(overlay, 0.28, vis, 0.72, 0.0, vis)

    for z in zones:
        pts_arr = np.asarray(z.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_arr], isClosed=True, color=z.color_bgr, thickness=2)
        for px, py in z.points:
            cv2.circle(vis, (px, py), 4, z.color_bgr, -1)
        cx, cy = z.centroid
        label = f"#{z.zone_id} {z.name} ({z.area_px:.0f}px2)"
        cv2.putText(vis, label, (max(6, cx - 45), max(20, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
        cv2.putText(vis, label, (max(6, cx - 45), max(20, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, z.color_bgr, 1)

    # Active unfinished polygon
    if current_pts:
        for i in range(len(current_pts) - 1):
            cv2.line(vis, current_pts[i], current_pts[i + 1], (0, 255, 255), 2)
        if hover_pt is not None:
            cv2.line(vis, current_pts[-1], hover_pt, (0, 255, 255), 1)
            if len(current_pts) >= 3:
                dist0 = np.hypot(hover_pt[0] - current_pts[0][0], hover_pt[1] - current_pts[0][1])
                if dist0 <= 14.0:
                    cv2.circle(vis, current_pts[0], 10, (0, 255, 0), 2)
                    cv2.line(vis, current_pts[-1], current_pts[0], (0, 255, 0), 2)
        for idx, pt in enumerate(current_pts):
            c = (0, 255, 0) if idx == 0 else (0, 255, 255)
            cv2.circle(vis, pt, 5, c, -1)

    # Top status bar
    status = f"Zones: {len(zones)} | Drawing pts: {len(current_pts)} (Left=add, Right=undo, Enter=close)"
    cv2.rectangle(vis, (0, 0), (w, 28), (20, 24, 30), -1)
    cv2.putText(vis, status, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 250), 1)

    if toast_text:
        cv2.rectangle(vis, (8, 34), (min(w - 8, 18 + len(toast_text) * 9), 60), (20, 95, 45), -1)
        cv2.putText(vis, toast_text, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

    # Bottom clickable toolbar
    bar = np.full((TOOLBAR_HEIGHT, w, 3), (36, 41, 49), dtype=np.uint8)
    cv2.line(bar, (0, 0), (w, 0), (80, 90, 105), 1)
    buttons = [
        ("finish", "Finish", (45, 130, 85)),
        ("rename", "Rename(n)", (125, 95, 45)),
        ("clear", "Clear(c)", (90, 90, 95)),
        ("delete", "DelLast(d)", (65, 65, 145)),
        ("save", "Save(s)", (52, 120, 62)),
        ("save_as", "SaveAs(a)", (175, 110, 35)),
    ]
    hitboxes: dict[str, tuple[int, int, int, int]] = {}
    pad_x = 6
    gap = 6
    y1, y2 = 6, TOOLBAR_HEIGHT - 6
    btn_w = max(58, (w - pad_x * 2 - gap * (len(buttons) - 1)) // len(buttons))
    x = pad_x
    for action, label, bg in buttons:
        x2 = min(w - 4, x + btn_w)
        cv2.rectangle(bar, (x, y1), (x2, y2), bg, -1)
        cv2.rectangle(bar, (x, y1), (x2, y2), (190, 200, 210), 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx = x + max(3, (x2 - x - tw) // 2)
        ty = y1 + (y2 - y1 + th) // 2
        cv2.putText(bar, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        hitboxes[action] = (x, h + y1, x2, h + y2)
        x = x2 + gap

    return np.vstack([vis, bar]), hitboxes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw polygon zones on a perspective-rectified image and export parameters to YAML."
    )
    parser.add_argument("positional_image", nargs="?", default=None,
                        help="Path to the warped perspective image")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to the warped perspective image")
    parser.add_argument("--start-zone", "--zone-slot", dest="start_zone", type=int, choices=(1, 2), default=None,
                        help="Start zone slot (1 or 2); maps default output to track_zones1.yaml / track_zones2.yaml")
    parser.add_argument("--output", type=str, default=None,
                        help="Output YAML path (default prompts for start zone 1/2 -> track_zones1/2.yaml)")
    return parser


def prompt_start_zone(default_zone: int = 1) -> int:
    """启动时在终端询问当前划区所属的启动区（1 或 2）。"""
    while True:
        try:
            raw = input(
                f"请选择要绘制的启动区 [1=启动区1 (track_zones1.yaml), "
                f"2=启动区2 (track_zones2.yaml)] (默认 {default_zone}): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return default_zone
        if not raw:
            return default_zone
        if raw in ("1", "2"):
            return int(raw)
        print("输入无效，请输入 1 或 2。")


def resolve_zone_output_path(
    args: argparse.Namespace,
    img_path: Path | None = None,
    *,
    interactive: bool | None = None,
) -> tuple[int | None, Path | None]:
    """根据 CLI 参数或交互式询问确定启动区编号及默认分区 YAML 输出路径。"""
    if interactive is None:
        interactive = bool(sys.stdin is not None and sys.stdin.isatty())

    zone_slot: int | None = getattr(args, "start_zone", None)
    if zone_slot is None and args.output is None and interactive:
        zone_slot = prompt_start_zone(default_zone=1)

    if args.output is not None:
        return zone_slot, Path(args.output)
    if zone_slot in (1, 2):
        return zone_slot, Path(f"track_zones{zone_slot}.yaml")
    if img_path is not None:
        return zone_slot, img_path.with_name(f"{img_path.stem}_zones.yaml")
    return zone_slot, None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    zone_slot, yaml_path = resolve_zone_output_path(args, img_path=None)
    if zone_slot in (1, 2) and yaml_path is not None:
        print(f"[StartZone {zone_slot}] 默认分区保存路径: {yaml_path}")

    image_arg = args.image or args.positional_image
    if image_arg:
        img_path = Path(image_arg)
    else:
        chosen = choose_open_image_dialog()
        if chosen is None:
            print("[INFO] No image selected. Exiting.")
            return 0
        img_path = chosen

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[ERROR] Cannot read image: {img_path}", file=sys.stderr)
        return 1

    img_h, img_w = img.shape[:2]
    if yaml_path is None:
        yaml_path = img_path.with_name(f"{img_path.stem}_zones.yaml")

    zones: list[PolygonZone] = []
    current_pts: list[tuple[int, int]] = []
    ui_state: dict[str, object] = {
        "hover": None,
        "hitboxes": {},
        "pending_action": None,
        "toast": f"StartZone {zone_slot} -> {yaml_path.name}" if zone_slot in (1, 2) else "",
        "toast_until": time.time() + 2.5 if zone_slot in (1, 2) else 0.0,
    }

    def _finish_current_polygon() -> None:
        if len(current_pts) < 3:
            ui_state["toast"] = "Need >= 3 vertices to close polygon"
            ui_state["toast_until"] = time.time() + 1.8
            return
        next_id = (zones[-1].zone_id + 1) if zones else 1
        zone = build_polygon_zone(next_id, f"zone_{next_id}", current_pts)
        zones.append(zone)
        current_pts.clear()
        ui_state["toast"] = f"Added #{zone.zone_id} {zone.name}"
        ui_state["toast_until"] = time.time() + 1.8
        print(f"[Added] #{zone.zone_id} {zone.name}: {len(zone.points)} pts, area={zone.area_px:.1f}px2")

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
        ui_state["hover"] = (x, y) if 0 <= x < img_w and 0 <= y < img_h else None

        if event == cv2.EVENT_LBUTTONDOWN:
            if y >= img_h:
                for action, (x1, y1, x2, y2) in ui_state["hitboxes"].items():
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        ui_state["pending_action"] = action
                        return
                return
            px, py = int(np.clip(x, 0, img_w - 1)), int(np.clip(y, 0, img_h - 1))
            if len(current_pts) >= 3:
                dist0 = np.hypot(px - current_pts[0][0], py - current_pts[0][1])
                if dist0 <= 14.0:
                    _finish_current_polygon()
                    return
            current_pts.append((px, py))

        elif event == cv2.EVENT_LBUTTONDBLCLK and y < img_h:
            if len(current_pts) >= 3:
                _finish_current_polygon()

        elif event == cv2.EVENT_RBUTTONDOWN and y < img_h:
            if current_pts:
                current_pts.pop()

    cv2.namedWindow(WIN_POLY, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN_POLY, on_mouse)

    print(f"Polygon Zone Editor opened on: {img_path} ({img_w}x{img_h})")
    print("  Left-click=add vertex | Right-click/z=undo | Enter/Space=finish | n=rename | s=save | a=save as")

    try:
        while True:
            toast = ui_state["toast"] if time.time() < ui_state["toast_until"] else ""
            canvas, hitboxes = render_polygon_editor(
                img, zones, current_pts, ui_state["hover"], toast_text=toast
            )
            ui_state["hitboxes"] = hitboxes
            cv2.imshow(WIN_POLY, canvas)

            key = cv2.waitKey(15) & 0xFF
            action = ui_state["pending_action"]
            ui_state["pending_action"] = None

            if key in (27, ord("q")):
                break
            elif key in (13, 32) or action == "finish":
                _finish_current_polygon()
            elif key in (ord("z"), 8):  # z or Backspace
                if current_pts:
                    current_pts.pop()
            elif key == ord("c") or action == "clear":
                current_pts.clear()
                ui_state["toast"] = "Cleared active vertices"
                ui_state["toast_until"] = time.time() + 1.5
            elif key == ord("d") or action == "delete":
                if zones:
                    removed = zones.pop()
                    ui_state["toast"] = f"Deleted #{removed.zone_id} {removed.name}"
                    ui_state["toast_until"] = time.time() + 1.5
                    print(f"[Deleted] #{removed.zone_id} {removed.name}")
            elif key == ord("n") or action == "rename":
                if zones:
                    new_name = prompt_zone_name_dialog(zones[-1].name)
                    if new_name:
                        zones[-1].name = new_name
                        ui_state["toast"] = f"Renamed -> {new_name}"
                        ui_state["toast_until"] = time.time() + 1.8
                        print(f"[Renamed] #{zones[-1].zone_id} -> {new_name}")
            elif key == ord("p"):
                print("\n" + serialize_zones_yaml(zones, img_w, img_h, image_path=img_path.name))
            elif key == ord("s") or action == "save":
                saved = save_zones_yaml(yaml_path, zones, img_w, img_h, image_path=img_path.name)
                ui_state["toast"] = f"Saved: {saved.name}"
                ui_state["toast_until"] = time.time() + 2.5
                print(f"[Saved YAML] {saved} ({len(zones)} zone(s))")
            elif key == ord("a") or action == "save_as":
                chosen = choose_save_yaml_dialog(yaml_path)
                if chosen is not None:
                    yaml_path = chosen
                    saved = save_zones_yaml(yaml_path, zones, img_w, img_h, image_path=img_path.name)
                    ui_state["toast"] = f"Saved As: {saved.name}"
                    ui_state["toast_until"] = time.time() + 2.5
                    print(f"[Saved YAML As] {saved} ({len(zones)} zone(s))")
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
