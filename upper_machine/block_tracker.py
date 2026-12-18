"""Fixed-window multi-block arc motion tracker for turntable detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time

import numpy as np

from .config import BlockInfo


@dataclass
class _BlockTrack:
    """Internal per-block trajectory state within the sliding time window."""

    track_id: int
    color_id: int
    cx: int
    cy: int
    last_seen: float
    history: deque[tuple[float, int, int]]
    moved: bool = False
    on_streak: int = 0
    off_streak: int = 0


def _dedup_spatial_points(
    history: deque[tuple[float, int, int]],
    min_step_px: float = 1.5,
) -> list[tuple[float, float]]:
    """Subsample trajectory points by spatial step so stationary clusters do not bias fits."""
    if not history:
        return []
    pts: list[tuple[float, float]] = [(float(history[0][1]), float(history[0][2]))]
    for _t, x, y in list(history)[1:-1]:
        fx, fy = float(x), float(y)
        if math.hypot(fx - pts[-1][0], fy - pts[-1][1]) >= min_step_px:
            pts.append((fx, fy))
    if len(history) > 1:
        lx, ly = float(history[-1][1]), float(history[-1][2])
        if math.hypot(lx - pts[-1][0], ly - pts[-1][1]) >= 0.5:
            pts.append((lx, ly))
        else:
            pts[-1] = (lx, ly)
    return pts


def _is_recently_stopped(
    history: deque[tuple[float, int, int]],
    now_ts: float,
    cur_x: float,
    cur_y: float,
    stop_window_sec: float,
    stop_threshold_px: float,
) -> bool:
    """Return True when the tail of the trajectory has remained stationary."""
    if stop_window_sec <= 0.0 or len(history) < 3:
        return False
    cutoff = now_ts - stop_window_sec
    recent = [(t, x, y) for (t, x, y) in history if t >= cutoff]
    if len(recent) < 3:
        return False
    if (now_ts - recent[0][0]) < stop_window_sec * 0.5:
        return False
    max_disp = max(math.hypot(x - cur_x, y - cur_y) for _t, x, y in recent)
    return max_disp <= stop_threshold_px


def _fit_line_and_circle(arr: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Compute orthogonal line RMS error and algebraic Kasa circle fit metrics."""
    xm = float(arr[:, 0].mean())
    ym = float(arr[:, 1].mean())
    u = arr[:, 0] - xm
    v = arr[:, 1] - ym

    s_uu = float(np.sum(u * u))
    s_vv = float(np.sum(v * v))
    s_uv = float(np.sum(u * v))

    trace = s_uu + s_vv
    disc = math.sqrt(max(0.0, (s_uu - s_vv) ** 2 + 4.0 * s_uv * s_uv))
    lambda_min = max(0.0, 0.5 * (trace - disc))
    line_rms = math.sqrt(lambda_min / len(arr))

    det = s_uu * s_vv - s_uv * s_uv
    if abs(det) < 1e-6:
        return None

    s_uuu = float(np.sum(u ** 3))
    s_vvv = float(np.sum(v ** 3))
    s_uvv = float(np.sum(u * v * v))
    s_vuu = float(np.sum(v * u * u))
    rhs1 = 0.5 * (s_uuu + s_uvv)
    rhs2 = 0.5 * (s_vvv + s_vuu)

    uc = (rhs1 * s_vv - rhs2 * s_uv) / det
    vc = (s_uu * rhs2 - s_uv * rhs1) / det
    xc = uc + xm
    yc = vc + ym

    radii = np.hypot(arr[:, 0] - xc, arr[:, 1] - yc)
    radius = float(np.mean(radii))
    circle_rms = float(np.sqrt(np.mean((radii - radius) ** 2)))
    return xc, yc, radius, circle_rms, line_rms


class BlockMotionTracker:
    """Track colored blocks and flag curved arc motion while ignoring linear translations.

    Matching & motion rules:
      - Newly seen blocks default to `moved=False`.
      - Blocks are associated 1-to-1 by nearest neighbor within the same `color_id` and `max_match_dist_px`.
      - Disappeared blocks remain tracked for up to `max_lost_sec` to tolerate brief flicker/occlusion.
      - Linear translations (horizontal, vertical, diagonal, or jittered straight motion) stay `moved=False`.
      - Curved circular-arc trajectories (such as turntable rotation) are flagged `moved=True` once sufficient
        sagitta, circle-fit superiority over line-fit, valid radius, and monotonic angular sweep are observed.
      - When a block settles at the tail of the window (`stop_window_sec`), `moved` recovers promptly to `False`.
    """

    def __init__(
        self,
        move_threshold_px: float = 6.0,
        window_sec: float = 0.9,
        max_match_dist_px: float = 80.0,
        max_lost_sec: float = 0.5,
        *,
        min_arc_radius_px: float = 35.0,
        max_arc_radius_px: float = 500.0,
        min_sweep_deg: float = 15.0,
        min_sagitta_ratio: float = 0.035,
    ) -> None:
        if move_threshold_px < 0:
            raise ValueError(f"move_threshold_px must be >= 0, got {move_threshold_px}")
        if window_sec < 0:
            raise ValueError(f"window_sec must be >= 0, got {window_sec}")
        if max_match_dist_px < 0:
            raise ValueError(f"max_match_dist_px must be >= 0, got {max_match_dist_px}")
        if max_lost_sec < 0:
            raise ValueError(f"max_lost_sec must be >= 0, got {max_lost_sec}")
        if min_arc_radius_px <= 0 or max_arc_radius_px <= min_arc_radius_px:
            raise ValueError(
                f"invalid arc radius bounds: [{min_arc_radius_px}, {max_arc_radius_px}]"
            )
        if min_sweep_deg <= 0:
            raise ValueError(f"min_sweep_deg must be > 0, got {min_sweep_deg}")
        if min_sagitta_ratio <= 0:
            raise ValueError(f"min_sagitta_ratio must be > 0, got {min_sagitta_ratio}")

        self.move_threshold_px = float(move_threshold_px)
        self.window_sec = float(window_sec)
        self.max_match_dist_px = float(max_match_dist_px)
        self.max_lost_sec = float(max_lost_sec)
        self.min_arc_radius_px = float(min_arc_radius_px)
        self.max_arc_radius_px = float(max_arc_radius_px)
        self.min_sweep_rad = math.radians(float(min_sweep_deg))
        self.min_sagitta_ratio = float(min_sagitta_ratio)

        self._next_track_id = 1
        self._tracks: list[_BlockTrack] = []

    def reset(self) -> None:
        """Clear all active block trajectories."""
        self._tracks.clear()

    def _is_arc_trajectory(self, history: deque[tuple[float, int, int]]) -> bool:
        """Check whether the buffered trajectory follows a smooth circular arc."""
        pts = _dedup_spatial_points(history, min_step_px=1.5)
        if len(pts) < 5:
            return False

        arr = np.asarray(pts, dtype=np.float64)
        diffs = np.diff(arr, axis=0)
        path_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        chord = arr[-1] - arr[0]
        chord_len = float(math.hypot(chord[0], chord[1]))

        min_chord_px = max(14.0, self.move_threshold_px * 2.2)
        if chord_len < min_chord_px or path_len < min_chord_px:
            return False
        if (chord_len / path_len) < 0.70:
            return False

        # Signed sagitta (perpendicular deviation from the chord) rejects straight translations.
        ux, uy = chord[0] / chord_len, chord[1] / chord_len
        rel = arr - arr[0]
        signed_d = rel[:, 0] * (-uy) + rel[:, 1] * ux
        inner = signed_d[1:-1]
        d_pos = float(np.max(inner)) if np.any(inner > 0) else 0.0
        d_neg = float(-np.min(inner)) if np.any(inner < 0) else 0.0
        h_max = max(d_pos, d_neg)
        h_opp = min(d_pos, d_neg)
        h_mean = abs(float(np.mean(inner)))

        min_sagitta_px = max(2.8, self.move_threshold_px * 0.5)
        if (
            h_max < min_sagitta_px
            or h_mean < (min_sagitta_px * 0.5)
            or (h_max / chord_len) < self.min_sagitta_ratio
        ):
            return False
        if h_opp > max(2.5, 0.45 * h_max):
            return False

        fit = _fit_line_and_circle(arr)
        if fit is None:
            return False
        xc, yc, radius, circle_rms, line_rms = fit
        if not (self.min_arc_radius_px <= radius <= self.max_arc_radius_px):
            return False

        max_circle_rms = max(2.8, self.move_threshold_px * 0.45)
        circle_superior = (
            circle_rms <= max_circle_rms
            and (
                (line_rms > 1e-6 and (circle_rms / line_rms) <= 0.72)
                or (circle_rms <= 0.85 and line_rms >= 1.05)
            )
        )
        if not circle_superior:
            return False

        # Monotonic angular progression around the fitted circle center rejects corners/zigzags.
        angles = np.arctan2(arr[:, 1] - yc, arr[:, 0] - xc)
        dtheta = np.arctan2(np.sin(np.diff(angles)), np.cos(np.diff(angles)))
        total_theta = float(np.sum(dtheta))
        if abs(total_theta) < self.min_sweep_rad:
            return False

        sign = 1.0 if total_theta > 0 else -1.0
        backwards = float(np.sum(np.maximum(0.0, -sign * dtheta)))
        if backwards > 0.15 * abs(total_theta):
            return False

        return True

    def _update_track_motion(self, track: _BlockTrack, ts: float) -> bool:
        """Update track hysteresis state and return the smoothed `moved` flag."""
        stop_win = min(0.25, self.window_sec * 0.4)
        stop_thresh = max(4.5, self.move_threshold_px * 0.75)
        if _is_recently_stopped(
            track.history, ts, track.cx, track.cy, stop_win, stop_thresh
        ):
            track.on_streak = 0
            track.off_streak = 2
            track.moved = False
            return False

        if self._is_arc_trajectory(track.history):
            track.on_streak += 1
            track.off_streak = 0
            if track.on_streak >= 2:
                track.moved = True
        else:
            track.off_streak += 1
            track.on_streak = 0
            if track.off_streak >= 2:
                track.moved = False

        return track.moved

    def update(self, blocks: list[BlockInfo], now: float | None = None) -> list[BlockInfo]:
        """Associate detections to active tracks and update `block.moved` in place."""
        ts = time.monotonic() if now is None else float(now)

        # Drop stale tracks that exceeded the occlusion grace period.
        self._tracks = [
            t for t in self._tracks if (ts - t.last_seen) <= self.max_lost_sec
        ]

        # Build greedy nearest-neighbor candidates constrained by same color_id.
        candidates: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            for b_idx, blk in enumerate(blocks):
                if track.color_id != blk.color_id:
                    continue
                dist = math.hypot(blk.cx - track.cx, blk.cy - track.cy)
                if dist <= self.max_match_dist_px:
                    candidates.append((dist, t_idx, b_idx))
        candidates.sort(key=lambda item: (item[0], self._tracks[item[1]].track_id, item[2]))

        matched_tracks: set[int] = set()
        matched_blocks: set[int] = set()
        cutoff = ts - self.window_sec

        for _dist, t_idx, b_idx in candidates:
            if t_idx in matched_tracks or b_idx in matched_blocks:
                continue
            matched_tracks.add(t_idx)
            matched_blocks.add(b_idx)

            track = self._tracks[t_idx]
            blk = blocks[b_idx]
            track.cx = int(blk.cx)
            track.cy = int(blk.cy)
            track.last_seen = ts
            track.history.append((ts, int(blk.cx), int(blk.cy)))

            # Retain samples inside [ts - window_sec, ts] plus at most one boundary anchor.
            while len(track.history) > 2 and track.history[1][0] <= cutoff:
                track.history.popleft()

            blk.moved = self._update_track_motion(track, ts)

        for b_idx, blk in enumerate(blocks):
            if b_idx in matched_blocks:
                continue
            blk.moved = False
            self._tracks.append(
                _BlockTrack(
                    track_id=self._next_track_id,
                    color_id=int(blk.color_id),
                    cx=int(blk.cx),
                    cy=int(blk.cy),
                    last_seen=ts,
                    history=deque([(ts, int(blk.cx), int(blk.cy))]),
                )
            )
            self._next_track_id += 1

        return blocks
