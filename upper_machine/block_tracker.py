"""Fixed-window multi-block motion tracker for detecting centroid displacement."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time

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


class BlockMotionTracker:
    """Track colored blocks across frames and flag whether each block moved over a fixed time window.

    Matching & motion rules:
      - Newly seen blocks default to `moved=False`.
      - Blocks are associated 1-to-1 by nearest neighbor within the same `color_id` and `max_match_dist_px`.
      - Disappeared blocks remain tracked for up to `max_lost_sec` to tolerate brief flicker/occlusion.
      - Displacement is measured against the oldest reference point retained inside `window_sec`.
      - A block is marked `moved=True` when Euclidean displacement exceeds `move_threshold_px`.
    """

    def __init__(
        self,
        move_threshold_px: float = 6.0,
        window_sec: float = 0.5,
        max_match_dist_px: float = 80.0,
        max_lost_sec: float = 0.5,
    ) -> None:
        if move_threshold_px < 0:
            raise ValueError(f"move_threshold_px must be >= 0, got {move_threshold_px}")
        if window_sec < 0:
            raise ValueError(f"window_sec must be >= 0, got {window_sec}")
        if max_match_dist_px < 0:
            raise ValueError(f"max_match_dist_px must be >= 0, got {max_match_dist_px}")
        if max_lost_sec < 0:
            raise ValueError(f"max_lost_sec must be >= 0, got {max_lost_sec}")

        self.move_threshold_px = float(move_threshold_px)
        self.window_sec = float(window_sec)
        self.max_match_dist_px = float(max_match_dist_px)
        self.max_lost_sec = float(max_lost_sec)
        self._next_track_id = 1
        self._tracks: list[_BlockTrack] = []

    def reset(self) -> None:
        """Clear all active block trajectories."""
        self._tracks.clear()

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

            # Retain at least one anchor sample at or before `ts - window_sec` (when available).
            while len(track.history) > 2 and track.history[1][0] <= cutoff:
                track.history.popleft()

            _ref_ts, ref_x, ref_y = track.history[0]
            disp = math.hypot(blk.cx - ref_x, blk.cy - ref_y)
            blk.moved = disp > self.move_threshold_px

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
