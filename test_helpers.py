from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np


def make_grid_points(height: int, width: int, x0: float = 90.0, y0: float = 100.0, step: float = 8.0) -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = x0 + xs.astype(np.float32) * step
    y = y0 + ys.astype(np.float32) * step
    return np.stack([x, y], axis=-1)


def make_grid_offsets(height: int, width: int) -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    dx = 0.35 + 0.08 * xs.astype(np.float32) + 0.02 * ys.astype(np.float32)
    dy = -0.20 + 0.05 * ys.astype(np.float32) - 0.01 * xs.astype(np.float32)
    return np.stack([dx, dy], axis=-1)


def make_synthetic_marker_data(height: int = 3, width: int = 4) -> Dict[str, np.ndarray]:
    origin_grid = make_grid_points(height, width)
    offset_grid = make_grid_offsets(height, width)
    current_grid = origin_grid + offset_grid

    return {
        "origin_grid": origin_grid,
        "offset_grid": offset_grid,
        "current_grid": current_grid,
        "origin_flat": origin_grid.reshape(-1, 2),
        "offset_flat": offset_grid.reshape(-1, 2),
        "current_flat": current_grid.reshape(-1, 2),
        "marker_dx_grid": offset_grid[..., 0],
        "marker_dy_grid": offset_grid[..., 1],
        "marker_dx_flat": offset_grid.reshape(-1, 2)[:, 0],
        "marker_dy_flat": offset_grid.reshape(-1, 2)[:, 1],
    }


def make_depth_map(height: int = 240, width: int = 240) -> np.ndarray:
    depth = np.zeros((height, width), dtype=np.float32)
    depth[108:140, 112:152] = 1.0
    depth[118:132, 124:144] = 1.8
    return depth


def write_episode_metadata(
    episode_dir: Path,
    episode_id: str = "episode_0001",
    theta: float = 0.0,
    phi: float = 0.0,
    L: float = 18.0,
    r: float = 4.0,
) -> None:
    payload = {
        "episode": {
            "episode_id": episode_id,
            "theta": theta,
            "phi": phi,
            "L": L,
            "r": r,
        }
    }
    (episode_dir / "metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def create_episode_dirs(episode_dir: Path) -> None:
    for name in [
        "depth",
        "marker_offset",
        "marker_origin",
        "marker_current",
        "marker_dx",
        "marker_dy",
    ]:
        (episode_dir / name).mkdir(parents=True, exist_ok=True)


def write_frame(
    episode_dir: Path,
    frame_index: int,
    *,
    depth: Optional[np.ndarray] = None,
    marker_origin: Optional[np.ndarray] = None,
    marker_current: Optional[np.ndarray] = None,
    marker_offset: Optional[np.ndarray] = None,
    marker_dx: Optional[np.ndarray] = None,
    marker_dy: Optional[np.ndarray] = None,
) -> str:
    stem = f"{frame_index:06d}"
    if depth is not None:
        np.save(episode_dir / "depth" / f"{stem}.npy", np.asarray(depth))
    if marker_origin is not None:
        np.save(episode_dir / "marker_origin" / f"{stem}.npy", np.asarray(marker_origin))
    if marker_current is not None:
        np.save(episode_dir / "marker_current" / f"{stem}.npy", np.asarray(marker_current))
    if marker_offset is not None:
        np.save(episode_dir / "marker_offset" / f"{stem}.npy", np.asarray(marker_offset))
    if marker_dx is not None:
        np.save(episode_dir / "marker_dx" / f"{stem}.npy", np.asarray(marker_dx))
    if marker_dy is not None:
        np.save(episode_dir / "marker_dy" / f"{stem}.npy", np.asarray(marker_dy))
    return stem


def write_minimal_calibration_json(path: Path) -> None:
    payload = {
        "mu0": [0.0, 0.0],
        "sigma0": [1.0, 1.0],
        "W": [[1.0, 0.0], [0.0, 1.0]],
        "b": [0.0, 0.0],
        "metadata": {"source": "smoke_test"},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def temp_project_dir(prefix: str = "task2_smoke_") -> Iterator[Path]:
    root = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
