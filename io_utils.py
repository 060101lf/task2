from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from config import EpisodeMetadata
from utils import ensure_dir, normalize_to_uint8, stable_frame_name, write_json


@dataclass
class EpisodePaths:
    root: Path
    warped_dir: Path
    depth_dir: Path
    marker_dx_dir: Path
    marker_dy_dir: Path
    marker_img_dir: Path
    marker_origin_dir: Path
    marker_current_dir: Path
    marker_offset_dir: Path
    xyz_dir: Path
    raw_img_dir: Path
    preview_dir: Path
    metadata_path: Path
    frame_log_path: Path
    force6d_path: Path
    slip_path: Path


def prepare_episode_dirs(output_dir: Path) -> EpisodePaths:
    ensure_dir(output_dir)
    paths = EpisodePaths(
        root=output_dir,
        warped_dir=ensure_dir(output_dir / "warped"),
        depth_dir=ensure_dir(output_dir / "depth"),
        marker_dx_dir=ensure_dir(output_dir / "marker_dx"),
        marker_dy_dir=ensure_dir(output_dir / "marker_dy"),
        marker_img_dir=ensure_dir(output_dir / "marker_img"),
        marker_origin_dir=ensure_dir(output_dir / "marker_origin"),
        marker_current_dir=ensure_dir(output_dir / "marker_current"),
        marker_offset_dir=ensure_dir(output_dir / "marker_offset"),
        xyz_dir=ensure_dir(output_dir / "xyz"),
        raw_img_dir=ensure_dir(output_dir / "raw_img"),
        preview_dir=ensure_dir(output_dir / "preview"),
        metadata_path=output_dir / "metadata.json",
        frame_log_path=output_dir / "timestamps.csv",
        force6d_path=output_dir / "force6d.csv",
        slip_path=output_dir / "slip.csv",
    )
    return paths


def save_metadata(paths: EpisodePaths, metadata: EpisodeMetadata, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {"episode": metadata}
    if extra:
        payload["runtime"] = extra
    write_json(paths.metadata_path, payload)


def save_frame_arrays(
    paths: EpisodePaths,
    frame_index: int,
    warped_img: Optional[np.ndarray],
    depth_map: Optional[np.ndarray],
    marker_dx: Optional[np.ndarray],
    marker_dy: Optional[np.ndarray],
    marker_img: Optional[np.ndarray] = None,
    marker_origin: Optional[np.ndarray] = None,
    marker_current: Optional[np.ndarray] = None,
    marker_offset: Optional[np.ndarray] = None,
    xyz_vector: Optional[np.ndarray] = None,
    raw_img: Optional[np.ndarray] = None,
    preview_img: Optional[np.ndarray] = None,
) -> None:
    name = stable_frame_name(frame_index)

    if warped_img is not None:
        cv2.imwrite(str(paths.warped_dir / f"{name}.png"), normalize_to_uint8(warped_img))
    if depth_map is not None:
        np.save(paths.depth_dir / f"{name}.npy", np.asarray(depth_map))
    if marker_dx is not None:
        np.save(paths.marker_dx_dir / f"{name}.npy", np.asarray(marker_dx))
    if marker_dy is not None:
        np.save(paths.marker_dy_dir / f"{name}.npy", np.asarray(marker_dy))
    if marker_img is not None:
        cv2.imwrite(str(paths.marker_img_dir / f"{name}.png"), normalize_to_uint8(marker_img))
    if marker_origin is not None:
        np.save(paths.marker_origin_dir / f"{name}.npy", np.asarray(marker_origin))
    if marker_current is not None:
        np.save(paths.marker_current_dir / f"{name}.npy", np.asarray(marker_current))
    if marker_offset is not None:
        np.save(paths.marker_offset_dir / f"{name}.npy", np.asarray(marker_offset))
    if xyz_vector is not None:
        np.save(paths.xyz_dir / f"{name}.npy", np.asarray(xyz_vector))
    if raw_img is not None:
        cv2.imwrite(str(paths.raw_img_dir / f"{name}.png"), normalize_to_uint8(raw_img))
    if preview_img is not None:
        cv2.imwrite(str(paths.preview_dir / f"{name}.png"), normalize_to_uint8(preview_img))


def write_frame_log(paths: EpisodePaths, rows: List[Dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(paths.frame_log_path, index=False)


def write_optional_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
