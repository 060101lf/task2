from __future__ import annotations

"""Transform utilities for task2.

Coordinate convention for flattened marker points is [x, y], where x maps to
image column index and y maps to image row index.
"""

import math
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from schemas import CalibrationParams, TransformConfig


MarkerBundle = Dict[str, Any]


def rotation_matrix_2d(theta_deg: float) -> np.ndarray:
    theta = math.radians(theta_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def rotate_image(image: np.ndarray, theta_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    affine = cv2.getRotationMatrix2D(center, theta_deg, 1.0)
    return cv2.warpAffine(
        image,
        affine,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def normalize_marker_array(
    marker: Optional[np.ndarray],
    name: str,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, ...]]]:
    if marker is None:
        return None, None

    array = np.asarray(marker)
    original_shape = tuple(array.shape)

    if array.size == 0:
        return np.zeros((0, 2), dtype=np.float32), original_shape

    if array.ndim >= 2 and array.shape[-1] >= 2:
        flat = array.reshape(-1, array.shape[-1])[:, :2]
        return flat.astype(np.float32), original_shape

    if array.ndim == 2 and array.shape[0] == 2 and array.shape[1] != 2:
        flat = array.T[:, :2]
        return flat.astype(np.float32), original_shape

    if array.ndim == 1 and array.size % 2 == 0:
        flat = array.reshape(-1, 2)
        return flat.astype(np.float32), original_shape

    warnings.warn(
        f"{name} has unsupported shape {original_shape}; expected (N,2) or (H,W,2).",
        RuntimeWarning,
    )
    return None, original_shape


def restore_marker_shape(
    flat_points: Optional[np.ndarray],
    original_shape: Optional[Tuple[int, ...]],
) -> Optional[np.ndarray]:
    if flat_points is None or original_shape is None:
        return flat_points
    if len(original_shape) >= 2 and original_shape[-1] >= 2:
        target_shape = tuple(original_shape[:-1]) + (flat_points.shape[-1],)
        try:
            return flat_points.reshape(target_shape)
        except ValueError:
            return flat_points
    return flat_points


def marker_component(marker: Optional[np.ndarray], component_index: int) -> Optional[np.ndarray]:
    if marker is None:
        return None
    array = np.asarray(marker)
    if array.ndim >= 1 and array.shape[-1] >= 2:
        return array[..., component_index]
    flat, _ = normalize_marker_array(array, name="marker_component")
    if flat is None:
        return None
    return flat[:, component_index]


def build_marker_offset_from_components(
    marker_dx: Optional[np.ndarray],
    marker_dy: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if marker_dx is None or marker_dy is None:
        return None
    dx = np.asarray(marker_dx)
    dy = np.asarray(marker_dy)
    if dx.shape != dy.shape:
        warnings.warn(
            f"marker_dx shape {dx.shape} != marker_dy shape {dy.shape}; skip fallback stacking.",
            RuntimeWarning,
        )
        return None
    return np.stack([dx, dy], axis=-1)


def normalize_marker_bundle(
    marker_origin: Optional[np.ndarray],
    marker_current: Optional[np.ndarray],
    marker_offset: Optional[np.ndarray],
) -> MarkerBundle:
    flat_origin, origin_shape = normalize_marker_array(marker_origin, "marker_origin")
    flat_current, current_shape = normalize_marker_array(marker_current, "marker_current")
    flat_offset, offset_shape = normalize_marker_array(marker_offset, "marker_offset")

    return {
        "origin_raw": None if marker_origin is None else np.asarray(marker_origin),
        "current_raw": None if marker_current is None else np.asarray(marker_current),
        "offset_raw": None if marker_offset is None else np.asarray(marker_offset),
        "flat_origin": flat_origin,
        "flat_current": flat_current,
        "flat_offset": flat_offset,
        "origin_shape": origin_shape,
        "current_shape": current_shape,
        "offset_shape": offset_shape,
    }


def infer_marker_image_shape(
    depth_map: Optional[np.ndarray],
    marker_bundle: MarkerBundle,
) -> Tuple[int, int]:
    if depth_map is not None:
        return depth_map.shape[:2]

    for shape_key in ("origin_shape", "current_shape", "offset_shape"):
        shape = marker_bundle.get(shape_key)
        if shape and len(shape) >= 3 and shape[-1] >= 2:
            return int(shape[0]), int(shape[1])

    flat_origin = marker_bundle.get("flat_origin")
    if flat_origin is not None and len(flat_origin) > 0:
        xs = flat_origin[:, 0]
        ys = flat_origin[:, 1]
        return int(np.max(ys) + 1), int(np.max(xs) + 1)

    return 240, 240


def rotate_points(
    points: Optional[np.ndarray],
    theta_deg: float,
    image_shape: Tuple[int, int],
    original_shape: Optional[Tuple[int, ...]] = None,
    restore_shape_output: bool = False,
) -> Optional[np.ndarray]:
    flat, inferred_shape = normalize_marker_array(points, "rotate_points") if points is not None else (None, original_shape)
    if flat is None:
        return None
    h, w = image_shape[:2]
    center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    rot = rotation_matrix_2d(theta_deg)
    shifted = flat[:, :2] - center
    rotated = shifted @ rot.T + center
    return restore_marker_shape(rotated, original_shape or inferred_shape) if restore_shape_output else rotated


def rotate_vectors(
    vectors: Optional[np.ndarray],
    theta_deg: float,
    original_shape: Optional[Tuple[int, ...]] = None,
    restore_shape_output: bool = False,
) -> Optional[np.ndarray]:
    flat, inferred_shape = normalize_marker_array(vectors, "rotate_vectors") if vectors is not None else (None, original_shape)
    if flat is None:
        return None
    rot = rotation_matrix_2d(theta_deg)
    rotated = flat[:, :2] @ rot.T
    return restore_marker_shape(rotated, original_shape or inferred_shape) if restore_shape_output else rotated


def align_observation_to_canonical(
    depth_map: Optional[np.ndarray],
    marker_bundle: MarkerBundle,
    theta_deg: Optional[float],
    enabled: bool = False,
) -> Dict[str, Any]:
    image_shape = infer_marker_image_shape(depth_map, marker_bundle)
    if (not enabled) or theta_deg is None:
        return {
            "depth_map": depth_map,
            "marker_bundle": marker_bundle,
            "image_shape": image_shape,
        }

    aligned_bundle = {
        **marker_bundle,
        "flat_origin": rotate_points(
            marker_bundle.get("flat_origin"),
            -float(theta_deg),
            image_shape=image_shape,
        ),
        "flat_current": rotate_points(
            marker_bundle.get("flat_current"),
            -float(theta_deg),
            image_shape=image_shape,
        ),
        "flat_offset": rotate_vectors(
            marker_bundle.get("flat_offset"),
            -float(theta_deg),
        ),
    }
    return {
        "depth_map": rotate_image(depth_map, -float(theta_deg)) if depth_map is not None else None,
        "marker_bundle": aligned_bundle,
        "image_shape": image_shape,
    }


def compute_depth_cop(depth_map: np.ndarray, threshold: float) -> Tuple[float, float, np.ndarray]:
    depth = np.asarray(depth_map, dtype=np.float32)
    mask = depth > threshold
    if not np.any(mask):
        h, w = depth.shape[:2]
        return w / 2.0, h / 2.0, mask
    ys, xs = np.where(mask)
    weights = np.maximum(depth[ys, xs], 0.0)
    if float(weights.sum()) <= 0:
        return float(xs.mean()), float(ys.mean()), mask
    return float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights)), mask


def compute_delta_D_x(depth_map: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    _, grad_x = np.gradient(np.asarray(depth_map, dtype=np.float32))
    values = grad_x[mask]
    return float(np.mean(values)) if values.size else 0.0


def compute_marker_contact_mask(
    flat_origin: Optional[np.ndarray],
    flat_offset: Optional[np.ndarray],
    depth_mask: Optional[np.ndarray],
    marker_contact_threshold: float,
) -> np.ndarray:
    if flat_offset is None:
        return np.zeros((0,), dtype=bool)
    offsets = np.asarray(flat_offset, dtype=np.float32)
    disp_norm = np.linalg.norm(offsets[:, :2], axis=1)
    contact = disp_norm >= marker_contact_threshold
    if flat_origin is None or depth_mask is None:
        return contact

    points = np.asarray(flat_origin[:, :2], dtype=np.int32)
    h, w = depth_mask.shape[:2]
    inside = (
        (points[:, 0] >= 0)
        & (points[:, 0] < w)
        & (points[:, 1] >= 0)
        & (points[:, 1] < h)
    )
    in_depth = np.zeros_like(contact)
    if np.any(inside):
        clipped = points[inside].copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0, w - 1)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, h - 1)
        in_depth[inside] = depth_mask[clipped[:, 1], clipped[:, 0]]
    return contact | in_depth


def compute_raw_features(
    depth_map: Optional[np.ndarray],
    marker_bundle: MarkerBundle,
    transform_config: TransformConfig,
    image_shape: Tuple[int, int],
) -> Dict[str, float]:
    flat_origin = marker_bundle.get("flat_origin")
    flat_offset = marker_bundle.get("flat_offset")

    if depth_map is not None:
        h, w = depth_map.shape[:2]
        cop_x_abs, cop_y_abs, depth_mask = compute_depth_cop(
            depth_map, transform_config.depth_contact_threshold
        )
        delta_D_x = compute_delta_D_x(depth_map, depth_mask)
        cop_x = float(cop_x_abs - w / 2.0)
        cop_y = float(cop_y_abs - h / 2.0)
    else:
        h, w = image_shape[:2]
        cop_x_abs = w / 2.0
        cop_y_abs = h / 2.0
        depth_mask = None
        delta_D_x = 0.0
        cop_x = 0.0
        cop_y = 0.0

    marker_mask = compute_marker_contact_mask(
        flat_origin=flat_origin,
        flat_offset=flat_offset,
        depth_mask=depth_mask,
        marker_contact_threshold=transform_config.marker_contact_threshold,
    )

    delta_x = 0.0
    m_z_raw = 0.0
    if flat_offset is not None and flat_offset.size > 0:
        offsets = np.asarray(flat_offset, dtype=np.float32)
        if marker_mask.size != offsets.shape[0]:
            warnings.warn(
                f"Marker mask size mismatch: {marker_mask.size} != {offsets.shape[0]}; use all markers.",
                RuntimeWarning,
            )
            marker_mask = np.ones(offsets.shape[0], dtype=bool)

        if np.any(marker_mask):
            dx = offsets[marker_mask, 0]
            dy = offsets[marker_mask, 1]
            delta_x = float(np.mean(dx))

            if flat_origin is not None and flat_origin.shape[0] == offsets.shape[0]:
                pts = np.asarray(flat_origin, dtype=np.float32)[marker_mask, :2]
                if pts.size > 0:
                    xc = float(cop_x_abs) if depth_map is not None else float(np.mean(pts[:, 0]))
                    yc = float(cop_y_abs) if depth_map is not None else float(np.mean(pts[:, 1]))
                    m_z_raw = float(
                        np.sum((pts[:, 0] - xc) * dy - (pts[:, 1] - yc) * dx)
                    )

    m_y_raw = float(
        transform_config.alpha_m_y * delta_D_x + transform_config.beta_m_y * cop_x
    )

    return {
        "delta_x": delta_x,
        "m_z_raw": m_z_raw,
        "m_y_raw": m_y_raw,
        "CoP_x": cop_x,
        "CoP_y": cop_y,
        "CoP_x_abs": float(cop_x_abs),
        "CoP_y_abs": float(cop_y_abs),
        "delta_D_x": float(delta_D_x),
        "depth_contact_count": float(np.count_nonzero(depth_mask))
        if depth_mask is not None
        else 0.0,
        "marker_contact_count": float(np.count_nonzero(marker_mask))
        if marker_mask.size
        else 0.0,
    }


def normalize_raw_moment(raw_vector: np.ndarray, calib: CalibrationParams) -> np.ndarray:
    mu0 = np.asarray(calib.mu0, dtype=np.float32)
    sigma0 = np.asarray(calib.sigma0, dtype=np.float32)
    sigma0 = np.where(np.abs(sigma0) < 1e-6, 1.0, sigma0)
    return (np.asarray(raw_vector, dtype=np.float32) - mu0) / sigma0


def apply_linear_calibration(raw_vector: np.ndarray, calib: CalibrationParams) -> np.ndarray:
    normalized = normalize_raw_moment(raw_vector, calib)
    W = np.asarray(calib.W, dtype=np.float32)
    b = np.asarray(calib.b, dtype=np.float32)
    return W @ normalized + b


def align_yz_plane(moment_vector: np.ndarray, phi_deg: Optional[float], enabled: bool = False) -> np.ndarray:
    if (not enabled) or phi_deg is None:
        return np.asarray(moment_vector, dtype=np.float32)

    phi = math.radians(float(phi_deg))
    rot = np.array(
        [[math.cos(phi), math.sin(phi)], [-math.sin(phi), math.cos(phi)]],
        dtype=np.float32,
    )
    return rot @ np.asarray(moment_vector, dtype=np.float32)


def apply_transform_pipeline(
    depth_map: Optional[np.ndarray],
    marker_origin: Optional[np.ndarray] = None,
    marker_current: Optional[np.ndarray] = None,
    marker_offset: Optional[np.ndarray] = None,
    theta_deg: Optional[float] = None,
    phi_deg: Optional[float] = None,
    transform_config: Optional[TransformConfig] = None,
    calib: Optional[CalibrationParams] = None,
    marker_bundle: Optional[MarkerBundle] = None,
) -> Dict[str, float]:
    transform_config = transform_config or TransformConfig()
    normalized_bundle = marker_bundle or normalize_marker_bundle(
        marker_origin=marker_origin,
        marker_current=marker_current,
        marker_offset=marker_offset,
    )
    aligned = align_observation_to_canonical(
        depth_map=depth_map,
        marker_bundle=normalized_bundle,
        theta_deg=theta_deg,
        enabled=transform_config.use_theta_alignment,
    )
    raw = compute_raw_features(
        depth_map=aligned["depth_map"],
        marker_bundle=aligned["marker_bundle"],
        transform_config=transform_config,
        image_shape=aligned["image_shape"],
    )
    m_raw = np.array([raw["m_y_raw"], raw["m_z_raw"]], dtype=np.float32)
    m_cal = m_raw.copy() if calib is None else apply_linear_calibration(m_raw, calib)
    m_canon = align_yz_plane(m_cal, phi_deg, enabled=transform_config.use_phi_alignment)
    raw.update(
        {
            "m_y_cal": float(m_cal[0]),
            "m_z_cal": float(m_cal[1]),
            "m_y_canon": float(m_canon[0]),
            "m_z_canon": float(m_canon[1]),
        }
    )
    return raw


def load_calibration(path: Optional[str]) -> Optional[CalibrationParams]:
    if not path:
        return None
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return CalibrationParams(**payload)
