from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from config import load_config
from io_utils import (
    prepare_episode_dirs,
    save_frame_arrays,
    save_metadata,
    write_frame_log,
    write_optional_table,
)
from utils import normalize_to_uint8
from vitai_device import ViTaiGF225Device


WINDOW_NAME = "ViTai Episode Recorder"


def build_preview(frame_bundle) -> np.ndarray:
    panels = []

    if frame_bundle.warped_img is not None:
        warped = normalize_to_uint8(frame_bundle.warped_img)
        if warped.ndim == 2:
            warped = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        panels.append(warped)

    if frame_bundle.depth_map is not None:
        depth = normalize_to_uint8(frame_bundle.depth_map)
        depth = cv2.applyColorMap(depth, cv2.COLORMAP_TURBO)
        panels.append(depth)

    if frame_bundle.marker_img is not None:
        marker = normalize_to_uint8(frame_bundle.marker_img)
        if marker.ndim == 2:
            marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        panels.append(marker)

    if not panels:
        return np.zeros((240, 240, 3), dtype=np.uint8)

    target_h = min(panel.shape[0] for panel in panels)
    resized = []
    for panel in panels:
        h, w = panel.shape[:2]
        new_w = max(1, int(w * target_h / h))
        resized.append(cv2.resize(panel, (new_w, target_h)))
    return cv2.hconcat(resized)


def force6d_row(frame_index: int, force6d: np.ndarray) -> Dict[str, Any]:
    force = np.asarray(force6d, dtype=np.float32).reshape(-1)
    row: Dict[str, Any] = {"frame_index": frame_index, "force_dim": int(force.size)}
    for idx, value in enumerate(force):
        row[f"value_{idx}"] = float(value)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect one raw ViTai episode.")
    parser.add_argument("--output", required=True, help="Output episode directory.")
    parser.add_argument("--config", default=None, help="Optional config file path.")
    parser.add_argument("--episode-id", default=None, help="Override episode id.")
    parser.add_argument("--L", type=float, default=None, help="Screw exposed length.")
    parser.add_argument("--r", type=float, default=None, help="Screw radius.")
    parser.add_argument("--theta", type=float, default=None, help="Optional rough in-plane angle hint.")
    parser.add_argument("--phi", type=float, default=None, help="Optional rough roll angle hint around x.")
    parser.add_argument("--notes", default=None, help="Episode notes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output).expanduser().resolve()
    paths = prepare_episode_dirs(output_dir)

    episode_meta = config.episode
    if args.episode_id is not None:
        episode_meta.episode_id = args.episode_id
    if args.L is not None:
        episode_meta.L = args.L
    if args.r is not None:
        episode_meta.r = args.r
    if args.theta is not None:
        episode_meta.theta = args.theta
    if args.phi is not None:
        episode_meta.phi = args.phi
    if args.notes is not None:
        episode_meta.notes = args.notes

    device = ViTaiGF225Device(config.sensor)
    frame_rows: List[Dict[str, Any]] = []
    force_rows: List[Dict[str, Any]] = []
    slip_rows: List[Dict[str, Any]] = []
    frame_index = 0
    recording = False
    started_at = time.time()

    try:
        device.connect()
        device.maybe_calibrate()

        print("Connected to ViTai sensor.")
        print("Controls: r=start/stop recording, s=save metadata now, q=quit")
        print("theta/phi are optional rough hints; the main pipeline should not depend on them.")

        while True:
            frame = device.read()
            preview = build_preview(frame)
            status = "REC" if recording else "IDLE"
            cv2.putText(
                preview,
                f"{status} frame={frame_index}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if recording else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )

            if config.display.enabled:
                cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF if config.display.enabled else 255

            if key == ord("r"):
                recording = not recording
                print(f"Recording={'on' if recording else 'off'}")
            elif key == ord("s"):
                save_metadata(paths, episode_meta, extra={"saved_manually": True})
                print("Metadata saved.")
            elif key == ord("q"):
                break

            if not recording:
                continue

            frame_index += 1
            save_frame_arrays(
                paths=paths,
                frame_index=frame_index,
                warped_img=frame.warped_img,
                depth_map=frame.depth_map,
                marker_dx=frame.marker_dx,
                marker_dy=frame.marker_dy,
                marker_img=frame.marker_img if config.recording.save_marker_image else None,
                marker_origin=frame.marker_origin,
                marker_current=frame.marker_current,
                marker_offset=frame.marker_offset,
                xyz_vector=frame.xyz_vector if config.recording.save_xyz else None,
                raw_img=frame.raw_img if config.recording.save_raw_img else None,
                preview_img=preview if config.recording.save_preview else None,
            )

            frame_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_sensor": frame.timestamp,
                    "timestamp_host": time.time(),
                    "has_warped": frame.warped_img is not None,
                    "has_depth": frame.depth_map is not None,
                    "has_marker_offset": frame.marker_offset is not None,
                    "marker_offset_shape": tuple(np.asarray(frame.marker_offset).shape)
                    if frame.marker_offset is not None
                    else None,
                    "marker_origin_shape": tuple(np.asarray(frame.marker_origin).shape)
                    if frame.marker_origin is not None
                    else None,
                    "has_force6d": frame.force6d is not None,
                    "force6d_dim": int(np.asarray(frame.force6d).size) if frame.force6d is not None else 0,
                    "has_xyz": frame.xyz_vector is not None,
                    "slip_state": frame.slip_state_serializable,
                }
            )

            if frame.force6d is not None:
                force_rows.append(force6d_row(frame_index, frame.force6d))

            if frame.slip_state_serializable is not None:
                slip_rows.append(
                    {
                        "frame_index": frame_index,
                        "slip_state": frame.slip_state_serializable,
                    }
                )

    finally:
        runtime = {
            "num_frames": frame_index,
            "duration_sec": time.time() - started_at,
            "output_dir": str(output_dir),
        }
        save_metadata(paths, episode_meta, extra=runtime)
        write_frame_log(paths, frame_rows)
        write_optional_table(paths.force6d_path, force_rows)
        write_optional_table(paths.slip_path, slip_rows)
        device.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
