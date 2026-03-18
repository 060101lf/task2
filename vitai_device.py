from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from config import SensorConfig
from transforms import marker_component


def _try_import_pyvitaisdk(extra_path: Optional[str] = None):
    if extra_path:
        expanded = os.path.abspath(os.path.expanduser(extra_path))
        if expanded not in sys.path:
            sys.path.insert(0, expanded)
    import pyvitaisdk  # type: ignore

    return pyvitaisdk


def _load_sdk():
    try:
        return _try_import_pyvitaisdk()
    except ModuleNotFoundError:
        pass

    env_candidates = [
        os.environ.get("VITAI_SDK_ROOT"),
        os.environ.get("VITAI_SDK_WHEEL"),
    ]
    import_errors = []
    for candidate in env_candidates:
        if not candidate:
            continue
        try:
            return _try_import_pyvitaisdk(candidate)
        except ModuleNotFoundError as exc:
            import_errors.append(f"{candidate}: {exc}")

    details = "\n".join(import_errors) if import_errors else "No extra SDK path was provided."
    raise ModuleNotFoundError(
        "Failed to import pyvitaisdk.\n"
        "Install the ViTai SDK wheel into the active environment, for example:\n"
        "  pip install /path/to/pyvitaisdk-*.whl\n"
        "Or provide one of these environment variables before running:\n"
        "  VITAI_SDK_ROOT=/path/to/unpacked_sdk_root\n"
        "  VITAI_SDK_WHEEL=/path/to/pyvitaisdk-*.whl\n"
        f"Import attempts:\n{details}"
    )


def _stable_enum_or_str(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "name"):
        return value.name
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.reshape(-1)[0].item()
        return str(value.tolist())
    return str(value)


def _normalize_force6d(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except Exception:
        warnings.warn("force6d cannot be converted to float array; skip this field.", RuntimeWarning)
        return None

    if arr.size == 0:
        return None

    flat = arr.reshape(-1)
    if flat.size < 6:
        warnings.warn(
            f"force6d has size {flat.size}, expected >= 6; keep flattened values as degraded fallback.",
            RuntimeWarning,
        )
        return flat
    if flat.size > 6:
        warnings.warn(
            f"force6d has size {flat.size}, expected 6; truncate to first 6 values.",
            RuntimeWarning,
        )
    return flat[:6]


@dataclass
class SensorFrame:
    timestamp: Optional[Any]
    warped_img: Optional[np.ndarray]
    depth_map: Optional[np.ndarray]
    marker_img: Optional[np.ndarray]
    marker_origin: Optional[np.ndarray]
    marker_current: Optional[np.ndarray]
    marker_offset: Optional[np.ndarray]
    xyz_vector: Optional[np.ndarray]
    force6d: Optional[np.ndarray]
    slip_state: Optional[Any]
    raw_img: Optional[np.ndarray]

    @property
    def marker_dx(self) -> Optional[np.ndarray]:
        return marker_component(self.marker_offset, 0)

    @property
    def marker_dy(self) -> Optional[np.ndarray]:
        return marker_component(self.marker_offset, 1)

    @property
    def slip_state_serializable(self) -> Optional[Any]:
        return _stable_enum_or_str(self.slip_state)


class ViTaiGF225Device:
    def __init__(self, sensor_config: SensorConfig) -> None:
        self.sdk = _load_sdk()
        self.sensor_config = sensor_config
        self.sensor = None
        self.device_config = None

    def discover(self) -> list:
        finder = self.sdk.VTSDeviceFinder(self.sensor_config.serial_number)
        return finder.get_devices()

    def connect(self) -> None:
        devices = self.discover()
        if not devices:
            raise RuntimeError("No ViTai device found.")

        if self.sensor_config.serial_number:
            device = None
            for candidate in devices:
                if candidate.SN == self.sensor_config.serial_number:
                    device = candidate
                    break
            if device is None:
                raise RuntimeError(
                    f"Requested sensor SN={self.sensor_config.serial_number} was not found."
                )
        else:
            device = devices[0]

        self.device_config = device
        output_profile = getattr(
            self.sdk.GF225OutputProfile, self.sensor_config.output_profile
        )
        video_profile = getattr(
            self.sdk.GF225VideoStreamProfile, self.sensor_config.video_profile
        )

        self.sensor = self.sdk.GF225(
            config=device,
            marker_size=self.sensor_config.marker_size,
            model_path=self.sensor_config.model_path,
            marker_offsets=self.sensor_config.marker_offsets,
            stream_format=video_profile,
            output_format=output_profile,
        )
        self.sensor.start_backend()

    def close(self) -> None:
        if self.sensor is None:
            return
        try:
            self.sensor.stop_backend()
        finally:
            self.sensor.release()
            self.sensor = None

    def maybe_calibrate(self) -> None:
        if self.sensor is None:
            raise RuntimeError("Sensor is not connected.")
        if self.sensor_config.auto_background:
            self.sensor.clear_background()
        if self.sensor_config.auto_calibrate:
            self.sensor.calibrate()

    def read(self) -> SensorFrame:
        if self.sensor is None:
            raise RuntimeError("Sensor is not connected.")

        data_types = [
            self.sdk.VTSDataType.TIME_STAMP,
            self.sdk.VTSDataType.WARPED_IMG,
            self.sdk.VTSDataType.DEPTH_MAP,
            self.sdk.VTSDataType.MARKER_IMG,
            self.sdk.VTSDataType.MARKER_ORIGIN_VECTOR,
            self.sdk.VTSDataType.MARKER_CURRENT_VECTOR,
            self.sdk.VTSDataType.MARKER_OFFSET_VECTOR,
            self.sdk.VTSDataType.XYZ_VECTOR,
            self.sdk.VTSDataType.FORCE6D_VECTOR,
            self.sdk.VTSDataType.SLIP_STATE,
            self.sdk.VTSDataType.RAW_IMG,
        ]

        payload: Dict[Any, Any] = {}
        for data_type in data_types:
            try:
                result = self.sensor.collect_sensor_data(data_type)
                self._merge_collect_result(payload, data_type, result)
            except Exception as exc:
                warnings.warn(f"collect_sensor_data({data_type}) failed: {exc}", RuntimeWarning)
                payload[data_type] = None

        return SensorFrame(
            timestamp=self._get_value(payload, "TIME_STAMP"),
            warped_img=self._get_array(payload, "WARPED_IMG"),
            depth_map=self._get_array(payload, "DEPTH_MAP"),
            marker_img=self._get_array(payload, "MARKER_IMG"),
            marker_origin=self._get_array(payload, "MARKER_ORIGIN_VECTOR"),
            marker_current=self._get_array(payload, "MARKER_CURRENT_VECTOR"),
            marker_offset=self._get_array(payload, "MARKER_OFFSET_VECTOR"),
            xyz_vector=self._get_array(payload, "XYZ_VECTOR"),
            force6d=_normalize_force6d(self._get_value(payload, "FORCE6D_VECTOR")),
            slip_state=_stable_enum_or_str(self._get_value(payload, "SLIP_STATE")),
            raw_img=self._get_array(payload, "RAW_IMG"),
        )

    def _merge_collect_result(self, payload: Dict[Any, Any], data_type: Any, result: Any) -> None:
        if isinstance(result, dict):
            payload.update(result)
            if data_type not in payload:
                payload[data_type] = next(iter(result.values()), None)
            return
        if result is not None:
            warnings.warn(
                f"collect_sensor_data({data_type}) returned {type(result).__name__}, not dict; store it directly.",
                RuntimeWarning,
            )
        payload[data_type] = result

    def _get_value(self, payload: Dict[Any, Any], name: str) -> Any:
        enum_value = getattr(self.sdk.VTSDataType, name)
        return payload.get(enum_value, payload.get(name))

    def _get_array(self, payload: Dict[Any, Any], name: str) -> Optional[np.ndarray]:
        value = self._get_value(payload, name)
        if value is None:
            return None
        try:
            return np.asarray(value)
        except Exception:
            warnings.warn(f"{name} cannot be converted to ndarray; keep as missing.", RuntimeWarning)
            return None
