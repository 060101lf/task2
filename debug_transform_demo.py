from __future__ import annotations

from pprint import pprint

from schemas import FeatureConfig
from test_helpers import make_depth_map, make_synthetic_marker_data
from transforms import apply_transform_pipeline, normalize_marker_bundle


def print_case(title: str, depth_map, marker_origin, marker_current, marker_offset) -> None:
    bundle = normalize_marker_bundle(
        marker_origin=marker_origin,
        marker_current=marker_current,
        marker_offset=marker_offset,
    )
    result = apply_transform_pipeline(
        depth_map=depth_map,
        theta_deg=0.0,
        phi_deg=0.0,
        transform_config=FeatureConfig().transform,
        marker_bundle=bundle,
    )

    print(f"\n=== {title} ===")
    print("flat_origin shape:", None if bundle["flat_origin"] is None else bundle["flat_origin"].shape)
    print("flat_offset shape:", None if bundle["flat_offset"] is None else bundle["flat_offset"].shape)
    print("origin original_shape:", bundle["origin_shape"])
    print("offset original_shape:", bundle["offset_shape"])
    print("delta_x:", result["delta_x"])
    print("m_y_raw:", result["m_y_raw"])
    print("m_z_raw:", result["m_z_raw"])
    print("m_y_canon:", result["m_y_canon"])
    print("m_z_canon:", result["m_z_canon"])
    print("marker_contact_count:", result["marker_contact_count"])
    print("depth_contact_count:", result["depth_contact_count"])
    print("CoP_x:", result["CoP_x"])
    print("CoP_y:", result["CoP_y"])


def main() -> None:
    depth = make_depth_map()
    data = make_synthetic_marker_data(height=3, width=4)

    print_case(
        "flat marker + depth",
        depth_map=depth,
        marker_origin=data["origin_flat"],
        marker_current=data["current_flat"],
        marker_offset=data["offset_flat"],
    )

    print_case(
        "grid marker + depth",
        depth_map=depth,
        marker_origin=data["origin_grid"],
        marker_current=data["current_grid"],
        marker_offset=data["offset_grid"],
    )

    print_case(
        "grid marker + no depth",
        depth_map=None,
        marker_origin=data["origin_grid"],
        marker_current=data["current_grid"],
        marker_offset=data["offset_grid"],
    )


if __name__ == "__main__":
    main()
