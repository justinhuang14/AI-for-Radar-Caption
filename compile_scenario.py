import json
from pathlib import Path
from typing import Dict, Tuple, Any


DIR_TO_DXY = {
    "east":     (1.0, 0.0),
    "west":     (-1.0, 0.0),
    "north":    (0.0, 1.0),
    "south":    (0.0, -1.0),
    "northeast": (1.0, 1.0),
    "northwest": (-1.0, 1.0),
    "southeast": (1.0, -1.0),
    "southwest": (-1.0, -1.0),
    "overhead": (0.0, 0.0),   # at the reference point
}


def semantic_to_xy(ref_xy: Tuple[float, float], direction: str, distance_m: float) -> Tuple[float, float]:
    """
    Convert (reference point, direction, distance) -> absolute (x, y) in meters.

    Notes:
      - For diagonal directions (northeast, etc.), we normalize to keep distance exact.
      - Unknown directions raise an error to prevent silent bugs.
    """
    direction = direction.lower().strip()
    if direction not in DIR_TO_DXY:
        raise ValueError(
            f"Unknown direction '{direction}'. Supported: {sorted(DIR_TO_DXY.keys())}"
        )

    dx, dy = DIR_TO_DXY[direction]

    # Normalize diagonal directions so that sqrt(dx^2+dy^2)=1
    norm = (dx * dx + dy * dy) ** 0.5
    if norm > 0:
        dx /= norm
        dy /= norm

    x = ref_xy[0] + dx * float(distance_m)
    y = ref_xy[1] + dy * float(distance_m)
    return x, y


def compile_scenario(in_path: str, out_path: str) -> Dict[str, Any]:
    in_path = str(in_path)
    out_path = str(out_path)

    with open(in_path, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    # Pull ref point absolute coordinates
    ref_points = {}
    for ref_id, ref in scenario.get("reference_points", {}).items():
        xy = ref.get("position_xy_m", None)
        if xy is None or len(xy) != 2:
            raise ValueError(f"reference_points['{ref_id}'] missing valid position_xy_m=[x,y]")
        ref_points[ref_id] = (float(xy[0]), float(xy[1]))

    compiled_timeline = []

    for frame in scenario.get("timeline", []):
        t_idx = frame["timestamp_index"]
        t_iso = frame.get("timestamp_iso", None)
        relations = frame.get("relations", {})

        targets_xy = {}

        for target_id, rel in relations.items():
            ref_id = rel["reference"]
            direction = rel["direction"]
            distance_m = float(rel["distance_m"])

            if ref_id not in ref_points:
                raise ValueError(f"Target {target_id} references unknown point '{ref_id}'")

            x, y = semantic_to_xy(ref_points[ref_id], direction, distance_m)

            # Keep motion for downstream use (optional)
            targets_xy[target_id] = {
                "x": x,
                "y": y,
                "reference": ref_id,
                "direction": direction,
                "distance_m": distance_m,
                "motion": rel.get("motion", "")
            }

        compiled_timeline.append(
            {
                "timestamp_index": t_idx,
                "timestamp_iso": t_iso,
                "targets": targets_xy,
            }
        )

    compiled = {
        "scenario_id": scenario["scenario_metadata"]["scenario_id"],
        "time_step_seconds": float(scenario["scenario_metadata"]["time_step_seconds"]),
        "reference_points": {k: [v[0], v[1]] for k, v in ref_points.items()},
        "timeline": compiled_timeline,
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compiled, f, indent=2)

    return compiled


def main():
    in_path = "scenario_from_truth_001.json"
    out_path = "compiled_positions.json"
    compiled = compile_scenario(in_path, out_path)

    # Quick sanity print
    print(f"✅ Wrote {out_path}")
    first = compiled["timeline"][0]
    print("First timestamp example:")
    print(json.dumps(first, indent=2))


if __name__ == "__main__":
    main()
