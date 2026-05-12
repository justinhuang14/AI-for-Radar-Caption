import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from stonesoup.types.array import StateVector
from stonesoup.types.state import GaussianState
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState


# -----------------------------
# A) Generate feasible truth trajectories (same as Step A idea)
# -----------------------------
def propagate_truth_xy(
    target_id: str,
    start_time: datetime,
    dt_seconds: float,
    n_steps: int,
    x0: float, vx0: float, y0: float, vy0: float,
    q: float = 0.05,
    noise: bool = True,
    seed: int = 0
) -> GroundTruthPath:
    """
    Generate a physically-consistent trajectory using 2D constant-velocity model.
    Internal state: [x, vx, y, vy]^T
    Output path stores only [x, y]^T per timestamp (Stone Soup GroundTruthState).
    """
    rng = np.random.default_rng(seed)
    dt = timedelta(seconds=dt_seconds)

    model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(q), ConstantVelocity(q)]
    )

    state = GaussianState(
        state_vector=StateVector([x0, vx0, y0, vy0]),
        covar=np.diag([1e-3, 1e-3, 1e-3, 1e-3]),
        timestamp=start_time
    )

    path = GroundTruthPath(id=target_id)

    for k in range(n_steps):
        # record XY truth
        xy = np.array([[state.state_vector[0, 0]], [state.state_vector[2, 0]]], dtype=float)
        path.append(GroundTruthState(state_vector=xy, timestamp=state.timestamp))

        if k < n_steps - 1:
            # propagate one step
            if noise:
                # Stone Soup uses numpy global RNG internally; this makes it still "random"
                new_sv = model.function(state=state, noise=True, time_interval=dt)
            else:
                new_sv = model.function(state=state, noise=False, time_interval=dt)

            state = GaussianState(
                state_vector=new_sv,
                covar=state.covar,
                timestamp=state.timestamp + dt
            )

    return path


# -----------------------------
# B) Convert XY positions to qualitative summary + relations
# -----------------------------
def direction_from_dxdy(dx: float, dy: float) -> str:
    """
    Map (dx, dy) to a coarse direction label.
    We keep it simple: east/west/north/south or northeast/northwest/southeast/southwest.
    """
    eps = 1e-9
    if abs(dx) < eps and abs(dy) < eps:
        return "overhead"

    # If one axis dominates, use cardinal direction
    if abs(dx) > 1.5 * abs(dy):
        return "east" if dx > 0 else "west"
    if abs(dy) > 1.5 * abs(dx):
        return "north" if dy > 0 else "south"

    # Otherwise diagonal
    if dx > 0 and dy > 0:
        return "northeast"
    if dx < 0 and dy > 0:
        return "northwest"
    if dx > 0 and dy < 0:
        return "southeast"
    return "southwest"


def estimate_radial_motion(prev_r: float | None, r: float, dt: float) -> str:
    """
    Use range change to label approaching/receding/steady (coarse).
    """
    if prev_r is None:
        return "unknown"
    vr = (r - prev_r) / max(dt, 1e-9)
    if vr > 0.25:
        return "receding"
    if vr < -0.25:
        return "approaching"
    return "steady"


def make_summary(target_id: str, ref_name: str, direction: str, distance_m: float, motion: str) -> str:
    dist_str = f"{distance_m:.1f}"
    if direction == "overhead":
        return f"Target {target_id} is at {ref_name} (distance 0 meters), {motion}."
    return f"Target {target_id} is {direction} of {ref_name} at a distance of {dist_str} meters, {motion}."


# -----------------------------
# C) Build scenario JSON from truth paths
# -----------------------------
def truth_paths_to_scenario_json(
    truths: List[GroundTruthPath],
    reference_points: Dict[str, Tuple[float, float]],
    start_time: datetime,
    dt_seconds: float,
    scenario_id: str = "scenario_from_truth_001",
    description: str = "Scenario generated from physically feasible Stone Soup truth trajectories.",
) -> Dict:
    """
    Convert GroundTruthPaths -> scenario JSON with timeline summaries and relations.
    """
    # Build a unified list of timestamps from the first truth path (assume all share same time grid)
    times = [st.timestamp for st in truths[0]]
    n_steps = len(times)

    # Precompute per-target per-time XY and range-to-A for motion labels
    refA_xy = reference_points["A"]
    prev_range: Dict[str, float | None] = {p.id: None for p in truths}

    timeline = []
    for k in range(n_steps):
        ts = times[k]
        frame_relations = {}
        frame_summary = []

        for path in truths:
            tid = path.id
            x = float(path[k].state_vector[0, 0])
            y = float(path[k].state_vector[1, 0])

            # pick reference point for description (use A by default)
            ref_id = "A"
            ref_xy = reference_points[ref_id]
            dx = x - ref_xy[0]
            dy = y - ref_xy[1]
            dist = math.sqrt(dx * dx + dy * dy)

            direction = direction_from_dxdy(dx, dy)

            # motion label based on range change w.r.t A (approaching/receding/steady)
            motion = estimate_radial_motion(prev_range[tid], dist, dt_seconds)
            prev_range[tid] = dist

            frame_relations[tid] = {
                "reference": ref_id,
                "direction": direction,
                "distance_m": round(dist, 3),
                "motion": motion
            }
            frame_summary.append(make_summary(tid, "Point A", direction, dist, motion))

        timeline.append({
            "timestamp_index": k,
            "timestamp_iso": ts.isoformat(),
            "summary": frame_summary,
            "relations": frame_relations
        })

    scenario = {
        "scenario_metadata": {
            "scenario_id": scenario_id,
            "description": description,
            "time_step_seconds": float(dt_seconds),
            "num_timestamps": int(n_steps),
            "time_origin_iso": start_time.isoformat()
        },
        "reference_points": {
            rid: {
                "name": f"Point {rid}",
                "type": "radar" if rid == "A" else "landmark",
                "position_xy_m": [float(reference_points[rid][0]), float(reference_points[rid][1])],
                "description": "Radar reference at origin" if rid == "A" else "Landmark"
            }
            for rid in reference_points
        },
        "targets": {
            path.id: {
                "class": "unknown",
                "description": "Generated from Stone Soup truth model"
            }
            for path in truths
        },
        "timeline": timeline
    }

    return scenario


def main():
    # --- Config ---
    start_time = datetime.now().replace(microsecond=0)
    dt_seconds = 1.0
    n_steps = 10

    # Reference points (A is radar)
    reference_points = {
        "A": (0.0, 0.0),
        "B": (20.0, 0.0)
    }

    # --- Generate feasible trajectories (2 targets) ---
    T1 = propagate_truth_xy(
        target_id="T1",
        start_time=start_time,
        dt_seconds=dt_seconds,
        n_steps=n_steps,
        x0=5.0, vx0=2.0, y0=0.0, vy0=0.2,
        q=0.05, noise=True, seed=1
    )

    T2 = propagate_truth_xy(
        target_id="T2",
        start_time=start_time,
        dt_seconds=dt_seconds,
        n_steps=n_steps,
        x0=0.0, vx0=0.3, y0=18.0, vy0=-2.2,
        q=0.05, noise=True, seed=2
    )

    truths = [T1, T2]

    # --- Convert truths -> scenario JSON ---
    scenario = truth_paths_to_scenario_json(
        truths=truths,
        reference_points=reference_points,
        start_time=start_time,
        dt_seconds=dt_seconds,
        scenario_id="scenario_from_truth_001",
        description="Physically consistent scenario generated by Stone Soup CV model."
    )

    out_path = Path("scenario_from_truth_001.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scenario, f, indent=2)

    print(f"✅ Wrote scenario JSON: {out_path.resolve()}")
    print("\nExample frame (t=0):")
    print(json.dumps(scenario["timeline"][0], indent=2))


if __name__ == "__main__":
    main()