import json
import math
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from stonesoup.types.array import StateVector
from stonesoup.types.state import GaussianState
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState


# =========================
# 1) Truth trajectory generation
# =========================
def propagate_truth_xy(
    target_id: str,
    start_time: datetime,
    dt: timedelta,
    n_steps: int,
    x0: float,
    vx0: float,
    y0: float,
    vy0: float,
    q: float,
    noise: bool,
) -> GroundTruthPath:
    model = CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])

    state = GaussianState(
        state_vector=StateVector([x0, vx0, y0, vy0]),
        covar=np.diag([1e-3, 1e-3, 1e-3, 1e-3]),
        timestamp=start_time,
    )

    path = GroundTruthPath(id=target_id)

    for k in range(n_steps):
        xy = np.array([[state.state_vector[0, 0]], [state.state_vector[2, 0]]], dtype=float)
        path.append(GroundTruthState(state_vector=xy, timestamp=state.timestamp))

        if k < n_steps - 1:
            new_sv = model.function(state=state, noise=noise, time_interval=dt)
            state = GaussianState(
                state_vector=new_sv,
                covar=state.covar,
                timestamp=state.timestamp + dt,
            )

    return path


def sample_initial_conditions_diverse(rng: np.random.Generator):
    x0 = rng.uniform(-40, 40)
    y0 = rng.uniform(3, 80)

    speed = rng.uniform(0.3, 7.5)
    heading = rng.uniform(-math.pi, math.pi)
    vx0 = speed * math.cos(heading)
    vy0 = speed * math.sin(heading)

    return x0, vx0, y0, vy0


def propagate_piecewise_cv_xy(
    target_id: str,
    start_time: datetime,
    dt: timedelta,
    n_steps: int,
    x0: float,
    vx0: float,
    y0: float,
    vy0: float,
    q: float,
    rng: np.random.Generator,
    segment_len_range=(2, 5),
    turn_std_deg=25.0,
    speed_jitter=0.25,
    stop_prob=0.10,
) -> GroundTruthPath:
    model = CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])

    state = GaussianState(
        state_vector=StateVector([x0, vx0, y0, vy0]),
        covar=np.diag([1e-3, 1e-3, 1e-3, 1e-3]),
        timestamp=start_time,
    )

    path = GroundTruthPath(id=target_id)

    k = 0
    while k < n_steps:
        seg_len = int(rng.integers(segment_len_range[0], segment_len_range[1] + 1))
        seg_end = min(n_steps, k + seg_len)

        do_stop = (rng.random() < stop_prob)

        for _ in range(k, seg_end):
            xy = np.array([[state.state_vector[0, 0]], [state.state_vector[2, 0]]], dtype=float)
            path.append(GroundTruthState(state_vector=xy, timestamp=state.timestamp))

            if len(path) < n_steps:
                new_sv = model.function(state=state, noise=True, time_interval=dt)

                if do_stop:
                    new_sv[1, 0] *= 0.05
                    new_sv[3, 0] *= 0.05

                state = GaussianState(
                    state_vector=new_sv,
                    covar=state.covar,
                    timestamp=state.timestamp + dt,
                )

        k = seg_end

        vx = float(state.state_vector[1, 0])
        vy = float(state.state_vector[3, 0])
        speed = max(math.hypot(vx, vy), 1e-6)
        heading = math.atan2(vy, vx)

        turn = rng.normal(0.0, math.radians(turn_std_deg))
        heading += turn

        speed *= float(np.clip(1.0 + rng.normal(0.0, speed_jitter), 0.2, 2.0))

        state.state_vector[1, 0] = speed * math.cos(heading)
        state.state_vector[3, 0] = speed * math.sin(heading)

    return path


def propagate_arc_xy(
    target_id: str,
    start_time: datetime,
    dt: timedelta,
    n_steps: int,
    center_x: float,
    center_y: float,
    radius: float,
    omega: float,
    phase0: float,
) -> GroundTruthPath:
    path = GroundTruthPath(id=target_id)
    dt_s = dt.total_seconds()

    for k in range(n_steps):
        t = k * dt_s
        x = center_x + radius * math.cos(phase0 + omega * t)
        y = center_y + radius * math.sin(phase0 + omega * t)
        sv = np.array([[x], [y]], dtype=float)
        path.append(GroundTruthState(state_vector=sv, timestamp=start_time + k * dt))

    return path


def generate_diverse_truth(
    target_id: str,
    start_time: datetime,
    dt: timedelta,
    n_steps: int,
    q: float,
    rng: np.random.Generator,
) -> GroundTruthPath:
    motion_type = rng.choice(
        ["cv", "piecewise", "stopgo", "arc"],
        p=[0.28, 0.42, 0.18, 0.12],
    )

    if motion_type == "cv":
        x0, vx0, y0, vy0 = sample_initial_conditions_diverse(rng)
        return propagate_truth_xy(target_id, start_time, dt, n_steps, x0, vx0, y0, vy0, q=q, noise=True)

    if motion_type == "piecewise":
        x0, vx0, y0, vy0 = sample_initial_conditions_diverse(rng)
        return propagate_piecewise_cv_xy(
            target_id,
            start_time,
            dt,
            n_steps,
            x0,
            vx0,
            y0,
            vy0,
            q=q,
            rng=rng,
            stop_prob=0.12,
            turn_std_deg=35.0,
            segment_len_range=(2, 5),
            speed_jitter=0.30,
        )

    if motion_type == "stopgo":
        x0, vx0, y0, vy0 = sample_initial_conditions_diverse(rng)
        return propagate_piecewise_cv_xy(
            target_id,
            start_time,
            dt,
            n_steps,
            x0,
            vx0,
            y0,
            vy0,
            q=q,
            rng=rng,
            stop_prob=0.38,
            turn_std_deg=12.0,
            segment_len_range=(2, 4),
            speed_jitter=0.15,
        )

    cx = rng.uniform(-15, 15)
    cy = rng.uniform(10, 50)
    radius = rng.uniform(8, 28)
    omega = rng.uniform(-0.40, 0.40)
    omega = omega if abs(omega) > 0.08 else (0.12 if omega >= 0 else -0.12)
    phase0 = rng.uniform(-math.pi, math.pi)
    return propagate_arc_xy(target_id, start_time, dt, n_steps, cx, cy, radius, omega, phase0)


# =========================
# 2) Semantic derivation
# =========================
def direction_from_dxdy(dx: float, dy: float) -> str:
    eps = 1e-9
    if abs(dx) < eps and abs(dy) < eps:
        return "overhead"
    if abs(dx) > 1.5 * abs(dy):
        return "east" if dx > 0 else "west"
    if abs(dy) > 1.5 * abs(dx):
        return "north" if dy > 0 else "south"
    if dx > 0 and dy > 0:
        return "northeast"
    if dx < 0 and dy > 0:
        return "northwest"
    if dx > 0 and dy < 0:
        return "southeast"
    return "southwest"


def motion_from_range(prev_r: Optional[float], r: float, dt_s: float) -> str:
    if prev_r is None:
        return "unknown"

    vr = (r - prev_r) / max(dt_s, 1e-9)
    if vr > 0.25:
        return "receding"
    if vr < -0.25:
        return "approaching"
    return "steady"


def build_caption(frame_targets: Dict[str, dict], rng: np.random.Generator) -> str:
    n = len(frame_targets)
    if n == 0:
        no_target_templates = [
            "No detectable targets.",
            "No targets are detected in this frame.",
            "No visible targets are present.",
        ]
        return str(rng.choice(no_target_templates))

    intro_templates = [
        f"{n} targets detected.",
        f"There {'is' if n == 1 else 'are'} {n} detected target{'s' if n > 1 else ''}.",
        f"Detected targets: {n}.",
    ]
    lines = [str(rng.choice(intro_templates))]

    target_templates = [
        lambda tid, info: (
            f"Target {tid} is {info['direction']} of Point A at {info['distance_m']:.1f} meters, {info['motion']}."
        ),
        lambda tid, info: (
            f"Target {tid} lies {info['direction']} of Point A at {info['distance_m']:.1f} meters and is {info['motion']}."
        ),
        lambda tid, info: (
            f"Target {tid} appears {info['direction']} of Point A, at {info['distance_m']:.1f} meters, with {info['motion']} motion."
        ),
    ]

    for tid in sorted(frame_targets.keys()):
        info = frame_targets[tid]
        lines.append(str(rng.choice(target_templates)(tid, info)))

    return " ".join(lines)


def clutter_level_from_noise(noise_floor: float, speckle_scale: float) -> str:
    score = noise_floor + 2.0 * speckle_scale
    if score < 0.32:
        return "low clutter"
    if score < 0.55:
        return "moderate clutter"
    return "heavy clutter"


def build_scenario_summary(truths, timeline, clutter_level: str, rng: np.random.Generator):
    n_targets = len(truths)

    directions = []
    motions = []

    for frame in timeline:
        for _, info in frame["targets"].items():
            directions.append(info["direction"])
            motions.append(info["motion"])

    unique_dirs = sorted(set(directions))
    unique_motions = sorted(set(motions))

    dir_str = ", ".join(unique_dirs) if unique_dirs else "none"
    motion_str = ", ".join(unique_motions) if unique_motions else "none"

    templates = [
        lambda: (
            f"This scenario contains {n_targets} target{'s' if n_targets != 1 else ''}. "
            f"The clutter level is {clutter_level}. "
            f"Observed directions include {dir_str}. "
            f"Observed motion states include {motion_str}."
        ),
        lambda: (
            f"There {'is' if n_targets == 1 else 'are'} {n_targets} target{'s' if n_targets != 1 else ''} in this scenario. "
            f"It shows {clutter_level}. "
            f"The observed directions are {dir_str}. "
            f"The motion states include {motion_str}."
        ),
        lambda: (
            f"In this scenario, {n_targets} target{'s' if n_targets != 1 else ''} appear. "
            f"The scene has {clutter_level}. "
            f"Directions seen include {dir_str}. "
            f"Motion categories observed include {motion_str}."
        ),
        lambda: (
            f"This scene contains {n_targets} target{'s' if n_targets != 1 else ''} under {clutter_level}. "
            f"Targets are observed in directions such as {dir_str}. "
            f"Their motion states include {motion_str}."
        ),
    ]

    return str(rng.choice(templates)())


def truths_to_scenario(
    truths: List[GroundTruthPath],
    scenario_id: str,
    dt_s: float,
    reference_points: Dict[str, Tuple[float, float]],
    clutter_level: str,
    rng: np.random.Generator,
):
    refA = reference_points["A"]
    times = [st.timestamp for st in truths[0]] if len(truths) > 0 else []
    prev_range = {p.id: None for p in truths}

    timeline = []
    for k, ts in enumerate(times):
        targets_block = {}
        for path in truths:
            tid = path.id
            x = float(path[k].state_vector[0, 0])
            y = float(path[k].state_vector[1, 0])

            dx = x - refA[0]
            dy = y - refA[1]
            dist = math.sqrt(dx * dx + dy * dy)
            direction = direction_from_dxdy(dx, dy)
            motion = motion_from_range(prev_range[tid], dist, dt_s)
            prev_range[tid] = dist

            targets_block[tid] = {
                "x": round(x, 3),
                "y": round(y, 3),
                "reference": "A",
                "direction": direction,
                "distance_m": round(dist, 3),
                "motion": motion,
            }

        timeline.append({
            "timestamp_index": k,
            "timestamp_iso": ts.isoformat(),
            "targets": targets_block,
            "caption": build_caption(targets_block, rng),
        })

    scenario_summary = build_scenario_summary(truths, timeline, clutter_level, rng)

    return {
        "scenario_id": scenario_id,
        "time_step_seconds": dt_s,
        "reference_points": {k: [float(v[0]), float(v[1])] for k, v in reference_points.items()},
        "scenario_summary": scenario_summary,
        "clutter_level": clutter_level,
        "num_targets": len(truths),
        "timeline": timeline,
    }


# =========================
# 3) Particles + RD generation
# =========================
def generate_particles(x, y, n_particles, std, rng):
    px = rng.normal(loc=x, scale=std, size=n_particles)
    py = rng.normal(loc=y, scale=std, size=n_particles)
    return np.stack([px, py], axis=1)


def frame_particles_from_truth(frame_targets, n_particles_per_target, std, rng):
    clouds = []
    for _, info in frame_targets.items():
        clouds.append(generate_particles(info["x"], info["y"], n_particles_per_target, std, rng))
    if len(clouds) == 0:
        return np.zeros((0, 2), dtype=float)
    return np.concatenate(clouds, axis=0)


def particles_to_rd(
    particles_xy,
    prev_particles_xy,
    dt_s,
    r_bins=128,
    d_bins=128,
    r_max=220.0,
    v_max=12.0,
    add_noise=True,
    seed=0,
    noise_floor=0.15,
    speckle_scale=0.12,
):
    x = particles_xy[:, 0]
    y = particles_xy[:, 1]
    r = np.sqrt(x**2 + y**2)

    if prev_particles_xy is None or len(prev_particles_xy) == 0 or len(particles_xy) == 0:
        vr = np.zeros_like(r)
    else:
        xp = prev_particles_xy[:, 0]
        yp = prev_particles_xy[:, 1]
        r_prev = np.sqrt(xp**2 + yp**2)
        vr = (r - np.mean(r_prev)) / max(dt_s, 1e-9)

    r = np.clip(r, 0, r_max)
    vr = np.clip(vr, -v_max, v_max)

    rd_counts, r_edges, v_edges = np.histogram2d(
        r,
        vr,
        bins=[r_bins, d_bins],
        range=[[0, r_max], [-v_max, v_max]],
    )

    rd = rd_counts.astype(np.float32)

    if add_noise:
        rng = np.random.default_rng(seed)
        rd += noise_floor * rng.random(rd.shape)
        rd += rng.exponential(scale=speckle_scale, size=rd.shape)

        v_centers = (v_edges[:-1] + v_edges[1:]) / 2
        zero_idx = int(np.argmin(np.abs(v_centers - 0.0)))
        r_centers = (r_edges[:-1] + r_edges[1:]) / 2
        decay = np.exp(-r_centers / 120.0)

        for w in range(-2, 3):
            j = int(np.clip(zero_idx + w, 0, rd.shape[1] - 1))
            rd[:, j] += 0.8 * decay

    rd = np.log10(rd + 1e-3)
    rd = np.clip(rd, -3.0, None)

    return rd, r_edges, v_edges


def save_rd_png(rd, r_edges, v_edges, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    extent = [v_edges[0], v_edges[-1], r_edges[0], r_edges[-1]]
    plt.figure(figsize=(6, 4.5))
    plt.imshow(rd, origin="lower", aspect="auto", extent=extent)
    plt.xlabel("Radial Doppler proxy (m/s)")
    plt.ylabel("Range (m)")
    plt.colorbar(label="log10(power)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =========================
# 4) Dataset generation loop
# =========================
def main():
    out_root = Path("dataset_out")
    (out_root / "scenarios").mkdir(parents=True, exist_ok=True)
    (out_root / "rd").mkdir(parents=True, exist_ok=True)
    (out_root / "jsonl").mkdir(parents=True, exist_ok=True)

    # ----- core size settings -----
    n_scenarios = 1000
    n_steps = 12
    dt_s = 1.0
    dt = timedelta(seconds=dt_s)

    min_targets, max_targets = 0, 4

    n_particles_per_target = 500
    particle_std = 1.5
    q = 0.05

    reference_points = {"A": (0.0, 0.0)}
    train_ratio, val_ratio = 0.8, 0.1

    rng = np.random.default_rng(2026)
    all_rows = {"train": [], "val": [], "test": []}

    # scenario-level shuffled split
    scenario_indices = np.arange(n_scenarios)
    rng.shuffle(scenario_indices)

    n_train = int(train_ratio * n_scenarios)
    n_val = int(val_ratio * n_scenarios)

    train_set = set(scenario_indices[:n_train])
    val_set = set(scenario_indices[n_train:n_train + n_val])
    test_set = set(scenario_indices[n_train + n_val:])

    start_time_base = datetime.now().replace(microsecond=0)

    for s in range(n_scenarios):
        scenario_id = f"scenario_{s:06d}"
        start_time = start_time_base + timedelta(seconds=1000 * s)

        if s in train_set:
            split_name = "train"
        elif s in val_set:
            split_name = "val"
        else:
            split_name = "test"

        n_targets = int(rng.integers(min_targets, max_targets + 1))

        truths = []
        for t in range(n_targets):
            tid = f"T{t+1}"
            truths.append(generate_diverse_truth(tid, start_time, dt, n_steps, q=q, rng=rng))

        # scenario-level clutter controls
        noise_floor = float(rng.uniform(0.08, 0.32))
        speckle_scale = float(rng.uniform(0.05, 0.20))
        clutter_level = clutter_level_from_noise(noise_floor, speckle_scale)

        if len(truths) == 0:
            # make empty-scenario placeholder timeline
            times = [start_time + k * dt for k in range(n_steps)]
            timeline = []
            for k, ts in enumerate(times):
                frame_caption = build_caption({}, rng)
                timeline.append({
                    "timestamp_index": k,
                    "timestamp_iso": ts.isoformat(),
                    "targets": {},
                    "caption": frame_caption,
                })

            scenario_summary = build_scenario_summary([], timeline, clutter_level, rng)
            scenario = {
                "scenario_id": scenario_id,
                "time_step_seconds": dt_s,
                "reference_points": {k: [float(v[0]), float(v[1])] for k, v in reference_points.items()},
                "scenario_summary": scenario_summary,
                "clutter_level": clutter_level,
                "num_targets": 0,
                "timeline": timeline,
            }
        else:
            scenario = truths_to_scenario(
                truths,
                scenario_id,
                dt_s,
                reference_points,
                clutter_level,
                rng,
            )

        scenario_path = out_root / "scenarios" / f"{scenario_id}.json"
        with open(scenario_path, "w", encoding="utf-8") as f:
            json.dump(scenario, f, indent=2)

        prev_particles = None
        for frame in scenario["timeline"]:
            k = frame["timestamp_index"]
            ts = frame["timestamp_iso"]
            targets_block = frame["targets"]
            caption = frame["caption"]

            frame_rng = np.random.default_rng(100000 * s + k)
            particles = frame_particles_from_truth(targets_block, n_particles_per_target, particle_std, frame_rng)

            rd, r_edges, v_edges = particles_to_rd(
                particles,
                prev_particles,
                dt_s,
                add_noise=True,
                seed=200000 * s + k,
                noise_floor=noise_floor,
                speckle_scale=speckle_scale,
            )

            img_path = out_root / "rd" / scenario_id / f"t{k:04d}.png"
            save_rd_png(rd, r_edges, v_edges, img_path)

            row = {
                "id": f"{scenario_id}_t{k:04d}",
                "image": str(img_path).replace("\\", "/"),
                "text": caption,
                "meta": {
                    "scenario_id": scenario_id,
                    "timestamp_index": k,
                    "timestamp_iso": ts,
                    "scenario_summary": scenario["scenario_summary"],
                    "clutter_level": clutter_level,
                    "num_targets": scenario["num_targets"],
                    "split": split_name,
                },
            }

            all_rows[split_name].append(row)
            prev_particles = particles

        if (s + 1) % 50 == 0:
            print(f"Generated {s+1}/{n_scenarios} scenarios...")

    for split, rows in all_rows.items():
        out_path = out_root / "jsonl" / f"{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"✅ Wrote {split}: {out_path} ({len(rows)} samples)")

    print("✅ Dataset generation complete.")
    print(f"Output root: {out_root.resolve()}")


if __name__ == "__main__":
    main()