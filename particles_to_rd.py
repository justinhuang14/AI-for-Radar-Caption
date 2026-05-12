import os
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------
# Utilities
# ---------------------------
def load_compiled_positions(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_particles_for_frame(x, y, n_particles=500, std=1.5, rng=None):
    rng = rng or np.random.default_rng()
    px = rng.normal(loc=x, scale=std, size=n_particles)
    py = rng.normal(loc=y, scale=std, size=n_particles)
    return np.stack([px, py], axis=1)  # (N,2)


def build_particle_sequence(compiled_json_path: str, n_particles_per_target=500, std=1.5, seed=42):
    data = load_compiled_positions(compiled_json_path)
    timeline = data["timeline"]

    rng = np.random.default_rng(seed)
    particle_sequence = []

    for frame in timeline:
        ts = frame["timestamp_iso"]
        targets = frame["targets"]

        # For RD map, we usually want "all particles" in one cloud per frame.
        # We'll concatenate all targets' particles.
        all_particles = []

        for _, tgt in targets.items():
            x, y = tgt["x"], tgt["y"]
            particles = generate_particles_for_frame(
                x, y, n_particles=n_particles_per_target, std=std, rng=rng
            )
            all_particles.append(particles)

        all_particles = np.concatenate(all_particles, axis=0)  # (N_total, 2)

        particle_sequence.append({
            "timestamp_iso": ts,
            "particles_xy": all_particles
        })

    return data["time_step_seconds"], particle_sequence


def particles_to_rd(
    particles_xy_t: np.ndarray,
    particles_xy_prev: np.ndarray | None,
    dt: float,
    r_bins: int = 128,
    d_bins: int = 128,
    r_max: float = 200.0,
    v_max: float = 10.0,
    log_scale: bool = True
):
    """
    Minimal RD map from particles:
      range r = sqrt(x^2+y^2)
      vr approx = (r_t - r_{t-1}) / dt
    Returns: RD (r_bins, d_bins), r_edges, v_edges
    """
    x = particles_xy_t[:, 0]
    y = particles_xy_t[:, 1]
    r = np.sqrt(x**2 + y**2)

    if particles_xy_prev is None:
        vr = np.zeros_like(r)
    else:
        xp = particles_xy_prev[:, 0]
        yp = particles_xy_prev[:, 1]
        r_prev = np.sqrt(xp**2 + yp**2)

        # IMPORTANT: particles aren't identity-matched across frames,
        # so this is a coarse proxy. It's fine for this week's pipeline.
        # For a more physical vr, compute from target velocity model later.
        vr = (r - np.mean(r_prev)) / max(dt, 1e-9)

    # clip into plotting range
    r = np.clip(r, 0, r_max)
    vr = np.clip(vr, -v_max, v_max)

    RD_counts, r_edges, v_edges = np.histogram2d(
        r, vr,
        bins=[r_bins, d_bins],
        range=[[0, r_max], [-v_max, v_max]]
    )

    # ---- Add background noise + speckle (KEY) ----
    rng = np.random.default_rng(123)

    noise_floor = 0.15
    speckle_scale = 0.12

    RD_noise = noise_floor * rng.random(RD_counts.shape)

    RD_speckle = rng.exponential(scale=speckle_scale, size=RD_counts.shape)

    RD = RD_counts.astype(np.float32) + RD_noise + RD_speckle
    RD = np.log10(RD + 1e-3)
    RD = np.clip(RD, -3.0, None)

    return RD, r_edges, v_edges


def save_rd_png(RD, r_edges, v_edges, out_path: str, title: str = ""):
    out_path = str(out_path)
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

    extent = [v_edges[0], v_edges[-1], r_edges[0], r_edges[-1]]  # x=v, y=r
    plt.figure(figsize=(6, 4.5))
    plt.imshow(RD, origin="lower", aspect="auto", extent=extent)
    plt.xlabel("Radial Doppler proxy (m/s)")
    plt.ylabel("Range (m)")
    if title:
        plt.title(title)
    plt.colorbar(label="log10(count+1)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_rd_npy(RD, out_path: str):
    out_path = str(out_path)
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    np.save(out_path, RD)


# ---------------------------
# Main
# ---------------------------
def main():
    compiled_path = "compiled_positions.json"

    # output folders
    out_dir = Path("outputs/rd_maps/scenario_001")
    out_png = out_dir / "png"
    out_npy = out_dir / "npy"
    out_dir.mkdir(parents=True, exist_ok=True)

    dt, particle_seq = build_particle_sequence(
        compiled_path,
        n_particles_per_target=500,
        std=1.5,
        seed=42
    )

    prev = None

    for k, frame in enumerate(particle_seq):
        ts = frame["timestamp_iso"]
        particles = frame["particles_xy"]

        RD, r_edges, v_edges = particles_to_rd(
            particles_xy_t=particles,
            particles_xy_prev=prev,
            dt=dt,
            r_bins=128,
            d_bins=128,
            r_max=200.0,
            v_max=10.0,
            log_scale=True
        )

        # Save
        png_path = out_png / f"t{k:04d}.png"
        npy_path = out_npy / f"t{k:04d}.npy"
        save_rd_png(RD, r_edges, v_edges, png_path, title=f"RD map t={k} ({ts})")
        save_rd_npy(RD, npy_path)

        prev = particles

    print(f"✅ Saved RD PNGs to: {out_png}")
    print(f"✅ Saved RD arrays to: {out_npy}")
    print("Done.")


if __name__ == "__main__":
    main()

