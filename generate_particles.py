import json
import numpy as np


def load_compiled_positions(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_particles_for_frame(x, y, n_particles=500, std=1.5, rng=None):
    """
    Around true position (x, y), sample Gaussian particle cloud.
    """
    rng = rng or np.random.default_rng()
    px = rng.normal(loc=x, scale=std, size=n_particles)
    py = rng.normal(loc=y, scale=std, size=n_particles)
    return np.stack([px, py], axis=1)


def build_particle_sequence(compiled_json_path):
    data = load_compiled_positions(compiled_json_path)

    timeline = data["timeline"]
    particle_sequence = []

    rng = np.random.default_rng(42)

    for frame in timeline:
        timestamp = frame["timestamp_iso"]
        targets = frame["targets"]

        frame_particles = []

        for target_id, tgt in targets.items():
            x = tgt["x"]
            y = tgt["y"]

            particles = generate_particles_for_frame(
                x, y,
                n_particles=500,
                std=1.5,
                rng=rng
            )

            frame_particles.append({
                "target_id": target_id,
                "particles": particles
            })

        particle_sequence.append({
            "timestamp_iso": timestamp,
            "targets": frame_particles
        })

    return particle_sequence


def main():
    compiled_path = "compiled_positions.json"
    particle_sequence = build_particle_sequence(compiled_path)

    print("\nParticle generation complete.\n")

    first_frame = particle_sequence[0]
    print("First timestamp:", first_frame["timestamp_iso"])

    for tgt in first_frame["targets"]:
        print(f"Target {tgt['target_id']} particles shape:",
              tgt["particles"].shape)

    return particle_sequence


if __name__ == "__main__":
    main()
