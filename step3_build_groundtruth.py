import json
from datetime import datetime
from collections import defaultdict

import numpy as np

from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
from stonesoup.plotter import Plotter
import matplotlib.pyplot as plt

def build_ground_truth_paths(compiled_json_path):
    with open(compiled_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    timeline = data["timeline"]

    paths = defaultdict(lambda: GroundTruthPath())

    for frame in timeline:
        timestamp_iso = frame["timestamp_iso"]
        timestamp = datetime.fromisoformat(timestamp_iso)

        for target_id, tgt in frame["targets"].items():
            x = tgt["x"]
            y = tgt["y"]

            state_vector = np.array([[x], [y]])

            state = GroundTruthState(
                state_vector=state_vector,
                timestamp=timestamp
            )

            paths[target_id].append(state)

    return paths


def main():
    compiled_path = "compiled_positions.json"
    paths = build_ground_truth_paths(compiled_path)

    print("Generated Ground Truth Paths:\n")

    for tid, path in paths.items():
        print(f"Target {tid} has {len(path)} states")
        first_state = path[0]
        print(" First state:", first_state.state_vector.flatten(), first_state.timestamp)
        print()

    plotter = Plotter()
    plotter.plot_ground_truths(set(paths.values()), mapping=[0, 1])
    plt.show()

    return paths


if __name__ == "__main__":
    main()
