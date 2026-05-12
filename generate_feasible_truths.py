from datetime import datetime, timedelta
import numpy as np
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from stonesoup.types.array import StateVector
from stonesoup.types.state import GaussianState
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState


def propagate_truth(
    target_id: str,
    start_time: datetime,
    dt_seconds: float,
    n_steps: int,
    x0: float, vx0: float, y0: float, vy0: float,
    q: float = 0.05,
    seed: int = 0
) -> GroundTruthPath:

    rng = np.random.default_rng(seed)

    dt = timedelta(seconds=dt_seconds)

    # 2D CV model: one CV for x, one CV for y
    model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(q), ConstantVelocity(q)]
    )

    # initial GaussianState for propagation (mean state)
    state = GaussianState(
        state_vector=StateVector([x0, vx0, y0, vy0]),
        covar=np.diag([1e-3, 1e-3, 1e-3, 1e-3]),
        timestamp=start_time
    )

    path = GroundTruthPath(id=target_id)

    for k in range(n_steps):
        truth_sv_xy = np.array([[state.state_vector[0, 0]], [state.state_vector[2, 0]]], dtype=float)
        path.append(GroundTruthState(state_vector=truth_sv_xy, timestamp=state.timestamp))

        if k < n_steps - 1:
            new_sv = model.function(state=state, noise=True, time_interval=dt)
            state = GaussianState(
                state_vector=new_sv,
                covar=state.covar,
                timestamp=state.timestamp + dt
            )

    return path


def main():
    start_time = datetime.now().replace(microsecond=0)
    dt_seconds = 1.0
    n_steps = 10

    # Example: two feasible targets with consistent kinematics
    T1 = propagate_truth(
        "T1", start_time, dt_seconds, n_steps,
        x0=5.0, vx0=2.0, y0=0.0, vy0=0.2,
        q=0.05, seed=1
    )

    T2 = propagate_truth(
        "T2", start_time, dt_seconds, n_steps,
        x0=0.0, vx0=0.3, y0=18.0, vy0=-2.2,
        q=0.05, seed=2
    )

    truths = [T1, T2]

    # quick print
    for p in truths:
        print(f"{p.id}: {len(p)} states")
        print(" first:", p[0].state_vector.flatten(), p[0].timestamp)
        print(" last :", p[-1].state_vector.flatten(), p[-1].timestamp)

    return truths


if __name__ == "__main__":
    main()