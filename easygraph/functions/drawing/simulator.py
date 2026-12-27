from copy import deepcopy

from .utils import safe_div


class Simulator:
    NODE_ATTRACTION = 0
    NODE_REPULSION = 1
    EDGE_REPULSION = 2
    CENTER_GRAVITY = 3

    def __init__(self, nums, forces, centers=1, damping_factor=0.999) -> None:
        self.nums = [nums] if isinstance(nums, int) else nums

        self.node_attraction = forces.get(self.NODE_ATTRACTION, None)
        self.node_repulsion = forces.get(self.NODE_REPULSION, None)
        self.edge_repulsion = forces.get(self.EDGE_REPULSION, None)
        self.center_gravity = forces.get(self.CENTER_GRAVITY, None)

        self.n_centers = len(centers)
        self.centers = centers

        if isinstance(self.node_repulsion, (int, float)):
            self.node_repulsion = [self.node_repulsion] * self.n_centers
        if isinstance(self.center_gravity, (int, float)):
            self.center_gravity = [self.center_gravity] * self.n_centers

        self.damping_factor = damping_factor

    def simulate(self, init_position, H, max_iter=400, epsilon=0.001, dt=2.0) -> None:
        import numpy as np

        """
        Simulate the force-directed layout algorithm.
        """
        position = np.array(init_position, dtype=float, copy=True)
        # Empty hyperedges have no center and exert no force.
        nonempty = H.any(axis=0)
        if not nonempty.all():
            H = H[:, nonempty]
        velocity = np.zeros_like(position)
        damping = 1.0
        for it in range(max_iter):
            position, velocity, stop = self._step(
                position, velocity, H, epsilon, damping, dt
            )
            if stop:
                break
            damping *= self.damping_factor
        return position

    def _step(self, position, velocity, H, epsilon, damping, dt):
        import numpy as np

        from scipy.spatial.distance import cdist

        """
        One step of the simulation.
        """
        v2v_dist = cdist(position, position)
        e_center = np.matmul(H.T, position) / H.sum(axis=0).reshape(-1, 1)
        v2e_dist = cdist(position, e_center) * H
        e2e_dist = cdist(e_center, e_center)

        centers = self.centers

        force = np.zeros_like(position)
        if self.node_attraction is not None:
            f = (
                self._node_attraction(position, e_center, v2e_dist)
                * self.node_attraction
            )
            assert np.isnan(f).sum() == 0
            force += f
        if self.node_repulsion is not None:
            f = self._node_repulsion(position, v2v_dist)
            if self.n_centers == 1:
                f *= self.node_repulsion[0]
            else:
                masks = np.zeros((position.shape[0], 1))
                masks[: self.nums[0]] = self.node_repulsion[0]
                masks[self.nums[0] :] = self.node_repulsion[1]
                f *= masks
            assert np.isnan(f).sum() == 0
            force += f
        if self.edge_repulsion is not None:
            f = self._edge_repulsion(e_center, H, e2e_dist) * self.edge_repulsion
            assert np.isnan(f).sum() == 0
            force += f
        if self.center_gravity is not None:
            masks = [np.zeros((position.shape[0], 1)), np.zeros((position.shape[0], 1))]
            masks[0][: self.nums[0]] = 1
            masks[1][self.nums[0] :] = 1
            for center, gravity, mask in zip(centers, self.center_gravity, masks):
                v2c_dist = cdist(position, center.reshape(1, -1))
                f = self._center_gravity(position, center, v2c_dist) * gravity * mask
                assert np.isnan(f).sum() == 0
                force += f

        force *= damping

        force = np.clip(force, -0.1, 0.1)
        position += force * dt
        velocity = force

        return position, velocity, self._stop_condition(velocity, epsilon)

    def _node_attraction(self, position, e_center, v2e_dist, x0=0.1, k=1.0):
        import numpy as np

        """
        Node attracted by edge center.
        """
        x = deepcopy(v2e_dist)
        x[v2e_dist > 0] -= x0
        f_scale = k * x  # (n, m)
        f_dir = (
            e_center[np.newaxis, :, :] - position[:, np.newaxis, :]
        )  # (1, m, 2) - (n, 1, 2) -> (n, m, 2)
        f_dir_len = np.linalg.norm(f_dir, axis=2)  # (n, m)
        # f_dir = f_dir / f_dir_len[:, :, np.newaxis]  # (n, m, 2)
        f_dir = safe_div(f_dir, f_dir_len[:, :, np.newaxis])  # (n, m, 2)
        f = f_scale[:, :, np.newaxis] * f_dir  # (n, m, 2)
        f = f.sum(axis=1)  # (n, 2)
        return f

    def _node_repulsion(self, position, v2v_dist, k=1.0, min_dist=1e-6):
        """Sum inverse-square forces, with no preferred direction at coincidence."""
        import numpy as np

        dist = np.maximum(v2v_dist, min_dist, dtype=float)
        dist[v2v_dist == 0] = np.inf
        magnitude = k / dist**2
        direction = np.subtract(position[:, None, :], position[None, :, :], dtype=float)
        distance = v2v_dist[:, :, None]
        np.divide(direction, distance, out=direction, where=distance > 0)
        return np.einsum("ij,ijk->ik", magnitude, direction)

    def _edge_repulsion(self, e_center, H, e2e_dist, k=1.0, min_dist=1e-6):
        """Distribute repulsion between edge centers to their incident nodes."""
        return H @ self._node_repulsion(e_center, e2e_dist, k, min_dist)

    def _center_gravity(self, position, center, v2c_dist, k=1):
        import numpy as np

        """
        Node attracted by center.
        """
        f_scale = v2c_dist  # (n, 1)
        f_dir = (
            center[np.newaxis, np.newaxis, :] - position[:, np.newaxis, :]
        )  # (1, 1, 2) - (n, 1, 2) -> (n, 1, 2)
        f_dir_len = np.linalg.norm(f_dir, axis=2)  # (n, 1)
        # f_dir = f_dir / f_dir_len[:, :, np.newaxis]  # (n, 1, 2)
        f_dir = safe_div(f_dir, f_dir_len[:, :, np.newaxis])  # (n, 1, 2)
        f = f_scale[:, :, np.newaxis] * f_dir  # (n, 1, 2)
        # f = jitter(f)
        f = f.sum(axis=1) * k
        return f

    def _stop_condition(self, velocity, epsilon):
        import numpy as np

        """
        Stop condition.
        """
        return np.linalg.norm(velocity) < epsilon
