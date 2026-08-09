import numpy as np
from src.dynamics.rigid_body_dynamics import RigidBodyDynamics


class FixedBaseDynamics(RigidBodyDynamics):
    """
    Fixed-base serial chain: a single leg bolted to a test stand, a manipulator, ...

    Nothing new is computed here. RigidBodyDynamics already handles the fixed-base
    case when floating_base=False -- it sets base_dof = 0 and S = I, and the
    regressor assembly writes joint i into row (i-1) instead of row (6+i-2).
    The identification equation is therefore the textbook one,

        tau = Y(q, dq, ddq) phi,

    with no J_c^T lambda term to eliminate.

    The four contact hooks are abstract in the base class, so they are given their
    no-contact form below. _compute_J_c returns an empty (0, nv) matrix, for which
    pinv(J_c) is (nv, 0) and pinv(J_c) @ J_c is the (nv, nv) zero matrix -- so the
    null-space projector P = I - pinv(J_c) J_c comes out as the identity and
    get_null_space_proj() is a no-op. No special-casing needed in the callers.
    """

    def __init__(self, urdf_file, config_file, mesh_dir=None):
        super(FixedBaseDynamics, self).__init__(
            urdf_file, config_file, mesh_dir, floating_base=False)

    def _contact_block_dim(self) -> int:
        return 3  # unused (no active contacts), kept consistent with point contacts

    def _active_contact_frames(self, cnt_schedule: np.ndarray) -> list[int]:
        return []

    def _compute_J_c(self, cnt_schedule: np.ndarray) -> np.ndarray:
        return np.zeros((0, self.nv))

    def _compute_lambda_c(self, ee_wrenches: np.ndarray,
                          cnt_schedule: np.ndarray) -> np.ndarray:
        return np.zeros(0)
