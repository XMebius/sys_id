"""
Single-leg (3-DoF, fixed-base) inertial parameter identification.

Same role and structure as demo/run_identification.py, only the robot is a
fixed-base leg instead of a floating-base quadruped:

    load_data(data/*.dat) -> get_y_tau -> solver -> print results

Where the data comes from is not this script's concern. Right now it is
produced by demo/single_leg/leg_data_gen.py (a MuJoCo stand-in for the real
robot); once the leg is on a real test stand, only that script is replaced and
this one stays as is.

Two differences from run_identification.py, both because a fixed base has no
contacts:
  - no null-space projection (P is the identity) and no S^T (S is the identity),
    so get_y_tau just stacks the regressors;
  - if data/<name>_phi_true.dat exists (simulated data only), the identified
    parameters are additionally compared against that ground truth.

Usage:
    python demo/single_leg/leg_data_gen.py     # generate data first
    python demo/single_leg/leg_identify.py
    python demo/single_leg/leg_identify.py --filter butterworth --no-plot
"""

import os
import sys
import argparse
import numpy as np
import scipy.signal as signal
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from src.solver.lmi_solver import LMISolver
from src.solver.nls_solver import NonlinearLeastSquares
from src.dynamics.fixed_base_dynamics import FixedBaseDynamics
from utils.plot_class import PlotClass
import matplotlib.pyplot as plt


def load_data(path, robot_name, filter_type):
    path = os.path.abspath(path) + os.sep

    # No contact file: a fixed-base leg swinging in the air has no contacts.
    # Read as float64 rather than the float32 used for real-robot logs -- the
    # simulated data is self-consistent to machine precision and float32 would
    # truncate that down to ~1e-7.
    robot_q = np.loadtxt(path + robot_name + "_robot_q.dat", delimiter="\t")
    robot_dq = np.loadtxt(path + robot_name + "_robot_dq.dat", delimiter="\t")
    robot_ddq = np.loadtxt(path + robot_name + "_robot_ddq.dat", delimiter="\t")
    robot_tau = np.loadtxt(path + robot_name + "_robot_tau.dat", delimiter="\t")

    if filter_type == "butterworth":
        order = 5
        cutoff_freq = 0.15  # normalized (Nyquist=1.0)
        b, a = signal.butter(order, cutoff_freq, btype="low", analog=False)
        robot_dq = signal.filtfilt(b, a, robot_dq, axis=1)
        robot_ddq = signal.filtfilt(b, a, robot_ddq, axis=1)
        robot_tau = signal.filtfilt(b, a, robot_tau, axis=1)

    elif filter_type == "savitzky":
        polyorder = 5
        window_length = 11  # must be odd and > polyorder
        robot_dq = savgol_filter(robot_dq, window_length, polyorder)
        robot_ddq = savgol_filter(robot_ddq, window_length, polyorder)
        robot_tau = savgol_filter(robot_tau, window_length, polyorder)

    elif filter_type == "none":
        pass
    else:
        raise ValueError(f"Unknown filter_type='{filter_type}'. Use: none | butterworth | savitzky")

    # Ground truth, written by leg_data_gen.py. Absent for real-robot data.
    phi_true_path = path + robot_name + "_phi_true.dat"
    phi_true = np.loadtxt(phi_true_path) if os.path.exists(phi_true_path) else None

    return robot_q, robot_dq, robot_ddq, robot_tau, phi_true

def get_y_tau(q, dq, ddq, torque, leg_dyn):
    # Compute the regressor matrix Y and the torque vector Tau for each time step and stack them.
    Y = []
    Tau = []
    for i in range(q.shape[1]):
        # Make sure to update the kinematics in the dynamics model at each time step
        leg_dyn.update_fk(q[:, i], dq[:, i], ddq[:, i])
        y = leg_dyn.get_regressor_matrix(q[:, i], dq[:, i], ddq[:, i])
        # No contact constraints on a fixed base, so the null-space projection
        # of run_identification.py is skipped here (P would be the identity),
        # and S^T is the identity as well. get_regressor_matrix returns an
        # internal buffer, so the copy is required before stacking.
        Y.append(y.copy())
        Tau.append(torque[:, i])
    return Y, Tau

def repo_root_from_this_file():
    # demo/single_leg/leg_identify.py -> repo root is two levels up from demo/single_leg/
    dir_path = os.path.dirname(os.path.realpath(__file__))   # .../demo/single_leg
    return os.path.dirname(os.path.dirname(dir_path))        # repo root

def get_robot_paths(root, robot):
    """
    Central place to map robot name -> urdf/config/description folder.
    Extend this dict as you add more legs.
    """
    robots = {
        # Front-left leg of the Dobot quadruped, extracted verbatim from
        # dobot_quad_ros.urdf and bolted to a fixed base. The LMI bounding
        # ellipsoids come from the STL bounding boxes in mesh_dir, inflated by
        # bounding_ellipsoid_scale in the config (the hip's CAD inertia is not
        # density-realizable inside the exact hip.STL box).
        "dobot_leg": {
            "description_dir": os.path.join(root, "files", "dobot_quad_v2"),
            "urdf": os.path.join(root, "files", "dobot_quad_v2", "urdf", "dobot_leg.urdf"),
            "config": os.path.join(root, "files", "dobot_quad_v2", "dobot_leg_config.yaml"),
            "mesh_dir": os.path.join(root, "files", "dobot_quad_v2", "meshes"),
        },
    }

    if robot not in robots:
        raise ValueError(f"Unknown robot='{robot}'. Available: {list(robots.keys())}")
    return robots[robot]

def print_identifiable_rank(Y):
    """
    A fixed-base serial chain is structurally rank deficient: only some
    combinations of the 10*L inertial parameters ("base parameters") affect the
    joint torques, the rest lie in the null space of Y and carry no information
    at all. For this 3-DoF leg the rank is 17 out of 30 -- link masses in
    particular are nearly unidentifiable, so do not read a large change in an
    individual mass as an identification failure.

    cond(Y) is therefore always inf and worthless; what matters is the condition
    number *inside* the identifiable subspace, which measures excitation quality.
    """
    s = np.linalg.svd(Y, compute_uv=False)
    rank = int((s > s[0] * 1e-9).sum())
    print(f"\nRegressor Y{Y.shape}: identifiable rank {rank}/{Y.shape[1]}, "
          f"subspace condition number {s[0]/s[rank-1]:.1f}")

def solve_lmi(q, dq, ddq, tau, leg_dyn, phi_true, plot):
    num_of_links = leg_dyn.get_num_links()
    phi_nominal = leg_dyn.get_phi_nominal()
    bounding_ellipsoids = leg_dyn.get_bounding_ellipsoids()

    # Total mass enters the LMI as a HARD equality constraint, so it must be the
    # mass of the actual (perturbed) leg, not the nominal one -- on a real test
    # stand you get this number by putting the leg on a scale. For simulated
    # data the generator's ground truth provides the same number. This is a
    # measurement, not ground-truth leakage: a scale cannot tell you any of the
    # 30 per-link parameters.
    if phi_true is not None:
        total_mass = float(np.sum(phi_true[0::10]))
    else:
        total_mass = leg_dyn.get_robot_mass()

    # Compute the regressor matrix Y and the torque vector Tau for all time steps.
    # No friction regressors yet (same as solve_nls).
    Y, Torque = get_y_tau(q, dq, ddq, tau, leg_dyn)
    Y = np.vstack(Y)
    Torque = np.hstack(Torque)
    print_identifiable_rank(Y)

    solver = LMISolver(
        Y, Torque, num_of_links, phi_nominal, total_mass, bounding_ellipsoids
    )
    phi_identified, _, _ = solver.solve_fully_consistent(lambda_reg=1e-4, tol=1e-8, max_iters=1000)

    # Reporting: a priori vs identified, exactly as in run_identification.py
    leg_dyn.print_inertial_params(phi_nominal, phi_identified)
    leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_nominal, "Nominal")
    leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_identified, "Identified")

    if phi_true is not None:
        print("\n" + "=" * 71)
        print("Ground truth comparison (simulated data): true vs identified")
        print("=" * 71)
        leg_dyn.print_inertial_params(phi_true, phi_identified)
        leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_true, "Ground-truth")

    if plot:
        plotter = PlotClass(phi_nominal)
        plotter.plot_mass(phi_identified, "Mass Comparison")
        plotter.plot_inertia(phi_identified, "Inertia Comparison")
        plt.show()

    return phi_identified

def solve_nls(q, dq, ddq, tau, leg_dyn, phi_true, plot):
    num_of_links = leg_dyn.get_num_links()
    phi_nominal = leg_dyn.get_phi_nominal()

    # Compute the regressor matrix Y and the torque vector Tau for all time steps.
    # No friction regressors yet: the simulated data has no joint damping or
    # Coulomb friction. They get identified alongside phi (as in eq. 24-25 of the
    # LMI paper) once friction is added to the data generator.
    Y, Torque = get_y_tau(q, dq, ddq, tau, leg_dyn)

    # Convert the stacked lists into numpy matrices for the solver
    Y = np.vstack(Y)
    Torque = np.hstack(Torque)
    print_identifiable_rank(Y)

    solver = NonlinearLeastSquares(
        Y, Torque, num_of_links, phi_nominal
    )
    phi_identified, _, _ = solver.solve_gn_exp(lambda_reg=1e-6, max_iters=500, tol=1e-10)

    # Reporting: a priori vs identified, exactly as in run_identification.py
    leg_dyn.print_inertial_params(phi_nominal, phi_identified)
    leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_nominal, "Nominal")
    leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_identified, "Identified")

    # Simulated data only: score against the ground truth the generator used.
    # Passing phi_true as the "a priori" column makes the error % column read as
    # the identification error. phi_true never enters the solver.
    if phi_true is not None:
        print("\n" + "=" * 71)
        print("Ground truth comparison (simulated data): true vs identified")
        print("=" * 71)
        leg_dyn.print_inertial_params(phi_true, phi_identified)
        leg_dyn.print_tau_prediction_rmse(q, dq, ddq, tau, phi_true, "Ground-truth")

    if plot:
        plotter = PlotClass(phi_nominal)
        plotter.plot_mass(phi_identified, "Mass Comparison")
        plotter.plot_inertia(phi_identified, "Inertia Comparison")
        plt.show()

    return phi_identified

def parse_args():
    p = argparse.ArgumentParser(description="Single-leg offline inertial parameter identification")
    p.add_argument("--robot", type=str, default="dobot_leg", help="Robot name (e.g., dobot_leg)")
    p.add_argument("--solver", type=str, default="nls", choices=["nls", "lmi"],
                   help="Solver backend: nls (log-Cholesky) or lmi (SDP)")
    p.add_argument("--filter", type=str, default="none",
                   choices=["none", "butterworth", "savitzky"],
                   help="Pre-filter for dq/ddq/tau (use none for clean simulated data)")
    p.add_argument("--data_dir", type=str, default=None,
                   help="Path to data directory (defaults to <repo_root>/data)")
    p.add_argument("--no-plot", action="store_true", help="Skip the comparison plots")
    p.add_argument("--val-frac", type=float, default=0.3,
                   help="Fraction of the dataset (taken from the end) held out for "
                        "validation. The solver never sees it. Set 0 to train on all data.")
    p.add_argument("--rate", type=float, default=200.0,
                   help="Sample rate of the dataset (Hz), only used for plot time axes")
    p.add_argument("--save-fig", type=str, default=None,
                   help="Save the validation trace figure to this path (works with --no-plot)")
    return p.parse_args()

def plot_validation_traces(q, dq, ddq, tau, phi_hat, leg_dyn, rate,
                           save_path=None, show=True):
    """
    Validation traces in the style of Fig. 4 of the LMI paper: joint angles on
    the left, measured vs predicted torques on the right, on data the solver
    has never seen. The closer the two torque lines, the better the identified
    model generalizes (as opposed to memorizing the training segment).
    """
    Y, _ = get_y_tau(q, dq, ddq, tau, leg_dyn)
    tau_pred = (np.vstack(Y) @ phi_hat).reshape(-1, leg_dyn.nv).T   # (3, N)
    t = np.arange(q.shape[1]) / rate
    names = ["abad", "thigh", "calf"]

    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for k in range(3):
        rmse = np.sqrt(np.mean((tau_pred[k] - tau[k]) ** 2))
        axes[k, 0].plot(t, q[k], color="#1565c0", lw=1.0)
        axes[k, 0].set_ylabel(f"{names[k]}\nangle (rad)")
        axes[k, 1].plot(t, tau[k], color="#616161", lw=1.0, label="measured")
        axes[k, 1].plot(t, tau_pred[k], color="#c62828", lw=1.0, ls="--",
                        label="identified")
        axes[k, 1].set_ylabel("torque (Nm)")
        axes[k, 1].set_title(f"RMSE = {rmse:.2e} Nm", fontsize=9, loc="right")
        for ax in axes[k]:
            ax.grid(alpha=0.3)
    axes[0, 1].legend(loc="upper right", fontsize=9)
    axes[2, 0].set_xlabel("time (s)")
    axes[2, 1].set_xlabel("time (s)")
    fig.suptitle("Validation segment: measured vs identified-model torque "
                 "(data never seen by the solver)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"validation trace figure saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    # Step 1: Parse arguments and set up paths
    args = parse_args()
    root = repo_root_from_this_file()

    data_dir = args.data_dir or os.path.join(root, "data")
    robot_paths = get_robot_paths(root, args.robot)

    # You only need to provide the mesh_dir if you want to use the LMI solver.
    # For the NLS solver, you can set mesh_dir=None.
    mesh_dir = robot_paths["mesh_dir"] if args.solver == "lmi" else None

    # Step 2: Load and optionally filter data, then split train / validation.
    # The tail of the recording is held out: the solver only sees the head,
    # and all trace plots / validation RMSE come from the tail (same protocol
    # as the LMI paper, which validated on the samples after the training set).
    # phi_true is None for real-robot data; it is only used for scoring.
    q, dq, ddq, tau, phi_true = load_data(data_dir, args.robot, args.filter)
    N = q.shape[1]
    n_val = int(round(args.val_frac * N))
    n_tr = N - n_val
    tr = slice(0, n_tr)
    val = slice(n_tr, N)
    print(f"dataset: {N} samples -> train {n_tr}, validation {n_val}")

    # Step 3: Build dynamics model of the leg.
    # This is needed to compute the regressor matrix.
    leg_dyn = FixedBaseDynamics(robot_paths["urdf"], robot_paths["config"], mesh_dir)

    # Step 4: Solve for inertial parameters on the TRAINING segment only
    if args.solver == "lmi":
        phi_hat = solve_lmi(q[:, tr], dq[:, tr], ddq[:, tr], tau[:, tr],
                            leg_dyn, phi_true, not args.no_plot)
    elif args.solver == "nls":
        phi_hat = solve_nls(q[:, tr], dq[:, tr], ddq[:, tr], tau[:, tr],
                            leg_dyn, phi_true, not args.no_plot)
    else:
        raise ValueError(f"Unknown solver '{args.solver}'")

    # Step 5: Validation on the held-out segment
    if n_val > 0:
        print("\n" + "=" * 71)
        print(f"Validation on the held-out tail ({n_val} samples)")
        print("=" * 71)
        leg_dyn.print_tau_prediction_rmse(q[:, val], dq[:, val], ddq[:, val],
                                          tau[:, val], leg_dyn.get_phi_nominal(),
                                          "Nominal (validation)")
        leg_dyn.print_tau_prediction_rmse(q[:, val], dq[:, val], ddq[:, val],
                                          tau[:, val], phi_hat,
                                          "Identified (validation)")
        if args.save_fig or not args.no_plot:
            plot_validation_traces(q[:, val], dq[:, val], ddq[:, val], tau[:, val],
                                   phi_hat, leg_dyn, args.rate,
                                   save_path=args.save_fig, show=not args.no_plot)


if __name__ == "__main__":
    main()
