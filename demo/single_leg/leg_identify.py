"""
单腿辨识 —— 辨识端（结构对齐 demo/run_identification.py）
==========================================================

与官方 demo 相同的角色和流程，只是机器人从整机换成固定基单腿：

    load_data(data/*.dat) -> 建回归器 get_y_tau -> solver -> 打印结果

数据从哪来本脚本不关心：现在由 demo/single_leg/leg_data_gen.py（MuJoCo 虚拟机器人）生成，
将来换成真机录的数据，本脚本零改动。与 demo 的差异只有两处，都源于固定基无接触：
  - 不需要零空间投影（P 恒等于 I），也不需要 S^T（S = I）；
  - 若 data/<name>_phi_true.dat 存在（仿真数据才有），额外对真值打分。

用法
----
    python demo/single_leg/leg_data_gen.py            # 先生成数据（或将来：真机录数据）
    python demo/single_leg/leg_identify.py            # 再辨识
    python demo/single_leg/leg_identify.py --filter butterworth   # 带低通滤波（脏数据时用）
"""

import os
import sys
import argparse

import numpy as np
import scipy.signal as signal
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from src.dynamics.fixed_base_dynamics import FixedBaseDynamics  # noqa: E402
from src.solver.nls_solver import NonlinearLeastSquares  # noqa: E402


def setup_console():
    """Windows 控制台默认是 GBK，中文/符号会报 UnicodeEncodeError，这里强制 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


setup_console()

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
URDF = os.path.join(ROOT, "files", "dobot_quad_v2", "urdf", "dobot_leg.urdf")
CONFIG = os.path.join(ROOT, "files", "dobot_quad_v2", "dobot_leg_config.yaml")

# phi 的 Pinocchio 顺序（toDynamicParameters）：
#   m: 质量 (kg)
#   h = m * c: 一阶矩 (kg*m)，c 是质心在关节系下的位置
#   I**: 绕**关节原点**的惯量张量分量 (kg*m^2)，注意不是绕质心！
#       与 URDF 里的 <inertia>（绕质心）差一个平行轴项
PHI_LABELS = ["m", "h_x", "h_y", "h_z", "I_xx", "I_xy", "I_yy", "I_xz", "I_yz", "I_zz"]


def load_data(path, name, filter_type):
    """
    与 demo/run_identification.py 的 load_data 同构。差异：
      - 无 contact 文件（固定基无接触）；
      - 用 float64 读（demo 用 float32 够真机噪声用；这里要保住仿真数据的
        机器精度自洽性，否则 1e-16 级的验证链会被读取精度截断）。
    """
    path = os.path.abspath(path) + os.sep
    q = np.loadtxt(path + name + "_robot_q.dat", delimiter="\t")
    dq = np.loadtxt(path + name + "_robot_dq.dat", delimiter="\t")
    ddq = np.loadtxt(path + name + "_robot_ddq.dat", delimiter="\t")
    tau = np.loadtxt(path + name + "_robot_tau.dat", delimiter="\t")

    if filter_type == "butterworth":
        b, a = signal.butter(5, 0.15, btype="low", analog=False)
        dq = signal.filtfilt(b, a, dq, axis=1)
        ddq = signal.filtfilt(b, a, ddq, axis=1)
        tau = signal.filtfilt(b, a, tau, axis=1)
    elif filter_type == "savitzky":
        dq = savgol_filter(dq, 11, 5)
        ddq = savgol_filter(ddq, 11, 5)
        tau = savgol_filter(tau, 11, 5)
    elif filter_type != "none":
        raise ValueError(f"Unknown filter_type='{filter_type}'")

    phi_true_path = path + name + "_phi_true.dat"
    phi_true = np.loadtxt(phi_true_path) if os.path.exists(phi_true_path) else None
    return q, dq, ddq, tau, phi_true


def get_y_tau(q, dq, ddq, torque, dyn):
    """
    与 demo 的 get_y_tau 同构。固定基无接触 => 零空间投影 P = I、S = I，
    直接堆叠即可（demo 里的 P @ y 与 P @ S.T @ tau 在这里都是恒等操作）。
    """
    Y, Tau = [], []
    for i in range(q.shape[1]):
        dyn.update_fk(q[:, i], dq[:, i], ddq[:, i])
        # get_regressor_matrix 返回的是内部缓冲区，必须 copy
        Y.append(dyn.get_regressor_matrix(q[:, i], dq[:, i], ddq[:, i]).copy())
        Tau.append(torque[:, i])
    return np.vstack(Y), np.hstack(Tau)


def identifiable_basis(Y, rtol=1e-9):
    """
    回归矩阵 Y 的行空间正交基 V_r（"可辨识子空间"），以及数值秩 r。

    对固定基串联链，10*L 个惯性参数里只有一部分组合（"基参数"）会影响关节力矩，
    其余方向落在 Y 的零空间里 —— 它们对 tau 的贡献严格为 0，数据里根本没有关于
    它们的信息。单腿实测：30 个参数只有 17 个可辨识方向。

    因此**不能**拿 ||phi_hat - phi_true|| 打分：不可辨识方向上求解器怎么漂都无所谓，
    那部分误差只反映正则化把参数拉到了哪里，不反映辨识质量。
    """
    _, s, Vt = np.linalg.svd(Y, full_matrices=False)
    r = int((s > s[0] * rtol).sum())
    return Vt[:r].T, r, s


def print_phi_table(names, columns, frac_idf=None):
    """
    按 phi 序列逐参数打印若干列（如 nominal / true / identified）。
    columns: [(列名, phi 向量), ...]；frac_idf: 每个参数落在可辨识子空间的比例(0~1)。
    """
    heads = "".join(f"{h:>13}" for h, _ in columns)
    tail = f"{'|idf-true|':>13}{'可辨识度':>9}" if frac_idf is not None else ""
    print(f"{'link':<12}{'param':<6}{heads}{tail}")
    for i, nm in enumerate(names):
        short = nm.replace("link_front_left_", "")
        for j, lbl in enumerate(PHI_LABELS):
            k = 10 * i + j
            row = "".join(f"{p[k]:13.6f}" for _, p in columns)
            if frac_idf is not None:
                err = abs(columns[-1][1][k] - dict(columns)["true"][k])
                row += f"{err:13.2e}{frac_idf[k]:9.2f}"
            print(f"{short if j == 0 else '':<12}{lbl:<6}{row}")
        print()


def report(dyn, phi_nom, phi_true, phi_hat, Y, tau, label):
    """打分。phi_true 只在这里出现——它从未进入求解；真机数据没有它，只打印 RMSE。"""
    names = dyn.link_names
    print(f"\n{'='*92}\n结果：{label}\n{'='*92}")

    if phi_true is not None:
        Vr, r, sv = identifiable_basis(Y)
        # 每个参数轴落在可辨识子空间的比例：1=完全可辨识，0=完全不可辨识。
        # 可辨识度低的参数 |idf-true| 大是正常的（数据没信息，参数被正则化按在
        # 先验附近），不是算法错误。
        frac_idf = (Vr**2).sum(axis=1)
        print_phi_table(
            names,
            [("nominal", phi_nom), ("true", phi_true), ("identified", phi_hat)],
            frac_idf=frac_idf)
        print(f"可辨识子空间：秩 {r} / {phi_nom.size}   "
              f"(sigma_{r-1}={sv[r-1]:.3e}, sigma_{r}={sv[r]:.3e})")
        d_nom, d_hat = phi_nom - phi_true, phi_hat - phi_true
        print(f"{'':<14}{'总误差':>12}{'可辨识分量':>14}{'不可辨识分量':>16}")
        for nm, d in (("nominal", d_nom), ("identified", d_hat)):
            di = Vr.T @ d
            print(f"  {nm:<12}{np.linalg.norm(d):12.6f}{np.linalg.norm(di):14.6f}"
                  f"{np.linalg.norm(d - Vr @ di):16.6f}")
        ratio = np.linalg.norm(Vr.T @ d_hat) / np.linalg.norm(Vr.T @ d_nom)
        print(f"  => 可辨识方向上的误差降低到 {100*ratio:.2f}%   <- 衡量辨识质量的指标")
    else:
        print_phi_table(names, [("nominal", phi_nom), ("identified", phi_hat)])
        print("（无 phi_true 文件——真机数据模式，只看力矩预测 RMSE）")

    print()
    cols = [("nominal", phi_nom), ("identified", phi_hat)]
    if phi_true is not None:
        cols.append(("true", phi_true))
    for nm, p in cols:
        res = Y @ p - tau
        print(f"    力矩预测 RMSE [{nm:>10}] = {np.sqrt(np.mean(res**2)):.6e} N*m")


def solve_nls(q, dq, ddq, tau, dyn, phi_true, lambda_reg):
    """与 demo 的 solve_nls 同构：建回归器 -> NLS 求解 -> 报告。"""
    phi_nom = dyn.get_phi_nominal().copy()
    Y, Tau = get_y_tau(q, dq, ddq, tau, dyn)

    # 不打印 cond(Y)：固定基串联链的 Y 结构性秩亏，cond 恒为 inf 没有信息量。
    # 有意义的是可辨识子空间内部的条件数，它衡量激励轨迹的质量（越小越好）。
    _, r, sv = identifiable_basis(Y)
    print(f"回归矩阵 Y{Y.shape}   可辨识秩 {r}/{phi_nom.size}   "
          f"子空间条件数 {sv[0]/sv[r-1]:.1f}")

    solver = NonlinearLeastSquares(Y, Tau, dyn.get_num_links(), phi_nom)
    phi_hat, _, _ = solver.solve_gn_exp(lambda_reg=lambda_reg, max_iters=500,
                                        tol=1e-10, verbose=1)

    report(dyn, phi_nom, phi_true, phi_hat, Y, Tau, "NLS (log-Cholesky)")
    return phi_hat


def parse_args():
    p = argparse.ArgumentParser(description="单腿 3DoF 固定基惯性参数辨识")
    p.add_argument("--name", type=str, default="dobot_leg",
                   help="数据集名（data/<name>_robot_*.dat）")
    p.add_argument("--filter", type=str, default="none",
                   choices=["none", "butterworth", "savitzky"],
                   help="dq/ddq/tau 预滤波（干净仿真数据用 none）")
    p.add_argument("--lambda-reg", type=float, default=1e-6, help="NLS 正则化权重")
    p.add_argument("--data_dir", type=str, default=None,
                   help="数据目录（默认 <repo_root>/data）")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir or os.path.join(ROOT, "data")

    # 数据流：dobot_leg.urdf --Pinocchio--> rmodel.inertias
    #   --RigidBodyDynamics._compute_phi_nom_pin--> toDynamicParameters() -> phi_nom
    q, dq, ddq, tau, phi_true = load_data(data_dir, args.name, args.filter)
    dyn = FixedBaseDynamics(URDF, CONFIG)

    print(f"数据 {args.name}: {q.shape[1]} 帧   模型: {dyn.num_links} link / "
          f"{dyn.nv} DoF   先验: {os.path.relpath(URDF, ROOT)}")
    print_phi_table(dyn.link_names, [("phi_nom", dyn.get_phi_nominal())])

    solve_nls(q, dq, ddq, tau, dyn, phi_true, args.lambda_reg)


if __name__ == "__main__":
    main()
