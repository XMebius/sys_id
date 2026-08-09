"""
单腿辨识 —— 数据生成端（"虚拟机器人"）
========================================

本脚本扮演的角色是**真实机器人**：真机管线里这一步是把腿装上测试台、跑激励轨迹、
录下 (q, dq, ddq, tau)；这里用 MuJoCo + 已知惯性扰动来代替。产出与真机同格式的
data/<name>_robot_*.dat 文件，供 demo/single_leg/leg_identify.py（辨识端，结构对齐
demo/run_identification.py）离线辨识。真机到位后，只需替换本脚本，辨识端零改动。

  leg_data_gen.py ──写──> data/<name>_robot_{q,dq,ddq,tau}.dat   （数据）
                          data/<name>_phi_true.dat               （真值，仅评分用）
  leg_identify.py ──读──> 辨识 + 对真值打分

做法（对应 LMI 论文第 VI 节的 MIT Cheetah 单腿实验设定）：
  1. Pinocchio 读 dobot_leg.urdf 得到名义惯性
  2. 施加已知随机扰动 -> "真实"参数 phi_true（模拟 CAD 与实物的差距）
  3. 加载 mujoco/dobot_leg.xml（场景全在 XML 里），把扰动后惯性写进 MjModel，
     并做 XML/URDF 运动学一致性校验 + MuJoCo/Pinocchio 逆动力学交叉验证
  4. PD 跟踪关节空间多频正弦激励（Gautier & Khalil 路线），按采样率录数据

用法
----
    # 生成数据
    python demo/single_leg/leg_data_gen.py

    # 看激励动作（MuJoCo 原生 viewer，mesh 渲染，不写文件）
    python demo/single_leg/leg_data_gen.py --view

    # 换扰动幅度 / 随机种子
    python demo/single_leg/leg_data_gen.py --perturb 0.25 --seed 3
"""

import os
import sys
import time
import argparse

import numpy as np
import pinocchio as pin
import mujoco

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
)

from src.dynamics.fixed_base_dynamics import FixedBaseDynamics  # noqa: E402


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
LEG_XML = os.path.join(ROOT, "files", "dobot_quad_v2", "mujoco", "dobot_leg.xml")
MESH_DIR = os.path.join(ROOT, "files", "dobot_quad_v2", "meshes")

# 激励轨迹中心：腿必须弯着。thigh=calf=0 时大腿和小腿的转轴平行且连杆共线，
# 两者对关节力矩的贡献高度相关，回归矩阵会病态。
Q_CENTER = np.array([0.0, 0.80, -1.30])
Q_AMP = np.array([0.50, 0.80, 0.80])
# 互不通约的激励频率 (Hz)，避免轨迹提前闭合导致激励维度塌缩
FREQS = np.array([0.31, 0.53, 0.79, 1.13, 1.61])


# --------------------------------------------------------------------------- #
#                           已知惯性扰动（制造 phi_true）                         #
# --------------------------------------------------------------------------- #
def phi_from_inertias(inertias, njoints):
    """按 Pinocchio 的 toDynamicParameters() 顺序拼出 phi 向量（10*(njoints-1)）。"""
    phi = np.zeros(10 * (njoints - 1))
    for jid in range(1, njoints):
        phi[10 * (jid - 1) : 10 * jid] = inertias[jid].toDynamicParameters()
    return phi


def _pseudo_inertia(I: pin.Inertia) -> np.ndarray:
    """J = [[0.5*tr(Ibar)*E - Ibar, h], [h^T, m]]，Ibar 是**绕 body 原点**的二阶矩。"""
    m = I.mass
    c = np.asarray(I.lever)
    h = m * c
    Ibar = np.asarray(I.inertia) + m * (pin.skew(c) @ pin.skew(c).T)
    J = np.zeros((4, 4))
    J[:3, :3] = 0.5 * np.trace(Ibar) * np.eye(3) - Ibar
    J[:3, 3] = h
    J[3, :3] = h
    J[3, 3] = m
    return J


def _is_physically_consistent(I: pin.Inertia, tol=1e-12):
    """检查伪惯量 J 是否正定（完全物理一致 / 密度可实现）。"""
    if I.mass <= 0:
        return False, -1.0
    lam = float(np.min(np.linalg.eigvalsh(_pseudo_inertia(I))))
    return lam > tol, lam


def _ellipsoid_feasible(I: pin.Inertia, ell) -> bool:
    """
    检查惯性参数是否与包围椭球几何相容：CoM 在椭球内（LMI 论文 eq.22 的 C>=0），
    且 tr(J Q) >= 0（Thm 4 的椭球密度可实现性）。

    真实机器人的质量分布必然位于其真实几何内部，所以人为扰动出来的 phi_true 也
    必须满足这两条 —— 否则我们是在模拟一台物理上不可能的机器人，LMI 的椭球约束
    会把解硬推离"真值"，实验就失去意义了。
    """
    semi = np.asarray(ell["semi_axes"], dtype=float)
    ctr = np.asarray(ell["center"], dtype=float)
    c = np.asarray(I.lever)
    if np.sum(((c - ctr) / semi) ** 2) > 1.0:
        return False
    # 与 lmi_solver._construct_ellipsoid_matrix 相同的 Q（numpy 版）
    A = np.diag(1.0 / semi ** 2)
    Q = np.zeros((4, 4))
    Q[:3, :3] = -A
    Q[:3, 3] = A @ ctr
    Q[3, :3] = A @ ctr
    Q[3, 3] = 1.0 - ctr @ A @ ctr
    return float(np.trace(_pseudo_inertia(I) @ Q)) >= 0.0


def perturb_inertias(
    model, scale=0.15, com_shift=0.05, rot_scale=0.3, seed=0,
    ellipsoids=None, verbose=True
):
    """
    给每个 link 施加**已知**的惯性参数扰动，返回 (inertias, phi_true)。

    扰动方式（都保证结果仍然物理一致，即伪惯量 J 正定）：
      - 质量:   m' = m * (1 + u),  u ~ U(-scale, scale)
      - 质心:   c' = c + U(-1,1)^3 * scale * com_shift   （单位 m）
      - 惯量:   I' = R @ (S I S) @ R^T
                S = diag(1+u1, 1+u2, 1+u3) 是合同变换（保正定），
                R 是一个小随机旋转（角度 ~ scale*rot_scale rad），用来引入非零惯性积，
                否则 Ixy/Ixz/Iyz 恒为 0，辨识问题会退化。

    传入 ellipsoids（逐 link 包围椭球，与 LMI 求解器同一套）时，扰动结果还必须
    满足椭球几何相容性（见 _ellipsoid_feasible）——不满足就收缩重试。
    """
    rng = np.random.default_rng(seed)
    inertias = [model.inertias[i].copy() for i in range(model.njoints)]

    for jid in range(1, model.njoints):
        I0 = model.inertias[jid]
        for attempt in range(50):
            um = rng.uniform(-scale, scale)
            m = I0.mass * (1.0 + um)
            c = np.asarray(I0.lever) + rng.uniform(-1, 1, 3) * scale * com_shift
            s = 1.0 + rng.uniform(-scale, scale, 3)
            S = np.diag(s)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            ang = rng.uniform(-1, 1) * scale * rot_scale
            R = pin.exp3(axis * ang)
            Ic = R @ (S @ np.asarray(I0.inertia) @ S) @ R.T
            Ic = 0.5 * (Ic + Ic.T)
            cand = pin.Inertia(m, c, Ic)
            ok, _ = _is_physically_consistent(cand)
            if ok and ellipsoids is not None:
                ok = _ellipsoid_feasible(cand, ellipsoids[jid - 1])
            if ok:
                inertias[jid] = cand
                break
            scale_try = scale * 0.7 ** (attempt + 1)  # 收缩后重试
            scale = max(scale_try, 1e-4)
        else:
            raise RuntimeError(f"link {jid} 扰动后无法保持物理/几何一致性")

    phi_true = phi_from_inertias(inertias, model.njoints)

    if verbose:
        m0 = sum(model.inertias[i].mass for i in range(1, model.njoints))
        m1 = sum(inertias[i].mass for i in range(1, model.njoints))
        print(
            f"[扰动] 总质量 {m0:.6f} kg -> {m1:.6f} kg  (变化 {100*(m1-m0)/m0:+.2f}%)"
        )
        lam_min = min(
            _is_physically_consistent(inertias[i])[1] for i in range(1, model.njoints)
        )
        print(
            f"[扰动] 扰动后所有 link 的伪惯量最小特征值 = {lam_min:.3e} (>0 即物理一致)"
        )

    return inertias, phi_true


# --------------------------------------------------------------------------- #
#                        MuJoCo 模型加载 + 惯性写入                              #
# --------------------------------------------------------------------------- #
def _rot_to_mjquat(R):
    q = pin.Quaternion(np.asarray(R))  # Pinocchio 存 (x,y,z,w)
    q.normalize()
    c = q.coeffs()
    return np.array([c[3], c[0], c[1], c[2]])


def _joint_axis(jm):
    """
    Pinocchio 的轴对齐关节（JointModelRX/RY/RZ）把轴编码在**类型**里，没有 .axis 属性，
    所以必须按 shortname 分派 —— 用 getattr(jm, "axis", default) 会静默给错轴。
    """
    name = jm.shortname()
    axes = {
        "JointModelRX": [1.0, 0.0, 0.0],
        "JointModelRY": [0.0, 1.0, 0.0],
        "JointModelRZ": [0.0, 0.0, 1.0],
    }
    if name in axes:
        return np.array(axes[name])
    if name == "JointModelRevoluteUnaligned":
        return np.asarray(jm.axis).reshape(3)
    raise NotImplementedError(f"暂不支持的关节类型：{name}")


def check_xml_matches_urdf(mj_model, model, link_names):
    """
    dobot_leg.xml 与 dobot_leg.urdf 是两份手写文件，运动学必须逐项一致，
    否则后面所有对比都是在比较两台不同的机器人。惯性不查——它会被覆盖。
    """
    for jid in range(1, model.njoints):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, link_names[jid - 1])
        assert bid >= 0, f"XML 里找不到 body '{link_names[jid-1]}'"
        dp = np.abs(mj_model.body_pos[bid] - model.jointPlacements[jid].translation)
        assert np.max(dp) < 1e-12, (
            f"body '{link_names[jid-1]}' 位置不一致: XML={mj_model.body_pos[bid]} "
            f"URDF={model.jointPlacements[jid].translation}"
        )
        ja = mj_model.body_jntadr[bid]
        assert ja >= 0 and mj_model.jnt_type[ja] == mujoco.mjtJoint.mjJNT_HINGE
        da = np.abs(mj_model.jnt_axis[ja] - _joint_axis(model.joints[jid]))
        assert np.max(da) < 1e-12, f"joint {model.names[jid]} 轴不一致"
        # 关节顺序：XML 定义序必须等于运动树序，qpos/ctrl 才能直接对拷
        assert ja == jid - 1, f"joint {model.names[jid]} 顺序不一致 (XML 第 {ja} 个)"


def set_mj_inertias(mj_model, model, link_names, inertias):
    """
    把 pin.Inertia 列表写进 MjModel（质量 / 质心 / 主轴惯量）。

    先用 numpy 的 eigh 把惯量张量对角化再写 body_inertia + body_iquat：
    MuJoCo 读 XML 时用解析求解器 mju_eig3 对角化 fullinertia，在特征值接近退化时
    只有 ~1e-8 相对精度；LAPACK 先算好，两边才能做到机器精度一致。
    """
    for jid in range(1, model.njoints):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, link_names[jid - 1])
        I = inertias[jid]
        Ic = 0.5 * (np.asarray(I.inertia) + np.asarray(I.inertia).T)
        w, V = np.linalg.eigh(Ic)
        if np.linalg.det(V) < 0:  # 保证右手系，才能转四元数
            V[:, 0] = -V[:, 0]
        mj_model.body_mass[bid] = I.mass
        mj_model.body_ipos[bid] = np.asarray(I.lever)
        mj_model.body_inertia[bid] = w
        mj_model.body_iquat[bid] = _rot_to_mjquat(V)


def rnea_cross_check(mj_model, model, inertias, n=5, seed=123):
    """
    MuJoCo 逆动力学 vs Pinocchio RNEA（同一组随机状态）。
    这是"XML 几何 + 写入的惯性"与 Pinocchio 模型一致的端到端证明，机器精度级。
    """
    mdl = model.copy()
    for jid in range(1, model.njoints):
        mdl.inertias[jid] = inertias[jid]
    mdata = mdl.createData()
    mj_data = mujoco.MjData(mj_model)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        q = rng.uniform(-1, 1, model.nq)
        dq = rng.normal(size=model.nv) * 3
        ddq = rng.normal(size=model.nv) * 10
        mj_data.qpos[:], mj_data.qvel[:], mj_data.qacc[:] = q, dq, ddq
        mujoco.mj_inverse(mj_model, mj_data)
        tau_pin = pin.rnea(mdl, mdata, q, dq, ddq)
        worst = max(worst, np.max(np.abs(mj_data.qfrc_inverse - tau_pin)))
    return worst


# --------------------------------------------------------------------------- #
#                              激励与仿真                                        #
# --------------------------------------------------------------------------- #
def make_reference(nj, seed):
    """
    多频正弦激励：q_k(t) = c_k + A_k * sum_j w_kj sin(2*pi*f_j*t + p_kj) / sum_j |w_kj|

    归一化保证 |q_k - c_k| <= A_k，即轨迹严格落在限位内。
    返回 ref(t) -> (q_ref, dq_ref)。
    """
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.4, 1.0, (nj, len(FREQS)))
    P = rng.uniform(0, 2 * np.pi, (nj, len(FREQS)))
    N = np.abs(W).sum(axis=1, keepdims=True)
    W = W / N
    om = 2 * np.pi * FREQS

    def ref(t):
        s, c = np.sin(om * t + P), np.cos(om * t + P)
        q = Q_CENTER + Q_AMP * (W * s).sum(axis=1)
        dq = Q_AMP * (W * om * c).sum(axis=1)
        return q, dq

    return ref


def simulate(mj_model, mj_data, ref, duration, rate, dt_sim, Kp, Kd, viewer=None):
    """
    PD 跟踪激励轨迹，按 rate 采样记录 (q, dq, ddq, tau)。

    ddq 直接取 MuJoCo 的 qacc（解析值，非差分）—— 第一步先把数值微分这个误差源排除掉，
    确认辨识算法本身正确；差分/噪声等"脏"因素留到后面逐步加。
    tau 取 qfrc_actuator：无接触、无阻尼、无摩擦时它严格等于 RNEA 的 tau。
    """
    nj = mj_model.nu
    n = int(round(duration * rate))
    sub = int(round((1.0 / rate) / dt_sim))
    assert abs(sub * dt_sim - 1.0 / rate) < 1e-12, "采样率必须是仿真步长的整数倍"

    Q, V, A, T = (np.zeros((nj, n)) for _ in range(4))
    q0, _ = ref(0.0)
    mj_data.qpos[:] = q0
    mujoco.mj_forward(mj_model, mj_data)

    t_wall = time.time()
    for k in range(n):
        for j in range(sub):
            t = (k * sub + j) * dt_sim
            qr, dqr = ref(t)
            mj_data.ctrl[:] = Kp * (qr - mj_data.qpos) + Kd * (dqr - mj_data.qvel)
            if j == 0:
                # 先 forward 拿到与当前 ctrl 一致的 qacc，再记录，最后才积分
                mujoco.mj_forward(mj_model, mj_data)
                Q[:, k], V[:, k] = mj_data.qpos, mj_data.qvel
                A[:, k], T[:, k] = mj_data.qacc, mj_data.qfrc_actuator
            mujoco.mj_step(mj_model, mj_data)
            if viewer is not None and (k * sub + j) % max(1, int(1 / 60 / dt_sim)) == 0:
                if not viewer.is_running():
                    return None
                viewer.sync()
                lag = t_wall + (k * sub + j) * dt_sim - time.time()
                if lag > 0:
                    time.sleep(lag)
    return Q, V, A, T


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="单腿辨识：MuJoCo 数据生成（虚拟机器人）")
    p.add_argument(
        "--name",
        type=str,
        default="dobot_leg",
        help="数据集名，输出 data/<name>_robot_*.dat",
    )
    p.add_argument(
        "--view",
        action="store_true",
        help="打开 MuJoCo 原生 viewer 看激励动作（不写文件）",
    )
    p.add_argument("--duration", type=float, default=30.0, help="激励时长 (s)")
    p.add_argument("--rate", type=float, default=200.0, help="采样率 (Hz)")
    p.add_argument("--dt-sim", type=float, default=1e-4, help="MuJoCo 积分步长 (s)")
    p.add_argument("--perturb", type=float, default=0.20, help="惯性参数扰动幅度")
    p.add_argument("--seed", type=int, default=0, help="扰动/激励随机种子")
    p.add_argument("--pd-bw", type=float, default=8.0, help="PD 跟踪带宽 (Hz)")
    p.add_argument(
        "--data_dir", type=str, default=None, help="输出目录（默认 <repo_root>/data）"
    )
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir or os.path.join(ROOT, "data")

    print("=" * 88)
    print(f"单腿数据生成   MuJoCo {mujoco.__version__} / Pinocchio {pin.__version__}")
    print("=" * 88)

    # ---- 1. 名义模型 -> 施加已知扰动得到"真实"机器人 ----
    # mesh_dir 触发包围椭球计算（STL 包围盒 x config 里的裕量系数）：
    # 扰动必须尊重椭球几何，否则会造出"质量分布跑到几何外面"的不可能机器人，
    # LMI 的椭球约束会把解硬推离真值，实验失去意义。
    dyn = FixedBaseDynamics(URDF, CONFIG, MESH_DIR)
    model = dyn.rmodel
    print(f"[1/3] 施加扰动 (scale={args.perturb}, seed={args.seed}，受包围椭球约束)")
    inertias, phi_true = perturb_inertias(
        model, scale=args.perturb, com_shift=0.03, rot_scale=0.3, seed=args.seed,
        ellipsoids=dyn.get_bounding_ellipsoids()
    )

    # ---- 2. 加载场景 XML，写入真值惯性，一致性校验 ----
    mj_model = mujoco.MjModel.from_xml_path(LEG_XML)
    mj_model.opt.timestep = args.dt_sim
    check_xml_matches_urdf(mj_model, model, dyn.link_names)
    set_mj_inertias(mj_model, model, dyn.link_names, inertias)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_setConst(mj_model, mj_data)  # 惯性改了，重算派生常量
    err = rnea_cross_check(mj_model, model, inertias)
    print(f"[2/3] 场景 {os.path.relpath(LEG_XML, ROOT)} 已加载并写入真值惯性")
    print(
        f"       XML/URDF 运动学一致性校验通过；逆动力学交叉验证 "
        f"max|mj_inverse - rnea| = {err:.3e}"
    )

    ref = make_reference(dyn.nv, args.seed)
    I_eff = np.diag(pin.crba(model, dyn.rdata, Q_CENTER)).copy()
    wn = 2 * np.pi * args.pd_bw
    Kp, Kd = I_eff * wn**2, 2.0 * I_eff * wn

    # ---- viewer 模式：只看动作，不写文件 ----
    if args.view:
        from mujoco import viewer as mj_viewer

        print("[view] 打开 MuJoCo 原生 viewer（mesh 渲染），关窗即停")
        with mj_viewer.launch_passive(mj_model, mj_data) as v:
            v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.25, -14, -35
            v.cam.lookat[:] = [0.0, 0.02, -0.22]
            simulate(
                mj_model,
                mj_data,
                ref,
                args.duration,
                args.rate,
                args.dt_sim,
                Kp,
                Kd,
                viewer=v,
            )
        return 0

    # ---- 3. 仿真采数并落盘（与真机数据同格式：行=维度，列=时间，tab 分隔） ----
    print(f"[3/3] 仿真 {args.duration}s @ {args.rate}Hz (dt_sim={args.dt_sim})")
    t0 = time.time()
    Q, V, A, T = simulate(
        mj_model, mj_data, ref, args.duration, args.rate, args.dt_sim, Kp, Kd
    )
    print(f"       {Q.shape[1]} 个采样点，用时 {time.time()-t0:.1f}s")
    print(
        f"       |dq|max={np.abs(V).max():.2f} rad/s  |ddq|max={np.abs(A).max():.1f}"
        f" rad/s^2  |tau|max={np.abs(T).max():.2f} N*m"
    )

    os.makedirs(data_dir, exist_ok=True)
    # %.18e 保证 double 无损往返，辨识端才能复现 1e-16 级的自洽性
    for suffix, arr in (
        ("robot_q", Q),
        ("robot_dq", V),
        ("robot_ddq", A),
        ("robot_tau", T),
        ("phi_true", phi_true),
    ):
        path = os.path.join(data_dir, f"{args.name}_{suffix}.dat")
        np.savetxt(path, arr, delimiter="\t", fmt="%.18e")
        print(f"       写出 {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
