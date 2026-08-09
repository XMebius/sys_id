# `rigid_body_dynamics.py` 的数学形式

> 本文把 `src/dynamics/rigid_body_dynamics.py`（766 行）的每一段代码对应到它实现的数学公式，供对照阅读。
> 文中标注 ✅ 的公式都用数值实验验证过（残差量级已注明），标注 ⚠️ 的是实际存在的问题。
>
> 阅读建议：先看 §1 的全局图景和 §14 的代码索引表，再按需跳到具体小节。

---

## 目录

- [1. 全局图景：这个文件在辨识管线里的位置](#1-全局图景这个文件在辨识管线里的位置)
- [2. 记号与维度](#2-记号与维度)
- [3. 惯性参数向量 φ](#3-惯性参数向量-φ)
- [4. 三个基础算子](#4-三个基础算子)    
- [5. 经典回归器 Y（核心）](#5-经典回归器-y核心)
- [6. 动量回归器 W₁ / W₂](#6-动量回归器-w₁--w₂)
- [7. 接触零空间投影 P](#7-接触零空间投影-p)
- [8. 摩擦回归器 B_v / B_c](#8-摩擦回归器-b_v--b_c)
- [9. 标称参数 φ_nom](#9-标称参数-φ_nom)
- [10. 包围椭球](#10-包围椭球)
- [11. 物理一致性检查](#11-物理一致性检查)
- [12. 最终优化问题是怎么拼出来的](#12-最终优化问题是怎么拼出来的)
- [13. 已验证的问题清单](#13-已验证的问题清单)
- [14. 代码索引表](#14-代码索引表)

---

## 1. 全局图景：这个文件在辨识管线里的位置

整个系统辨识要解的是这个优化问题：

$$
\min_{\varphi,\ b_v,\ b_c} \quad \frac{1}{2N}\sum_{k=1}^{N}\big\| \underbrace{P_k Y_k}_{\text{本文件产出}} \varphi + \underbrace{P_k B_{v,k}}_{\text{本文件产出}} b_v + \underbrace{P_k B_{c,k}}_{\text{本文件产出}} b_c - \underbrace{P_k S^\top \tau_k}_{\text{本文件产出}} \big\|^2 \;+\; \lambda\, \mathcal{R}(\varphi)
$$

$$
\text{s.t.}\quad J(\varphi_i) \succ 0,\quad C(\varphi_i)\succeq 0,\quad \mathrm{tr}\big(J(\varphi_i)Q_i\big)\ge 0,\quad \textstyle\sum_i m_i = m_{\text{tot}}
$$

`rigid_body_dynamics.py` **只负责把测量数据 $(q,\dot q,\ddot q,\tau,\text{contact})$ 变成上面那些矩阵**，它不做优化。分工是：

| 谁 | 干什么 |
|---|---|
| `rigid_body_dynamics.py`（本文件） | 造 $Y$、$P$、$B_v$、$B_c$、$S$、$\varphi_{\text{nom}}$、包围椭球 $Q_i$ |
| `lmi_solver.py` | 把上面这些拼成 SDP，加 LMI 约束，调 CVXPY |
| `nls_solver.py` | 把上面这些拼成无约束 NLS，用 log-Cholesky 参数化 |
| `quadrupd_dynamics.py` | 实现四足特有的接触模型（点接触、3 维力） |

所以**读懂这个文件 = 读懂"数据是怎么变成线性方程组的"**，这是整个辨识的地基。

一个容易困惑的点先说清楚：

> ⚠️ **这个文件里的经典回归器有两套实现，但 demo 只用其中一套。**
> - `_compute_regressor_matrix()`（280–350 行）是作者手写的完整实现
> - `get_regressor_matrix()`（656 行）直接调 `pin.computeJointTorqueRegressor`
>
> `demo/run_identification.py` 用的是**后者**（Pinocchio 内置）。前者是等价的教学/参考实现——我验证过两者数值完全一致（`max|Y_own − Y_pin| = 4.1e-14` ✅）。所以想理解数学就读 `_compute_regressor_matrix`，想知道实际跑的是什么就记住是 Pinocchio 的内置函数。

---

## 2. 记号与维度

以 Spot（浮动基四足）为例，`__init__`（11–88 行）建立的维度：

| 符号 | 代码 | Spot 的值 | 含义 |
|---|---|---|---|
| $n_q$ | `self.nq` | 19 | 位形维度 = 3(位置) + 4(四元数) + 12(关节角) |
| $n_v$ | `self.nv` | 18 | 速度维度 = 3 + 3 + 12（**注意 $n_q \ne n_v$**，因为四元数是 4 维但角速度是 3 维） |
| $n_b$ | `self.num_links` | 13 | 连杆数 = `njoints − 1`（universe 不算） |
| — | `self.base_dof` | 6 | 浮动基自由度 |
| — | `self.joints_dof` | 12 | 驱动关节数 |
| — | `self.phi_dim` | 10 | 每个连杆的惯性参数个数 |

所以待辨识的惯性参数向量维度是 $10 \times 13 = 130$。

**Pinocchio 的关节编号**（`rmodel.names`，已实测）：

```
[0] universe        (不算连杆)
[1] root_joint      <- free-flyer, 对应 base_link
[2] front_left_hip_x    [3] front_left_hip_y    [4] front_left_knee
[5] front_right_hip_x   [6] front_right_hip_y   [7] front_right_knee
[8] rear_left_hip_x     [9] rear_left_hip_y    [10] rear_left_knee
[11] rear_right_hip_x  [12] rear_right_hip_y   [13] rear_right_knee
```

连杆 $i$（关节 id $i$）的参数占 $\varphi$ 的第 $10(i{-}1)$ 到 $10i$ 列。

### 2.1 两套向量顺序约定（**最容易搞混的地方**）

这个代码库同时用了两套 6 维空间向量的排列顺序，读代码时必须时刻清楚当前在哪一套里：

| | 运动向量 (motion) | 力向量 (force) |
|---|---|---|
| **本代码库约定** | $[\boldsymbol\omega;\ \mathbf v]$ 角在上 | $[\mathbf n;\ \mathbf f]$ 力矩在上 |
| **Pinocchio 内部** | $[\mathbf v;\ \boldsymbol\omega]$ 线在上 | $[\mathbf f;\ \mathbf n]$ 力在上 |

代码用一个置换矩阵在两套之间换算（74–77 行）：

$$
\Sigma = \begin{bmatrix} 0_{3\times3} & I_3 \\ I_3 & 0_{3\times3}\end{bmatrix},
\qquad \Sigma = \Sigma^\top = \Sigma^{-1}
$$

```python
self._force_swap = np.block([
    [np.zeros((3,3)), np.eye(3)],
    [np.eye(3),       np.zeros((3,3))]
])
```

它出现在两处（333 行、486–487 行），形式都是 **"夹心"**：

$$
X^{*}\big|_{[\mathbf n;\mathbf f]} \;=\; \Sigma \cdot X^{*}\big|_{[\mathbf f;\mathbf n]} \cdot \Sigma
$$

因为 `toDualActionMatrix()` 返回的是 Pinocchio 约定 $[\mathbf f;\mathbf n]$ 下的力变换矩阵，要作用在本代码库 $[\mathbf n;\mathbf f]$ 排列的量上，就得先换过去、变换、再换回来。

### 2.2 选择矩阵 $S$

`__init__` 33–41 行：

$$
S = \begin{bmatrix} 0_{12\times 6} & I_{12}\end{bmatrix} \in \mathbb{R}^{12\times 18},
\qquad
S^\top \tau_j = \begin{bmatrix}0_6 \\ \tau_j\end{bmatrix}\in\mathbb{R}^{18}
$$

物理含义：**浮动基是欠驱动的**——12 个电机只能直接驱动 12 个关节，base 的 6 个自由度上没有执行器。$S^\top$ 把 12 维的电机力矩"抬"成 18 维广义力，前 6 个分量强制为 0。

对固定基座机械臂，`floating_base=False` 时 $S = I$，退化成平凡情形。

### 2.3 运动子空间 $\mathbf{S}_i$

`_init_motion_subspace_dict`（101–128 行）。定义：关节 $i$ 的空间速度贡献是 $\mathbf v_i = \mathbf v_{\text{parent}} + \mathbf S_i \dot q_i$。

在本代码库的 $[\boldsymbol\omega;\mathbf v]$ 约定下：

$$
\mathbf S_{\text{RX}} = \begin{bmatrix}1&0&0&0&0&0\end{bmatrix}^\top,\quad
\mathbf S_{\text{RY}} = \begin{bmatrix}0&1&0&0&0&0\end{bmatrix}^\top,\quad
\mathbf S_{\text{PX}} = \begin{bmatrix}0&0&0&1&0&0\end{bmatrix}^\top
$$

（转动关节激发角速度分量，平动关节激发线速度分量。）

浮动基比较特殊（108–113 行）：

$$
\mathbf S_1 = \Sigma = \begin{bmatrix}0&I_3\\I_3&0\end{bmatrix}\in\mathbb{R}^{6\times6}
$$

原因：Pinocchio 的 $\dot q$ 中 free-flyer 那段是 $[\mathbf v;\boldsymbol\omega]$ 排列，而本代码库的空间速度是 $[\boldsymbol\omega;\mathbf v]$ 排列，所以 $\mathbf S_1$ 就是那个置换矩阵：

$$
\mathbf v_1 = \mathbf S_1 \dot q_{\text{base}} = \Sigma \begin{bmatrix}\mathbf v\\ \boldsymbol\omega\end{bmatrix} = \begin{bmatrix}\boldsymbol\omega\\ \mathbf v\end{bmatrix} \quad\checkmark
$$

反过来做投影时 $\mathbf S_1^\top [\mathbf n;\mathbf f] = [\mathbf f;\mathbf n]$，正好还原成 Pinocchio 约定的广义力顺序。**这个置换是自洽的，不是 bug。**

---

## 3. 惯性参数向量 φ

### 3.1 定义

单个刚体的 10 个惯性参数（`__init__` 62–63 行的注释）：

$$
\varphi_i = \big[\,m,\; h_x,\, h_y,\, h_z,\; I_{xx},\, I_{xy},\, I_{yy},\, I_{xz},\, I_{yz},\, I_{zz}\,\big]^\top \in \mathbb{R}^{10}
$$

其中：
- $m$：连杆质量
- $\mathbf h = m\mathbf c \in \mathbb R^3$：**一阶质量矩**（不是质心！是质心 × 质量），$\mathbf c$ 是质心位置
- $\bar I$：**关于关节坐标系原点**的转动惯量（不是关于质心的！）

$$
\bar I = \begin{bmatrix} I_{xx} & I_{xy} & I_{xz} \\ I_{xy} & I_{yy} & I_{yz} \\ I_{xz} & I_{yz} & I_{zz}\end{bmatrix}
$$

### 3.2 为什么参数要这样选

这是整个辨识方法的**关键设计**：动力学方程对 $(m, \mathbf h, \bar I)$ 是**线性**的，但对 $(m, \mathbf c, \bar I_C)$ 是**非线性**的（因为平行轴定理里有 $m\mathbf c\mathbf c^\top$ 这种乘积项）。用 $\mathbf h = m\mathbf c$ 和关节原点惯量代替质心量，就把动力学变成了 $\tau = Y(q,\dot q,\ddot q)\varphi$ 的线性形式——这才能用最小二乘。

代价是：$\varphi$ 的物理可行域变成了一个非平凡的凸锥（这正是两篇论文要解决的问题，见 [§11](#11-物理一致性检查)）。

### 3.3 ⚠️ 惯量分量的排列顺序（踩坑高发区）

注意第 3、4 个惯量分量是 **`Ixy, Iyy, Ixz`** 而不是直觉上的 `Ixy, Ixz, Iyy`。这是 Pinocchio 的约定，来自**按列展开下三角**：

$$
\begin{bmatrix} I_{xx} & & \\ I_{xy} & I_{yy} & \\ I_{xz} & I_{yz} & I_{zz}\end{bmatrix}
\;\xrightarrow{\text{逐列读}}\;
[\,I_{xx},\, I_{xy},\, I_{yy},\, I_{xz},\, I_{yz},\, I_{zz}\,]
$$

文件里有 3 处解包这个向量，**其中 2 处顺序写错了**，详见 [§13](#13-已验证的问题清单) 的 Bug 5 和 Bug 6。

### 3.4 全局参数向量

$$
\varphi = \begin{bmatrix}\varphi_1 \\ \varphi_2 \\ \vdots \\ \varphi_{13}\end{bmatrix} \in \mathbb{R}^{130}
$$

---

## 4. 三个基础算子

### 4.1 反对称矩阵 $S(\cdot)$

`pin.skew`，标准定义：$S(\mathbf x)\mathbf y = \mathbf x \times \mathbf y$

$$
S(\mathbf x) = \begin{bmatrix} 0 & -z & y \\ z & 0 & -x \\ -y & x & 0\end{bmatrix},\qquad S(\mathbf x)^\top = -S(\mathbf x)
$$

### 4.2 bracket 算子 $A(\cdot)$

`_braket_operator`（242–249 行）。这个算子的作用是**把"惯量矩阵乘向量"改写成"矩阵乘惯量参数"**，是线性化的关键一步：

$$
\bar I\, \boldsymbol\omega \;=\; A(\boldsymbol\omega) \cdot \mathrm{vech}(\bar I)
$$

其中 $\mathrm{vech}(\bar I) = [I_{xx}, I_{xy}, I_{yy}, I_{xz}, I_{yz}, I_{zz}]^\top$，而

$$
A(\boldsymbol\omega) = \begin{bmatrix}
\omega_x & \omega_y & 0 & \omega_z & 0 & 0\\
0 & \omega_x & \omega_y & 0 & \omega_z & 0\\
0 & 0 & 0 & \omega_x & \omega_y & \omega_z
\end{bmatrix} \in \mathbb{R}^{3\times 6}
$$

验证第一行：$A(\boldsymbol\omega)_{1,:}\cdot\mathrm{vech}(\bar I) = \omega_x I_{xx} + \omega_y I_{xy} + \omega_z I_{xz} = (\bar I\boldsymbol\omega)_x$ ✓

> **这里就能看出 §3.3 的列顺序为什么重要**：$A$ 矩阵里 $\omega_y$ 出现在第 2 列、$\omega_z$ 出现在第 4 列，正是因为 $\mathrm{vech}$ 的第 2、4 个元素是 $I_{xy}, I_{xz}$。如果参数顺序换了，$A$ 也得跟着换。

### 4.3 空间叉乘算子 $\times$ 和 $\times^*$

`_crm` / `_crf`（353–374 行）。在 $[\boldsymbol\omega;\mathbf v]$ 约定下：

**运动叉乘**（motion × motion）：

$$
\mathbf v\times \;=\; \begin{bmatrix} S(\boldsymbol\omega) & 0 \\ S(\mathbf v) & S(\boldsymbol\omega)\end{bmatrix}
$$

**力叉乘**（motion ×* force，作用在 $[\mathbf n;\mathbf f]$ 上）：

$$
\mathbf v\times^* \;=\; -(\mathbf v\times)^\top \;=\; \begin{bmatrix} S(\boldsymbol\omega) & S(\mathbf v) \\ 0 & S(\boldsymbol\omega)\end{bmatrix}
$$

（Featherstone 的对偶关系 $\times^* = -(\times)^\top$，代码 374 行就是这么写的。）

验证：$\mathbf v\times^*\begin{bmatrix}\mathbf n\\\mathbf f\end{bmatrix} = \begin{bmatrix}\boldsymbol\omega\times\mathbf n + \mathbf v\times\mathbf f\\ \boldsymbol\omega\times\mathbf f\end{bmatrix}$ ✓（实测精确，见 §6.2）

---

## 5. 经典回归器 Y（核心）

目标：把 Newton-Euler 方程写成 $\tau = Y(q,\dot q,\ddot q)\,\varphi$。

### 5.1 单刚体回归器 $Y_i$ —— `_compute_Y_i`（260–278 行）

#### 第一步：空间加速度 → 经典加速度（267 行，最难理解的一行）

```python
ddp = np.asarray(a_i.linear).reshape(3) + np.cross(omega, vlin)
```

Pinocchio 的 `rdata.a[i]` 是**空间加速度**（spatial acceleration），它和我们熟悉的**经典加速度**（就是质点加速度 $\ddot{\mathbf p}$ 在机体系的表示）差一项：

$$
\mathbf a^{\text{spatial}}_{\text{lin}} = R_i^\top \ddot{\mathbf p}_i - \boldsymbol\omega_i \times (R_i^\top\dot{\mathbf p}_i) = \ddot{\mathbf p}^{(i)}_i - \boldsymbol\omega_i\times\mathbf v_i
$$

移项就得到代码那一行：

$$
\boxed{\ \ddot{\mathbf p}^{(i)}_i = \mathbf a^{\text{spatial}}_{\text{lin}} + \boldsymbol\omega_i\times\mathbf v_i\ }
$$

> **为什么会有这个差别？** 空间向量描述的是"整个刚体运动场"，它的线性部分是**刚体上瞬时与原点重合的那个点**的加速度；而经典加速度跟踪的是**固连在刚体上的那个物质点**。两者相差的正是坐标系旋转带来的 $\boldsymbol\omega\times\mathbf v$ 项。Featherstone 的书第 2 章专门讲这个。

#### 第二步：把重力吸收进加速度（268–269 行）

```python
g_local = R_i.T @ self.g
a_lin   = ddp - g_local
```

$$
\tilde{\mathbf a}_i = \ddot{\mathbf p}^{(i)}_i - R_i^\top \mathbf g,\qquad \mathbf g = [0,0,-9.81]^\top
$$

这是 **d'Alembert 技巧**：不把重力当外力单独处理，而是让整个系统"额外向上加速 $g$"。这样重力项自动出现在同一个回归器里，不需要单独的重力回归器。

#### 第三步：Newton-Euler 方程（273–277 行）

作用在连杆 $i$ 上、关于关节坐标系原点的合力和合力矩：

$$
\begin{aligned}
\mathbf f_i &= m\,\tilde{\mathbf a}_i + \boldsymbol\alpha\times\mathbf h + \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf h)\\
&= m\,\tilde{\mathbf a}_i + \big[S(\boldsymbol\alpha) + S(\boldsymbol\omega)^2\big]\mathbf h\\[1.5ex]
\mathbf n_i &= \bar I\boldsymbol\alpha + \boldsymbol\omega\times(\bar I\boldsymbol\omega) + \mathbf h\times\tilde{\mathbf a}_i\\
&= \big[A(\boldsymbol\alpha) + S(\boldsymbol\omega)A(\boldsymbol\omega)\big]\mathrm{vech}(\bar I) - S(\tilde{\mathbf a}_i)\,\mathbf h
\end{aligned}
$$

最后一步用了 $\mathbf h\times\tilde{\mathbf a} = S(\mathbf h)\tilde{\mathbf a} = -S(\tilde{\mathbf a})\mathbf h$（叉乘反交换律）。

于是**每一项都变成了"矩阵 × 参数"**，可以整理成：

$$
\boxed{
\begin{bmatrix}\mathbf n_i\\ \mathbf f_i\end{bmatrix}
= \underbrace{\begin{bmatrix}
\mathbf 0_{3\times1} & -S(\tilde{\mathbf a}_i) & A(\boldsymbol\alpha)+S(\boldsymbol\omega)A(\boldsymbol\omega)\\[0.5ex]
\tilde{\mathbf a}_i & S(\boldsymbol\alpha)+S(\boldsymbol\omega)^2 & \mathbf 0_{3\times6}
\end{bmatrix}}_{Y_i\ \in\ \mathbb{R}^{6\times10}}
\underbrace{\begin{bmatrix}m\\ \mathbf h\\ \mathrm{vech}(\bar I)\end{bmatrix}}_{\varphi_i}
}
$$

逐块对应代码：

| 代码行 | 矩阵块 | 乘的参数 |
|---|---|---|
| `Y_i[3:6, 0] = a_lin` | $\tilde{\mathbf a}_i$ | $m$ |
| `Y_i[0:3, 1:4] = pin.skew(-a_lin)` | $-S(\tilde{\mathbf a}_i)$ | $\mathbf h$ |
| `Y_i[3:6, 1:4] = pin.skew(alpha) + pin.skew(omega) @ pin.skew(omega)` | $S(\boldsymbol\alpha)+S(\boldsymbol\omega)^2$ | $\mathbf h$ |
| `Y_i[0:3, 4:10] = braket(alpha) + pin.skew(omega) @ braket(omega)` | $A(\boldsymbol\alpha)+S(\boldsymbol\omega)A(\boldsymbol\omega)$ | $\mathrm{vech}(\bar I)$ |
| （未赋值，保持 0） | $\mathbf 0_{3\times1}$ | $m$ 对力矩无直接贡献 |

> 最后一格值得留意：**质量不直接产生力矩**，它只通过一阶质量矩 $\mathbf h$ 间接影响力矩。这就是为什么 $Y_i$ 左上角是零块。

### 5.2 树形组装 —— `_compute_regressor_matrix`（280–350 行）

单个刚体的力算出来后，要变成关节力矩。物理原理：

> 关节 $j$ 承受的力矩 = 它**整个子树**所有连杆的惯性力，变换到关节 $j$ 的坐标系后，投影到关节 $j$ 的运动方向上。

$$
\tau_j = \mathbf S_j^\top \sum_{i\,\in\,\mathrm{subtree}(j)} {}^{j}X_i^{*}\ \mathbf f_i
= \mathbf S_j^\top \sum_{i\,\in\,\mathrm{subtree}(j)} {}^{j}X_i^{*}\, Y_i\, \varphi_i
$$

所以全局回归器的第 $(j, i)$ 个块（第 $j$ 行、连杆 $i$ 对应的 10 列）是：

$$
\boxed{\ Y\big[\mathrm{row}(j),\ 10(i{-}1):10i\big] = \mathbf S_j^\top\ {}^{j}X_i^{*}\ Y_i \quad \text{当 } j \in \{i\}\cup\mathrm{ancestors}(i),\ \text{否则为 }0\ }
$$

代码把这个求和**反过来**实现：不是"对每个关节遍历子树"，而是"对每个连杆 $i$，把它的 $Y_i$ 沿运动树向上爬，在每个祖先处投影一次"（321–349 行的 `while parent_id != 0` 循环）。两种写法等价，后者只需要 `parents` 数组，不需要构建子树列表。

爬升一层的变换（327–333 行）：

```python
X_p_c = self.rdata.oMi[parent_id].inverse() * self.rdata.oMi[cur]   # ^p X_c
X_p_c_star = X_p_c.toDualActionMatrix()
Y_up = self._force_swap @ (X_p_c_star @ (self._force_swap @ Y_up))
```

$$
Y^{\text{up}} \leftarrow \Sigma\, \big({}^{p}X_c^{*}\big)_{[\mathbf f;\mathbf n]}\, \Sigma\, Y^{\text{up}}
$$

那两个 $\Sigma$ 就是 §2.1 说的"夹心"。

**行索引映射**（317 行）：

$$
\mathrm{row}(j) = \begin{cases}
0..5 & j = 1 \text{ (free-flyer 占 6 行)}\\
6 + (j-2) & j \ge 2 \text{ (转动关节从 id=2 开始)}
\end{cases}
$$

### 5.3 最终结果

$$
\boxed{\ \tau_{\text{RNEA}} = Y(q,\dot q,\ddot q)\ \varphi,\qquad Y\in\mathbb{R}^{18\times130}\ }
$$

✅ **实测验证**（`_compute_regressor_matrix` vs Pinocchio vs RNEA）：
```
max|Y_own - Y_pin|      = 4.09e-14
max|Y_own @ phi - rnea| = 5.33e-14
max|Y_pin @ phi - rnea| = 2.84e-14
```
手写实现和 Pinocchio 内置完全等价，两者乘上标称参数都精确复现 RNEA。**§5 的所有公式推导都被这个测试确认。**

---

## 6. 动量回归器 W₁ / W₂

这是文件里的第二套回归器（352–514 行，对应 git 提交 `add momentum regressor`）。

**动机**：经典回归器需要 $\ddot q$，而关节加速度通常是对编码器信号做**二阶数值微分**得到的，噪声极大（本仓库 Spot 数据里 $\ddot q$ 幅值到 ±891，而 $\dot q$ 只有 ±10）。动量法的思路是改用只含 $\dot q$ 的量，把微分转移到积分上。

### 6.1 局部动量回归器 —— `_Y_momentum_local`（376–397 行）

空间动量 $\mathbf h_i = \mathcal I_i \mathbf v_i$，其中 $\mathcal I_i$ 是 6×6 空间惯量：

$$
\mathcal I = \begin{bmatrix}\bar I & S(\mathbf h)\\ S(\mathbf h)^\top & m I_3\end{bmatrix}
\quad\Longrightarrow\quad
\begin{bmatrix}\mathbf n\\ \mathbf f\end{bmatrix}
= \begin{bmatrix}\bar I\boldsymbol\omega + \mathbf h\times\mathbf v\\ m\mathbf v + \boldsymbol\omega\times\mathbf h\end{bmatrix}
$$

线性化（同样用 $\mathbf h\times\mathbf v = -S(\mathbf v)\mathbf h$）：

$$
\boxed{
Y^{(m)}(\mathbf v) = \begin{bmatrix}
\mathbf 0_{3\times1} & -S(\mathbf v) & A(\boldsymbol\omega)\\
\mathbf v & S(\boldsymbol\omega) & \mathbf 0_{3\times6}
\end{bmatrix},\qquad \mathcal I\mathbf v = Y^{(m)}(\mathbf v)\,\varphi
}
$$

✅ 实测：`max|Y_m(v)@phi − I·v| = 2.2e-16`（单刚体，机器精度）

> 注意 $Y^{(m)}$ 的结构和 $Y_i$ 非常像，只是把 $\tilde{\mathbf a}\to\mathbf v$、$A(\boldsymbol\alpha)+S(\boldsymbol\omega)A(\boldsymbol\omega)\to A(\boldsymbol\omega)$、$S(\boldsymbol\alpha)+S(\boldsymbol\omega)^2\to S(\boldsymbol\omega)$。这不是巧合——动量是速度的一次型，力是加速度的一次型加上速度的二次型。

### 6.2 动量变化率回归器 —— `_Y_momentum_rate_local`（399–425 行）

数学形式（Featherstone 的刚体动量方程）：

$$
\dot{\mathbf h}_i = \mathcal I_i\,\mathbf a_i + \mathbf v_i\times^*(\mathcal I_i\mathbf v_i)
$$

线性化后：

$$
\boxed{\ Y^{(\dot m)}(\mathbf v,\mathbf a) = Y^{(m)}(\tilde{\mathbf a}) + (\mathbf v\times^*)\,Y^{(m)}(\mathbf v)\ }
$$

其中 $\tilde{\mathbf a}$ 是减去局部重力后的有效加速度（和 §5.1 第二步同一个技巧）。

✅ 两个组成部分单独实测都精确：
```
max|Y_m(a) @ phi − I·a|                 = 1.8e-15
max|crf(v) Y_m(v) @ phi − v ×* (I v)|   = 6.1e-16
```

⚠️ **但组合起来是错的**：
```
max|Y_mdot(v,a) @ phi − (I·a + v ×* I·v)| = 15.55      <-- 不是数值误差
```

**根因在 418 行**：

```python
a_eff = pin.Motion(a_ang, a_lin_eff)      # ← 参数顺序反了
```

Pinocchio 的构造函数签名是 **`Motion(linear, angular)`**（我实测确认：`pin.Motion([1,2,3],[40,50,60]).linear == [1,2,3]`）。代码传的是 `(angular, linear)`，导致构造出的 `a_eff` 把角加速度和线加速度**互换**了。

**修复**：

```python
a_eff = pin.Motion(a_lin_eff, a_ang)      # 正确：(linear, angular)
```

### 6.3 树形递归 —— `compute_W1_W2_momentum_recursive`（436–514 行）

结构和 §5.2 一样，只是改成显式的**后序遍历累加子树**（463–490 行）：

$$
H_i = Y^{(m)}(\mathbf v_i)\big|_{\text{第 }i\text{ 块}} + \sum_{c\,\in\,\mathrm{children}(i)} {}^{i}X_c^{*}\,H_c
$$
$$
D_i = Y^{(\dot m)}(\mathbf v_i,\mathbf a_i)\big|_{\text{第 }i\text{ 块}} + \sum_{c\,\in\,\mathrm{children}(i)} {}^{i}X_c^{*}\,D_c
$$

再投影到广义坐标（496–512 行）：

$$
W_2[\mathrm{row}(i),:] = \mathbf S_i^\top H_i, \qquad W_1[\mathrm{row}(i),:] = \mathbf S_i^\top D_i
$$

**$W_2$ 的含义**（docstring 说的，实测正确）：

$$
\boxed{\ \mathbf p = M(q)\,\dot q = W_2(q,\dot q)\,\varphi\ }
$$

✅ 实测：`max|W2 @ phi − M(q) @ dq| = 2.84e-14`（$M$ 用 `pin.crba` 算）

**$W_1$ 的含义**（⚠️ docstring 说错了）：

docstring 第 442 行声称 $\dot{\mathbf p} = \tau + W_1\varphi$。实测（修正 §6.2 的 Motion bug 之后）：

```
max|W1 @ phi − rnea(q, dq, 0)|  = 5.68e-14     ← 实际是这个
max|W1 @ phi − (C^T dq − g)|    = 480.6        ← docstring 声称的，不成立
```

所以 $W_1$ 的真实含义是 **drift 回归器**：

$$
\boxed{\ W_1(q,\dot q)\,\varphi = C(q,\dot q)\dot q + g(q) = \text{RNEA}(q,\dot q,\ddot q{=}0)\ }
$$

而正确的动量方程应该是（由 $M\ddot q + C\dot q + g = \tau$ 和 $\dot M = C + C^\top$ 推出）：

$$
\dot{\mathbf p} = \tau + C^\top\dot q - g
$$

两者的关系是 $C^\top\dot q - g = \dot M\dot q - W_1\varphi$。**注意 $W_1\varphi = C\dot q + g$ 和 $C^\top\dot q - g$ 完全不是一回事**（$C$ 不对称，$g$ 符号相反）。

> **实用结论**：$W_1$ 目前等价于 $Y(q,\dot q,\ddot q{=}0)$，也就是经典回归器在零加速度处的取值——它**没有**提供动量法应有的"免 $\ddot q$"好处。要真正用上动量法，需要按 $\dot{\mathbf p} = \tau + (C^\top\dot q - g)$ 重新定义 $W_1$，或者改用积分形式 $\mathbf p(t_2)-\mathbf p(t_1) = \int(\cdots)dt$。
>
> **好消息是这不影响当前结果**：`demo/run_identification.py` 完全没有调用 `compute_W1_W2_momentum_recursive`，主辨识流程走的是 §5 的经典回归器。这套动量代码目前是"写了但没接上"的状态。

---

## 7. 接触零空间投影 P

`get_null_space_proj`（659–663 行）/ `compute_null_space_proj`（577–581 行）——两个函数体完全相同，重复了。

### 7.1 问题背景

带接触的浮动基动力学：

$$
M(q)\ddot q + C(q,\dot q)\dot q + g(q) = S^\top\tau_j + J_c^\top\boldsymbol\lambda
$$

写成回归器形式：

$$
Y(q,\dot q,\ddot q)\,\varphi = S^\top\tau_j + J_c^\top\boldsymbol\lambda
$$

**难点**：接触力 $\boldsymbol\lambda$ 通常测不到（除非装足底力传感器）。如果把 $\boldsymbol\lambda$ 也当未知量，参数量会暴增（每帧 3×4=12 个未知数 × 10000 帧）。

### 7.2 解法

定义投影矩阵：

$$
\boxed{\ P = I_{n_v} - J_c^{+}J_c\ }
$$

（`pinv` 是 Moore-Penrose 伪逆，代码 662 行。）

关键性质：**$P$ 把 $J_c^\top$ 的像空间打成零**

$$
P\,J_c^\top = J_c^\top - J_c^\top(J_cJ_c^\top)^{-1}J_cJ_c^\top = J_c^\top - J_c^\top = 0
$$

于是左乘 $P$，接触力项**代数地消失**：

$$
\boxed{\ P\,Y\,\varphi = P\,S^\top\tau_j \quad(\text{接触力被消掉，无需测量})\ }
$$

这就是 `demo/run_identification.py:52-55` 的两行：

```python
Y.append(P @ y)
Tau.append(P @ quad_dyn.S.T @ torque[:, i])
```

✅ 实测（3 只脚着地，$J_c\in\mathbb R^{9\times18}$，rank 9）：
```
max|P @ Jc^T|  = 1.19e-15      ← 接触力确实被完全消除
max|P @ P - P| = 2.84e-15      ← 幂等，是投影
max|P - P^T|   = 2.88e-15      ← 对称，是正交投影
rank(P) = 10 = 18 - 8          ← 见下方说明
```

> **代价**：每帧的有效方程数从 $n_v = 18$ 降到 $\mathrm{rank}(P) = n_v - \mathrm{rank}(J_c)$。上面 3 脚着地时只剩 10 个方程（注：$J_c$ 数值秩为 9 但 $P$ 的秩是 10，说明该位形下 $J_c$ 有一个方向接近退化）。**四脚全着地时 $\mathrm{rank}(J_c)=12$，18 个方程只剩 6 个**——这就是为什么数据集必须包含摆动腿、行走这类接触少的动作，否则信息量严重不足。

---

## 8. 摩擦回归器 B_v / B_c

`get_friction_regressors`（677–681 行）。摩擦模型（Coulomb + 粘性）：

$$
\tau_{\text{fric}} = S^\top\Big(\mathrm{diag}(b_v)\,\dot q_j + \mathrm{diag}(b_c)\,\mathrm{sign}(\dot q_j)\Big)
$$

要辨识 $b_v, b_c\in\mathbb R^{12}$，就得把它们提成待求向量。利用 $\mathrm{diag}(\mathbf x)\mathbf y = \mathrm{diag}(\mathbf y)\mathbf x$（逐元素乘积可交换）：

$$
\boxed{\ B_v = S^\top\mathrm{diag}(\dot q_j)\in\mathbb R^{18\times12},\qquad B_c = S^\top\mathrm{diag}\big(\mathrm{sign}(\dot q_j)\big)\in\mathbb R^{18\times12}\ }
$$

使得 $B_v b_v + B_c b_c = \tau_{\text{fric}}$。

✅ 实测：`max|Bv @ bv − S^T(bv ⊙ dq_j)| = 0.0`（精确）

完整的辨识方程因此是：

$$
\boxed{\ P\big[\,Y\ \ B_v\ \ B_c\,\big]\begin{bmatrix}\varphi\\ b_v\\ b_c\end{bmatrix} = P\,S^\top\tau_{\text{meas}}\ }
$$

这正是 `lmi_solver.py:255-256` 拼 `A = np.hstack([Y, B_v, B_c])` 的由来，也对应 LMI 论文的 eq. (24)：$\tau - B\nu - B_c\,\mathrm{sign}(\nu) = Y\pi$。

---

## 9. 标称参数 φ_nom

文件里有**两套**计算标称参数的实现，`__init__` 第 85 行调用的是第一套。

### 9.1 `_compute_phi_nom_pin`（130–134 行）— 实际使用

```python
self.phi_nom[10*(jid-1):10*jid] = self.rmodel.inertias[jid].toDynamicParameters()
```

直接问 Pinocchio 要，一行搞定。返回顺序就是 §3.1 的 $[m,\mathbf h,\mathrm{vech}(\bar I)]$。

### 9.2 `_compute_phi_nom_urdf`（158–183 行）— 备用/参考实现

手工从 URDF 读，再做坐标变换。数学上做了两件事：

**(a) 把惯量从 URDF 的 inertial frame 旋转到 link frame**（174–175 行）：

$$
\bar I^{\text{link}}_C = R(\text{rpy})\ \bar I^{\text{urdf}}_C\ R(\text{rpy})^\top
$$

**(b) 平行轴定理：从质心移到关节原点**（176 行）：

$$
\boxed{\ \bar I = \bar I_C + m\,S(\mathbf c)S(\mathbf c)^\top\ }
$$

展开后是熟悉的形式（因为 $S(\mathbf c)S(\mathbf c)^\top = -S(\mathbf c)^2 = (\mathbf c^\top\mathbf c)I_3 - \mathbf c\mathbf c^\top$）：

$$
\bar I = \bar I_C + m\big[(\mathbf c^\top\mathbf c)I_3 - \mathbf c\mathbf c^\top\big]
$$

✅ 实测两套实现一致：`max|phi_pin − phi_urdf| = 2.0e-06`（残差来自 URDF 文件里惯量数值本身的有效位数，不是公式差异）

> $\varphi_{\text{nom}}$ 在辨识里有两个角色：① 正则项的先验中心 $\hat\varphi$；② NLS 求解器的初值 $\theta_0 = f^{-1}(\varphi_{\text{nom}})$。所以 URDF 的惯性参数写得离谱的话，两个 solver 都会受影响。

---

## 10. 包围椭球

`_compute_bounding_ellipsoids`（185–218 行）。为 LMI 的密度可实现性约束准备几何先验。

对每个连杆，从 URDF 的 visual geometry 提取一个椭球 $\{$半轴 $\mathbf r$，中心 $\mathbf x_s\}$：

| URDF geometry | 半轴 $\mathbf r$ | 代码行 |
|---|---|---|
| Box(size) | $\mathbf{size}/2$ | 198–199 |
| Cylinder(r, l) | $[r, r, l/2]$ | 202–204 |
| Sphere(r) | $[r,r,r]$ | 207–208 |
| Mesh | AABB extents / 2 | 211–213 |

椭球定义：

$$
\mathcal S = \{\mathbf x : (\mathbf x - \mathbf x_s)^\top Q_s^{-1}(\mathbf x-\mathbf x_s)\le 1\},\qquad Q_s = \mathrm{diag}(r_x^2, r_y^2, r_z^2)
$$

> ⚠️ **几何上偏紧**：对 mesh 取轴对齐包围盒（AABB）半边长作为椭球半轴，得到的椭球是**内接**于包围盒的，并不包含连杆的全部几何（要包含 AABB 需要半轴乘 $\sqrt3$）。这会让 $\mathrm{tr}(JQ)\ge0$ 约束比论文设定更紧，可能过度约束。是否是作者有意的保守先验，需要确认。

---

## 11. 物理一致性检查

`get_physical_consistency`（598–654 行）。这个函数**不参与求解**，只是个诊断工具，用来事后检查辨识出的 $\varphi$ 是否物理可行。它计算三个层次的判据：

### 11.1 三个层次

**层次 1：转动惯量正定**（612–616, 650 行）

$$
\bar I \succ 0
$$

最弱的条件。历史上很多工作只查这个，但它**不充分**。

**层次 2：半物理一致性**（619–623, 651 行）—— 6×6 空间惯量

$$
\mathcal I(\varphi) = \begin{bmatrix}\bar I & S(\mathbf h)\\ S(\mathbf h)^\top & mI_3\end{bmatrix}\succ 0
$$

对应 LMI 论文的 Theorem 1（Sousa & Cortesão）。保证质量矩阵 $M(q)\succ0$，但仍**不保证参数对应一个真实物体**。

**层次 3：完全物理一致性**（626–630, 652 行）—— 4×4 伪惯量

$$
\boxed{\ J(\varphi) = \begin{bmatrix}\Sigma & \mathbf h\\ \mathbf h^\top & m\end{bmatrix}\succ 0,\qquad \Sigma = \tfrac12\mathrm{tr}(\bar I)I_3 - \bar I\ }
$$

对应 LMI 论文的 **Theorem 3**。$J\succ0$ ⟺ 存在一个真实的非负密度场产生这组参数。

> **层次 2 和 3 的差距就是三角不等式**。我之前验证过一个具体例子：构造 $I_{xx} > I_{yy}+I_{zz}$（违反三角不等式）的参数，得到
> ```
> min eig(I_bar) = +0.051   ← 层次 1 通过
> min eig(J)     = -0.030   ← 层次 3 拒绝
> ```
> 这正是 Wensing 那篇论文的核心贡献：把"主惯量矩满足三角不等式"这个非凸条件，等价改写成 4×4 矩阵的正定性——一个 LMI。

**层次 4：椭球密度可实现性**（633–647 行）

$$
\mathrm{tr}\big(J(\varphi)\,Q\big)\ge 0
$$

对应 LMI 论文的 Theorem 4：不仅要是真实物体，还得**装得进包围椭球**。

### 11.2 ⚠️ 这个函数有两个 bug

**Bug A：`trace_JQ` 在循环内被反复清零**（634 行）

```python
for idx in range(self.num_links):
    ...
    if self.bounding_ellipsoids is not None:
        trace_JQ = np.zeros(self.num_links)   # ← 每次迭代重新分配！
        ...
        trace_JQ[idx] = np.trace(J @ Q_full)
```

每轮循环都把数组重置为全零，只写入当前 `idx`。**最终返回的数组只有最后一个元素非零。**

**Bug B：$Q$ 矩阵缺负号**（642 行）

正确推导：由 $1 - (\mathbf x-\mathbf x_s)^\top Q(\mathbf x-\mathbf x_s)\ge0$（$Q = Q_s^{-1}$）展开成齐次形式 $[\mathbf x;1]^\top Q_{\text{full}}[\mathbf x;1]\ge0$：

$$
Q_{\text{full}} = \begin{bmatrix} -Q & Q\mathbf x_s\\ (Q\mathbf x_s)^\top & 1 - \mathbf x_s^\top Q\mathbf x_s\end{bmatrix}
$$

`lmi_solver.py:63` 写的是 `Q_full[:3,:3] = -Q` ✓ 正确；
`rigid_body_dynamics.py:642` 写的是 `Q_full[:3,:3] = Q` ✗ **少了负号**。

✅ 实测两个 bug 的合并效果：

```
get_physical_consistency 返回的 trace_JQ:
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.1018]           ← 只有最后一个非零，且数值也是错的

按 lmi_solver 正确公式重算:
 [4.6079 0.4727 0.4627 0.0923 0.4713 0.46 0.0907 -0.1022 0.4584 0.0915 0.301 0.4578 0.0901]
```

注意正确结果里 **第 8 个连杆是 $-0.1022 < 0$**——说明 URDF 的标称参数本身就有一个连杆不满足椭球密度可实现性（大概率是 §10 提到的椭球取得偏紧导致的）。这个信息被 bug 完全掩盖了。

**修复**：把 `trace_JQ = np.zeros(...)` 移到循环外，并把 642 行改成 `Q_full[:3, :3] = -Q`。

---

## 12. 最终优化问题是怎么拼出来的

把前面所有部件组装起来，看完整的数据流：

```
        每一帧 k = 1..N
             │
   ┌─────────┴──────────┐
   │ update_fk(q,dq,ddq)│  ← forwardKinematics + updateFramePlacements + computeJointJacobians
   └─────────┬──────────┘
             │
     ┌───────┼────────┬──────────────┐
     ▼       ▼        ▼              ▼
   Y_k     B_v,k    B_c,k      P_k = I − Jc⁺Jc
  (18×130) (18×12)  (18×12)       (18×18)
     │       │        │              │
     └───────┴────────┴──────┬───────┘
                             ▼
                左乘 P_k，消去未知接触力 λ
                             │
                             ▼
        [P_k Y_k | P_k B_v,k | P_k B_c,k] · x = P_k Sᵀ τ_k
                             │
                     堆叠 N 帧（np.vstack）
                             ▼
                    A x = b,  A ∈ R^(18N × 154)
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
      lmi_solver (SDP)              nls_solver (log-Cholesky)
   min ½‖Ax−b‖² + λR(φ)          min ½‖A·x(θ,η)−b‖² + λR(φ(θ))
   s.t. J(φᵢ)≻0, C(φᵢ)⪰0,        x = [φ(θ); exp(η)]  无约束
        tr(JQ)≥0, Σmᵢ=m_tot
```

维度核对（Spot，N=10500）：$A \in \mathbb R^{189000\times154}$，其中 $154 = 130 + 12 + 12$。

> 这个尺寸正是 `lmi_solver.py` 里 `_compressed_ls_residual` 存在的原因：直接把 189000 行喂给 CVXPY 会建出同样高的二阶锥，免费求解器扛不住。所以先算 Gram 矩阵 $G = A^\top A$（只有 154×154），特征分解后丢掉零空间方向，得到等价的小问题。

---

## 13. 已验证的问题清单

按严重程度排列。所有结论都有数值实验支撑。

| # | 位置 | 问题 | 影响 | 修复 |
|---|---|---|---|---|
| **1** | `:418` | `pin.Motion(a_ang, a_lin_eff)` 参数顺序反了（Pinocchio 签名是 `Motion(linear, angular)`） | $W_1$ 全错（实测偏差 15.55 / 单刚体）。**当前 demo 未调用，不影响辨识结果** | 改成 `pin.Motion(a_lin_eff, a_ang)` |
| **2** | `:442` | docstring 声称 $\dot p = \tau + W_1\varphi$，实际（修 bug 1 后）$W_1\varphi = C\dot q + g$ | 概念误导；$W_1$ 目前等价于 $Y(q,\dot q,0)$，没有"免 $\ddot q$"的好处 | 改 docstring，或按动量法重新定义 $W_1$ |
| **3** | `:634` | `trace_JQ = np.zeros(...)` 写在循环内，每轮清零 | 诊断输出只有最后一个连杆非零 | 移到循环外 |
| **4** | `:642` | `Q_full[:3,:3] = Q` 缺负号（对比 `lmi_solver.py:63` 的 `-Q`） | `trace_JQ` 数值错误 | 改成 `-Q` |
| **5** | `:538` | 解包写成 `Ixx,Ixy,Ixz,Iyy,Iyz,Izz`，但 Pinocchio 顺序是 `Ixx,Ixy,Iyy,Ixz,Iyz,Izz` | `build_updated_urdf` 导出的 URDF 里 **$I_{yy}$ 和 $I_{xz}$ 互换**，导出模型是错的 | 交换第 3、4 个变量名 |
| **6** | `:745-746` | 打印标签 `I_xz` / `I_yy` 与实际取的 `inertia_prior[2]` / `[3]` 错位 | 结果表格里这两行标签是反的 | 交换两行标签 |
| **7** | `:709` | `rmse_total = mean(‖e‖²)` 被称作 RMSE，实际是 $\sum_j \mathrm{RMSE}_j^2$，量纲 Nm² | 报告数字被误解（实测 total=11.96 而真 RMSE=0.998） | 改成 `np.sqrt(np.mean(error**2))` 或改名为 `mse_total` |
| 8 | `:577` / `:659` | `compute_null_space_proj` 和 `get_null_space_proj` 函数体完全相同 | 无功能影响，冗余 | 删一个 |
| 9 | `:619` `:626` `:641` | 中间矩阵用 `dtype=np.float32` | 特征值判据精度降到 ~1e-7，边界情形可能误判 | 改 float64 |

**Bug 5 的实测证据**（连杆 #2）：

```
phi[14:20] = [0.0024, 0.0001, 0.0021, -0.0000, 0.0002, 0.0024]
                       ↑Ixy    ↑Iyy    ↑Ixz
build_updated_urdf 按错误顺序取到:  'I_xz' = 0.002057   'I_yy' = -8.6e-06
按 Pinocchio 正确顺序应该是:        Iyy   = 0.002057    Ixz   = -8.6e-06
```

两个值相差 **240 倍**，导出的 URDF 会严重失真。好消息是 `demo/run_identification.py` 目前没有调用 `build_updated_urdf`——但你一旦想把辨识结果写回 URDF 部署到真机，就会踩到。

---

## 14. 代码索引表

| 行号 | 函数 | 数学对象 | 本文小节 |
|---|---|---|---|
| 11–88 | `__init__` | 维度、$S$、$\Sigma$ | §2 |
| 90–99 | `_show_kinematic_tree` | （调试打印） | — |
| 101–128 | `_init_motion_subspace_dict` | $\mathbf S_i$ | §2.3 |
| 130–134 | `_compute_phi_nom_pin` | $\varphi_{\text{nom}}$（实际使用） | §9.1 |
| 136–156 | `_compute_inertial_params` | URDF 惯性读取 | §9.2 |
| 158–183 | `_compute_phi_nom_urdf` | 平行轴定理 | §9.2 |
| 185–218 | `_compute_bounding_ellipsoids` | $\mathcal S$, $Q_s$ | §10 |
| 220–234 | 抽象方法 | 接触模型接口 | §7 |
| 242–249 | `_braket_operator` | $A(\boldsymbol\omega)$ | §4.2 |
| 251–257 | `_compute_spatial_vel_acc` | $\mathbf v_i, \mathbf a_i$ | §5.1 |
| **260–278** | **`_compute_Y_i`** | **$Y_i\in\mathbb R^{6\times10}$** | **§5.1** |
| **280–350** | **`_compute_regressor_matrix`** | **$Y\in\mathbb R^{18\times130}$** | **§5.2** |
| 353–366 | `_crm` | $\mathbf v\times$ | §4.3 |
| 368–374 | `_crf` | $\mathbf v\times^*$ | §4.3 |
| 376–397 | `_Y_momentum_local` | $Y^{(m)}$ | §6.1 |
| 399–425 | `_Y_momentum_rate_local` | $Y^{(\dot m)}$ ⚠️Bug 1 | §6.2 |
| 436–514 | `compute_W1_W2_momentum_recursive` | $W_1, W_2$ ⚠️Bug 2 | §6.3 |
| 517–526 | `update_fk` | 前向运动学 | §12 |
| 528–575 | `build_updated_urdf` | 导出 URDF ⚠️Bug 5 | §13 |
| 577–581 / 659–663 | `(get_)compute_null_space_proj` | $P = I - J_c^+J_c$ | §7 |
| 598–654 | `get_physical_consistency` | $\bar I,\mathcal I,J,\mathrm{tr}(JQ)$ ⚠️Bug 3,4 | §11 |
| 656–657 | `get_regressor_matrix` | Pinocchio 内置 $Y$（**实际使用**） | §1 |
| 677–681 | `get_friction_regressors` | $B_v, B_c$ | §8 |
| 684–712 | `print_tau_prediction_rmse` | 力矩预测误差 ⚠️Bug 7 | §13 |
| 714–765 | `print_inertial_params` | 结果表格 ⚠️Bug 6 | §13 |

---

## 附录：一句话总结每个数学对象

| 对象 | 一句话 |
|---|---|
| $\varphi$ | 用 $(m, m\mathbf c, \bar I_{\text{joint}})$ 而非 $(m,\mathbf c,\bar I_C)$，为的是让动力学**线性**于参数 |
| $A(\boldsymbol\omega)$ | 把 $\bar I\boldsymbol\omega$ 翻转成 $A(\boldsymbol\omega)\mathrm{vech}(\bar I)$，线性化的关键一步 |
| $\tilde{\mathbf a}$ | 加速度减重力，用 d'Alembert 把重力吸收进惯性力 |
| $Y_i$ | 单刚体 Newton-Euler 方程的参数线性形式 |
| $Y$ | 把 $Y_i$ 沿运动树向上传播并投影到关节轴 |
| $\Sigma$ (`_force_swap`) | 在本代码库 $[\mathbf n;\mathbf f]$ 和 Pinocchio $[\mathbf f;\mathbf n]$ 之间换算 |
| $P$ | 正交投影，把未知接触力从方程里代数消除 |
| $B_v,B_c$ | 用 $\mathrm{diag}(\mathbf x)\mathbf y=\mathrm{diag}(\mathbf y)\mathbf x$ 把摩擦系数提成待求量 |
| $J(\varphi)$ | 4×4 伪惯量，$J\succ0$ ⟺ 参数对应一个真实物体 |
| $\mathrm{tr}(JQ)$ | 质量分布装得进包围椭球的充要条件 |
