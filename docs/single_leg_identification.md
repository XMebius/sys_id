# 单腿惯性参数辨识：数学推导与验证方法

本文推导 `demo/single_leg/` 下单腿辨识实验的全部数学基础：回归模型怎么来的、
哪些参数根本测不到、两个求解器各自在解什么问题、以及为什么这套仿真验证是有效的。
实验对象是 Dobot 四足前左腿，3 自由度，基座固定在测试台上，悬空摆动。
这个设定与 Wensing 等人 (RA-L 2018) 论文第 VI 节的 MIT Cheetah 单腿实验相同。

对应代码：`demo/single_leg/leg_data_gen.py`（数据生成）、
`demo/single_leg/leg_identify.py`（辨识）、`src/dynamics/rigid_body_dynamics.py`（回归器）、
`src/solver/lmi_solver.py`、`src/solver/nls_solver.py`（求解器）。全文符号与代码变量一一对应，
文末附对照表。

---

## 1. 系统定义

三个旋转关节串联，基座（关节 1 的支座）固定不动：

![单腿测试台架](assets/leg_kinematics.svg)

关节配置 $q = [q_1, q_2, q_3]^\top \in \mathbb{R}^3$。运动树与关节轴：

| 关节 | 名称 | 转轴（本体系） | 相对父关节的安装位置 (m) |
|---|---|---|---|
| 1 | abad | $\hat{x} = [1,0,0]^\top$ | $[0, 0, 0]^\top$（固定基座原点） |
| 2 | thigh pitch | $\hat{y} = [0,1,0]^\top$ | $[0,\ 0.097,\ 0]^\top$ |
| 3 | calf pitch | $\hat{y} = [0,1,0]^\top$ | $[0,\ 0,\ -0.215]^\top$ |

足端 frame 在 calf 系 $[0,0,-0.245]^\top$ 处。足端 link（质量 0.05 kg）通过 fixed joint
连在 calf 上，Pinocchio 建模时把它合并进 calf，所以待辨识刚体是 **3 个**：
hip（0.086 kg）、thigh（1.716 kg）、calf+foot 复合体（0.427 kg）。

每个关节的运动子空间向量（Featherstone 记号，运动旋量取 $[\omega; v]$ 顺序，角速度在上）：

$$
S_1 = \begin{bmatrix}1\\0\\0\\0\\0\\0\end{bmatrix},\qquad
S_2 = S_3 = \begin{bmatrix}0\\1\\0\\0\\0\\0\end{bmatrix}
\in \mathbb{R}^{6}.
$$

重力 $g = [0, 0, -9.81]^\top\ \mathrm{m/s^2}$（世界系）。

一个建模上的注意点：激励轨迹的中心位形取 $q_c = [0,\ 0.80,\ -1.30]^\top$ rad，
腿是弯的。不能取 $q_2 = q_3 = 0$：那时大腿与小腿共线，且两个 pitch 轴平行，
两段连杆对关节力矩的贡献高度相关，回归矩阵接近病态。

---

## 2. 每个刚体的 10 个惯性参数

对刚体 $i$，取其关节系（原点在关节轴上）为参考。设密度分布 $\rho_i(x)$，
定义三个矩：

$$
m_i = \int \rho_i(x)\,\mathrm{d}x,\qquad
h_i = \int x\,\rho_i(x)\,\mathrm{d}x \in \mathbb{R}^3,\qquad
\bar{I}_i = \int S(x)S(x)^\top \rho_i(x)\,\mathrm{d}x \in \mathbb{R}^{3\times 3},
$$

其中 $S(\cdot)$ 是反对称矩阵算子：

$$
S(a) = \begin{bmatrix} 0 & -a_3 & a_2\\ a_3 & 0 & -a_1\\ -a_2 & a_1 & 0 \end{bmatrix}.
$$

$h_i = m_i c_i$ 是一阶矩（$c_i$ 为质心位置），$\bar I_i$ 是**绕关节原点**的转动惯量。
它与 URDF 里存的绕质心惯量 $I_i^C$ 差一个平行轴项：

$$
\bar I_i = I_i^C + m_i\, S(c_i)S(c_i)^\top
        = I_i^C + m_i\left(\lVert c_i\rVert^2 E_3 - c_i c_i^\top\right),
$$

$E_3$ 为 $3\times 3$ 单位阵。把 10 个量按 Pinocchio 的
`toDynamicParameters()` 顺序排成向量：

$$
\varphi_i = \big[\,m_i,\ h_{i,x},\ h_{i,y},\ h_{i,z},\
\bar I_{i,xx},\ \bar I_{i,xy},\ \bar I_{i,yy},\ \bar I_{i,xz},\ \bar I_{i,yz},\ \bar I_{i,zz}\,\big]^\top
\in \mathbb{R}^{10}.
$$

注意惯量分量的排序是 $xx, xy, yy, xz, yz, zz$（列优先下三角），
不是常见的 $xx,xy,xz,yy,yz,zz$——这里踩过坑，`build_updated_urdf`
曾因为按后者解包导致 $\bar I_{yy}$ 与 $\bar I_{xz}$ 互换，误差达 240 倍。

三个刚体堆叠：

$$
\varphi = \begin{bmatrix}\varphi_1\\ \varphi_2\\ \varphi_3\end{bmatrix} \in \mathbb{R}^{30}.
$$

辨识的目标就是这个 $\varphi$。

---

## 3. 动力学对 φ 线性：单体回归器

刚体动力学的一个基本事实：牛顿-欧拉方程对惯性参数是**线性**的
（Atkeson, An & Hollerbach, 1986）。对单个刚体 $i$，设其关节系下的空间速度为
$(\omega_i, v_i)$、空间加速度为 $(\alpha_i, a_i)$，$R_i$ 为关节系到世界系的旋转。
先做两个换算：

$$
\ddot p_i = a_i + \omega_i \times v_i
\qquad\text{（空间加速度换成经典的原点线加速度）},
$$

$$
\bar a_i = \ddot p_i - R_i^\top g
\qquad\text{（把重力并进加速度，本体系表示）}.
$$

刚体所受的合力旋量（力矩在上、力在下，$[n; f]$ 顺序）为：

$$
F_i = \begin{bmatrix} n_i \\ f_i \end{bmatrix} = Y_i\, \varphi_i,
$$

其中 $Y_i \in \mathbb{R}^{6\times 10}$ 是单体回归器：

$$
Y_i = \left[\begin{array}{c|c|c}
0_{3\times 1} & -S(\bar a_i) & A(\alpha_i) + S(\omega_i)\,A(\omega_i)\\[4pt]
\hline
\rule{0pt}{14pt}\bar a_i & S(\alpha_i) + S(\omega_i)S(\omega_i) & 0_{3\times 6}
\end{array}\right]
\begin{array}{l} \leftarrow \text{力矩行 (3)}\\ \\ \leftarrow \text{力行 (3)} \end{array}
$$

三个列块分别对应 $m_i$（1 列）、$h_i$（3 列）、$\bar I_i$ 的 6 个分量（6 列）。
$A(\cdot)$ 是把 $\bar I \omega$ 写成对 6 个惯量分量线性的“括号算子”：

$$
\bar I \omega = A(\omega)
\begin{bmatrix}\bar I_{xx}\\ \bar I_{xy}\\ \bar I_{yy}\\ \bar I_{xz}\\ \bar I_{yz}\\ \bar I_{zz}\end{bmatrix},
\qquad
A(w) = \begin{bmatrix}
w_1 & w_2 & 0 & w_3 & 0 & 0\\
0 & w_1 & w_2 & 0 & w_3 & 0\\
0 & 0 & 0 & w_1 & w_2 & w_3
\end{bmatrix} \in \mathbb{R}^{3\times 6}.
$$

验证方式很直接：任取一组随机 $(q,\dot q,\ddot q)$，$Y_i$ 拼出的力矩与
Pinocchio RNEA 逐位一致（实测残差 $8.9\times 10^{-16}$，
且与 `pin.computeJointTorqueRegressor` 的输出**逐字节相同**）。

关键点：$m_i$ 这一列在**力矩行上恒为零**。质量本身只产生力，不产生绕原点的力矩
（力矩来自 $h = mc$）。这个结构性零后面决定了 hip 质量不可辨识。

---

## 4. 串联链装配：完整回归器

关节 $k$ 的力矩是其子树上所有刚体力旋量投影之和。对串联链，
子树就是 $\{k, k+1, \dots, 3\}$：

$$
\tau_k = S_k^\top \sum_{i \ge k}\ {}^{k}X^{*}_{i}\, Y_i\, \varphi_i .
$$

${}^{k}X^{*}_{i}$ 是把 frame $i$ 下的力旋量变换到 frame $k$ 的伴随矩阵。
设 ${}^{k}T_{i} = (R, p)$（frame $i$ 在 frame $k$ 中的位姿），在 $[n;f]$ 顺序下：

$$
{}^{k}X^{*}_{i} = \begin{bmatrix} R & S(p)\,R\\ 0_{3\times 3} & R \end{bmatrix}
\in \mathbb{R}^{6\times 6}.
$$

（Pinocchio 内部力旋量取 $[f;n]$ 顺序，代码里用一个交换矩阵
$\Sigma = \begin{bmatrix} 0 & E_3 \\ E_3 & 0\end{bmatrix}$ 前后夹一下：
${}^{k}X^{*}_{i}\big|_{[n;f]} = \Sigma\, {}^{k}X^{*}_{i}\big|_{[f;n]}\, \Sigma$。）

于是完整回归器 $Y(q,\dot q,\ddot q) \in \mathbb{R}^{3\times 30}$ 是分块上三角的：

$$
Y = \begin{bmatrix}
S_1^\top Y_1 & S_1^\top\, {}^{1}X^{*}_{2} Y_2 & S_1^\top\, {}^{1}X^{*}_{3} Y_3\\
0_{1\times 10} & S_2^\top Y_2 & S_2^\top\, {}^{2}X^{*}_{3} Y_3\\
0_{1\times 10} & 0_{1\times 10} & S_3^\top Y_3
\end{bmatrix},
\qquad
\tau = Y(q,\dot q,\ddot q)\,\varphi .
$$

每个块是 $1\times 10$ 行向量。下三角为零：上游刚体的运动不需要下游关节出力矩。

固定基座在这里省掉了两样东西。一是浮动基的 6 行方程（整机才有），
二是接触力项 $J_c^\top \lambda$——腿悬空没有接触，
零空间投影 $P = E - J_c^{+}J_c$ 退化为单位阵。辨识方程就是教科书形式，
一整类误差源被排除在外。这是先做单腿的核心理由。

采样 $N$ 个时刻并堆叠：

$$
\underbrace{\begin{bmatrix} Y(t_1)\\ \vdots\\ Y(t_N)\end{bmatrix}}_{\mathcal{A}\,\in\,\mathbb{R}^{3N\times 30}}
\varphi
=
\underbrace{\begin{bmatrix} \tau(t_1)\\ \vdots\\ \tau(t_N)\end{bmatrix}}_{b\,\in\,\mathbb{R}^{3N}} .
$$

实验配置 $N = 4000$（20 s @ 200 Hz），$\mathcal{A}$ 是 $12000 \times 30$。

---

## 5. 可辨识性：30 个参数里只有 17 个方向可测

对 $\mathcal{A}$ 做奇异值分解 $\mathcal{A} = U\Sigma V^\top$。实测谱：

![奇异值谱](assets/singular_spectrum.svg)

$$
\sigma_0 = 2.83\times 10^{3},\quad
\sigma_{16} = 5.69\times 10^{1},\quad
\sigma_{17} = 2.47\times 10^{-13}.
$$

第 17 与第 18 个奇异值之间断崖约 **15 个数量级**。数值秩 17，
零空间 13 维。这不是激励不够——换 4000 组完全随机的 $(q,\dot q,\ddot q)$
重算，秩仍是 17。是结构性的：13 个参数方向对任何轨迹的任何关节力矩贡献严格为零，
数据里不含关于它们的任何信息。这就是 Gautier & Khalil (1991)
的“基参数”(base parameters) 理论在这条腿上的具体表现。

两个可以手算的零列：

**hip 的质量 $m_1$。** hip 是第一个刚体，它只出现在 $\tau_1$ 的方程里
（上游是固定的桌子，没有别的关节看得到它）。$\tau_1$ 取的是 $Y_1$ 的力矩行
（$S_1^\top$ 挑第 1 行），而 §3 已经指出 $m$ 列在力矩行上恒为零。
所以 $\mathcal{A}$ 的第 1 列**恒等于零**。物理解释：hip 的重量全部由桌子的螺栓承担，
桌子上没装力传感器。

**hip 的 $h_{1,x}$。** hip 绕 $\hat x$ 轴转：$\omega_1 = [\dot q_1, 0, 0]^\top$，
关节原点不动（$v_1 = 0,\ \ddot p_1 = 0$），所以 $\bar a_1 = -R_1^\top g$。
$R_1$ 是绕 $x$ 的旋转，不改变向量的 $x$ 分量，故 $\bar a_{1,x} \equiv 0$。
力矩行的 $h$ 块是 $-S(\bar a_1)$，其第 1 行为
$[\,0,\ \bar a_{1,z},\ -\bar a_{1,y}\,]$——$h_x$ 的系数恒为零。
顺带同理可推出 hip 块在 $\tau_1$ 里的惯量系数只剩 $\bar I_{1,xx}\ddot q_1$
（$S(\omega_1)A(\omega_1)$ 的第 1 行在 $\omega = [w,0,0]$ 时为零行）。

其余的信息丢失来自跨刚体“重组”：比如 calf 的质量对 $\tau_2$
的贡献可以由 thigh 的惯量分量加 calf 的 $h$ 分量等价地记账
（平行轴定理的代数结构），数据只能给出组合，拆不开。
逐参数的可辨识度定义为该参数轴落入行空间的比例：

$$
f_j = \big\lVert V_r^\top e_j \big\rVert^2 = \sum_{k=0}^{r-1} V_{jk}^2 \in [0,1],
\qquad V_r = V[:, 0\!:\!r],\ r = 17 .
$$

![逐参数可辨识度](assets/identifiability_bars.svg)

数值上最刺眼的一行：三个连杆的质量 $f_{m}$ 分别是 $0.000,\ 0.003,\ 0.050$。
**固定基座下连杆质量基本测不到。** 质量只通过 $h = mc$（重力矩）
和复合惯量间接进方程，没有独立通道。浮动基整机不一样——那 6 行浮动基方程
直接“称量”总质量和总质心，这是整机实验与单腿实验本质的差别。

两条实践结论。第一，评价辨识质量不能用 $\lVert\hat\varphi - \varphi^{\mathrm{true}}\rVert$：
零空间分量爱漂到哪就漂到哪，那部分误差只反映正则化，不反映算法。正确的指标是投影后的误差

$$
e_{\mathrm{id}} = \big\lVert V_r^\top (\hat\varphi - \varphi^{\mathrm{true}}) \big\rVert .
$$

第二，$\operatorname{cond}(\mathcal{A}) = \sigma_0 / \sigma_{29}$ 恒为无穷大，没有信息量。
衡量激励好坏的是子空间内部的条件数 $\sigma_0/\sigma_{16}$，本实验为 49.7。

---

## 6. 物理一致性：约束的几何

最小二乘不管物理。零空间方向上解可以带负质量、违反三角不等式的惯量。
如果辨识结果要写回 URDF 给仿真器或 MPC 用，必须保证物理一致。分四个层级。

### 6.1 伪惯量矩阵与完全物理一致

用齐次坐标 $\tilde x = [x^\top, 1]^\top$ 定义**伪惯量矩阵**：

$$
\mathcal{J}(\varphi_i) = \int \tilde x \tilde x^\top \rho_i(x)\,\mathrm{d}x
= \begin{bmatrix} \Sigma_i & h_i\\ h_i^\top & m_i \end{bmatrix} \in \mathbb{R}^{4\times 4},
\qquad
\Sigma_i = \tfrac{1}{2}\operatorname{tr}(\bar I_i)E_3 - \bar I_i .
$$

$\Sigma_i = \int x x^\top \rho\,\mathrm{d}x$ 是二阶矩（协方差型），
与转动惯量 $\bar I$ 互为线性变换。展开成显式元素：

$$
\mathcal{J}(\varphi) =
\begin{bmatrix}
\dfrac{-\bar I_{xx}+\bar I_{yy}+\bar I_{zz}}{2} & -\bar I_{xy} & -\bar I_{xz} & h_x\\[6pt]
-\bar I_{xy} & \dfrac{\bar I_{xx}-\bar I_{yy}+\bar I_{zz}}{2} & -\bar I_{yz} & h_y\\[6pt]
-\bar I_{xz} & -\bar I_{yz} & \dfrac{\bar I_{xx}+\bar I_{yy}-\bar I_{zz}}{2} & h_z\\[6pt]
h_x & h_y & h_z & m
\end{bmatrix}.
$$

**定理（Wensing et al. 2018, Thm 3）：** $\varphi_i$ 能由某个非负密度分布实现
$\iff \mathcal{J}(\varphi_i) \succ 0$。

这比传统的“半一致”条件（$m>0$ 且绕质心惯量 $I^C \succ 0$）严格更强：
$\mathcal{J} \succ 0$ 额外蕴含惯量主矩的三角不等式
$\lambda_1 \le \lambda_2 + \lambda_3$。反例：
$\bar I = \operatorname{diag}(5,1,1)$ 满足正定，但 $5 > 1+1$，
物理上不存在这样的刚体——$\Sigma$ 会出现负特征值，$\mathcal{J} \not\succ 0$。

### 6.2 椭球密度可实现性

刚体的质量必须分布在它的几何体内部。取包住连杆的椭球
$\mathcal{E} = \{x : (x-s)^\top E\,(x-s) \le 1\}$，
$E = \operatorname{diag}(1/a^2,\ 1/b^2,\ 1/c^2)$（$a,b,c$ 为半轴，$s$ 为中心）。构造

$$
Q = \begin{bmatrix} -E & E s\\ (E s)^\top & 1 - s^\top E s \end{bmatrix} \in \mathbb{R}^{4\times 4},
$$

则对任意 $x$ 有 $\tilde x^\top Q \tilde x = 1 - (x - s)^\top E (x - s)$，
在椭球内非负、椭球外为负。于是若密度支撑在 $\mathcal{E}$ 内：

$$
\operatorname{tr}\!\big(\mathcal{J}(\varphi)\,Q\big)
= \int \tilde x^\top Q\,\tilde x\ \rho(x)\,\mathrm{d}x \ \ge\ 0 .
$$

这是**必要**条件（Thm 4），把“惯量对几何来说太大”的解排除掉。
一个实测教训：hip 的 CAD 惯量装不进 hip.STL 的精确包围盒——
名义参数本身就给出 $\operatorname{tr}(\mathcal{J}Q) = -0.0148 < 0$
（二分测得最小可行放大系数 1.082；spot 的 URDF 同样有一个 link 违反）。
CAD 惯量常常偏大，这是通病。所以配置里引入了半轴放大系数
`bounding_ellipsoid_scale: 1.2` 作为工程裕量。做真机之前必须知道这一点，
否则 LMI 直接不可行或把解推到错误位置。

### 6.3 质心位置约束

质心 $c = h/m$ 也应落在椭球内。用 Schur 补写成对 $\varphi$ 线性的 LMI
（Wensing et al. 2018, eq. 22）：

$$
C(\varphi) = \begin{bmatrix}
m & (h - m s)^\top\\
h - m s & m\,\operatorname{diag}(a^2, b^2, c^2)
\end{bmatrix} \succeq 0
\iff
(c - s)^\top E\,(c - s) \le 1 \ \ (\text{当 } m > 0).
$$

等价性验证：对 $\begin{bmatrix} m & v^\top \\ v & mD\end{bmatrix}$
（$v = m(c-s)$，$D = \operatorname{diag}(a^2,b^2,c^2)$）做 Schur 补，
$mD - vv^\top/m \succeq 0 \iff D \succeq (c-s)(c-s)^\top \iff (c-s)^\top D^{-1}(c-s) \le 1$。

### 6.4 总质量约束

单独一条线性等式：

$$
\sum_{i=1}^{3} m_i = m_{\mathrm{total}} .
$$

$m_{\mathrm{total}}$ 从哪来？**把腿放在秤上称出来**。§5 说过质量在数据里几乎不可辨识，
这条约束是往零空间里注入信息的最便宜的手段。注意秤给出的是扰动后（真实）的质量，
不是 CAD 名义值——用名义值等于把解硬约束到错的地方。称重是测量，
不是真值泄露：秤不可能告诉你 30 个参数里的任何一个，只能给一个线性组合。

---

## 7. LMI 求解器：约束半定规划

把 §5 的最小二乘和 §6 的全部约束拼起来（`lmi_solver.py::solve_fully_consistent`）：

$$
\begin{aligned}
\min_{\varphi \in \mathbb{R}^{30}}\quad
& \frac{1}{2N} \big\lVert \mathcal{A}\varphi - b \big\rVert^2
+ \lambda \sum_{i=1}^{3} \tfrac{1}{2}\,
(\varphi_i - \varphi_i^{0})^\top M_i\, (\varphi_i - \varphi_i^{0}) \\
\text{s.t.}\quad
& \mathcal{J}(\varphi_i) + \varepsilon E_4 \succeq 0, \\
& C(\varphi_i) + \varepsilon E_4 \succeq 0, \\
& \operatorname{tr}\!\big(\mathcal{J}(\varphi_i)\, Q_i\big) \ge 0,
\qquad i = 1,2,3,\\
& \textstyle\sum_i m_i = m_{\mathrm{total}},
\end{aligned}
$$

$\varphi^0$ 为 URDF 名义值（先验），$\varepsilon = 10^{-6}$ 是数值移位，
保证严格正定。目标函数是凸二次、约束是 LMI 与线性等式——标准 SDP，
解到全局最优。实验取 $\lambda = 10^{-4}$。

### 7.1 黎曼常值 pull-back 正则化

参数空间的欧氏距离没有物理意义（质量单位 kg、惯量单位 kg·m²，
数量级差 5 个 10 倍）。正确的度量来自物理一致参数流形的几何：
$4\times 4$ 正定矩阵锥上的仿射不变度量沿 $\varphi \mapsto \mathcal{J}(\varphi)$
拉回到参数空间。在先验点 $\varphi^0$ 处取常值近似（Lee, Wensing & Park 2020）：

$$
[M_i]_{kl} = \operatorname{tr}\!\Big(
\mathcal{J}(\varphi_i^0)^{-1}\, V_k\,
\mathcal{J}(\varphi_i^0)^{-1}\, V_l \Big),
\qquad
V_k = \mathcal{J}(e_k),\quad k,l = 1,\dots,10,
$$

$e_k$ 是第 $k$ 个单位向量（$\mathcal{J}$ 对 $\varphi$ 线性，
所以 $V_k$ 就是各参数方向的“基矩阵”）。$M_i \in \mathbb{R}^{10\times 10}$
对称，数值上再做正定移位。这个二次型是流形上测地距离
$\mathrm{dist}^2\big(\mathcal{J}(\varphi), \mathcal{J}(\varphi^0)\big)$
的二阶展开，天然对单位和坐标缩放不变。

### 7.2 Gram 压缩：让免费求解器扛得住

$\mathcal{A}$ 有 12000 行。直接把 $\lVert\mathcal{A}\varphi - b\rVert^2$
交给 CVXPY 会生成同样高的二阶锥，MOSEK 无所谓，免费求解器
（CLARABEL/SCS）会崩。利用

$$
\lVert \mathcal{A}\varphi - b \rVert^2
= \varphi^\top G \varphi - 2\varphi^\top \mathcal{A}^\top b + b^\top b,
\qquad G = \mathcal{A}^\top \mathcal{A} \in \mathbb{R}^{30\times 30},
$$

对 $G$ 做特征分解 $G = V\Lambda V^\top$，丢掉零特征值方向（正是那 13 个不可辨识方向），令

$$
R = \Lambda_r^{1/2} V_r^\top \in \mathbb{R}^{17\times 30},
\qquad
z = \Lambda_r^{-1/2} V_r^\top \mathcal{A}^\top b \in \mathbb{R}^{17},
$$

则 $\lVert\mathcal{A}\varphi - b\rVert^2 = \lVert R\varphi - z\rVert^2 + \text{const}$
（$\mathcal{A}^\top b \in \mathrm{range}(G)$ 保证在保留子空间上精确），
最优解不变。12000 行压成 17 行。求解器日志里的
`Gram matrix rank 17/30` 就是这一步在说话——它与 §5 的 SVD
从两条独立路径确认了同一个可辨识结构。

---

## 8. NLS 求解器：log-Cholesky 无约束化

第二条路线（Rucker & Wensing, RA-L 2022）不加约束，而是**换参数化**，
让约束在构造上自动满足。对每个刚体引入
$\theta = [\alpha, d_1, d_2, d_3, s_{12}, s_{13}, s_{23}, t_1, t_2, t_3]^\top \in \mathbb{R}^{10}$，
构造上三角矩阵

$$
U(\theta) = e^{\alpha}
\begin{bmatrix}
e^{d_1} & s_{12} & s_{13} & t_1\\
0 & e^{d_2} & s_{23} & t_2\\
0 & 0 & e^{d_3} & t_3\\
0 & 0 & 0 & 1
\end{bmatrix},
\qquad
\mathcal{J} = U^\top U .
$$

对角元经过指数函数恒为正，所以对**任意** $\theta \in \mathbb{R}^{10}$
都有 $\mathcal{J} = U^\top U \succ 0$——完全物理一致是自动的。
这个映射是 $\mathbb{R}^{10}$ 到物理一致参数集内部的微分同胚：
每个一致的 $\varphi$ 有唯一的 $\theta$（Cholesky 分解的唯一性），反之亦然。

把 $\mathcal{J} = U^\top U$ 按 §6.1 的分块反解出 $\varphi$，得到闭式（Pinocchio 顺序）：

$$
\begin{aligned}
m &= e^{2\alpha}\big(t_1^2 + t_2^2 + t_3^2 + 1\big)\\
h_x &= e^{2\alpha}\, t_1 e^{d_1}\\
h_y &= e^{2\alpha}\big(t_1 s_{12} + t_2 e^{d_2}\big)\\
h_z &= e^{2\alpha}\big(t_1 s_{13} + t_2 s_{23} + t_3 e^{d_3}\big)\\
\bar I_{xx} &= e^{2\alpha}\big(s_{12}^2 + s_{13}^2 + s_{23}^2 + e^{2d_2} + e^{2d_3}\big)\\
\bar I_{xy} &= -e^{2\alpha}\, s_{12} e^{d_1}\\
\bar I_{yy} &= e^{2\alpha}\big(s_{13}^2 + s_{23}^2 + e^{2d_1} + e^{2d_3}\big)\\
\bar I_{xz} &= -e^{2\alpha}\, s_{13} e^{d_1}\\
\bar I_{yz} &= e^{2\alpha}\big(-s_{12}s_{13} - s_{23} e^{d_2}\big)\\
\bar I_{zz} &= e^{2\alpha}\big(s_{12}^2 + e^{2d_1} + e^{2d_2}\big)
\end{aligned}
$$

（`nls_solver.py` 用 CasADi 符号构造 $\varphi(\theta)$ 和雅可比
$\partial\varphi/\partial\theta$；与论文闭式逐项核对过，最大偏差 $1.4\times 10^{-17}$。）

优化问题变成无约束非线性最小二乘：

$$
\min_{\theta \in \mathbb{R}^{30}}\
\frac{1}{2}\big\lVert \mathcal{A}\,\varphi(\theta) - b \big\rVert^2
+ \frac{\lambda}{2} \sum_{i}
\big(\varphi_i(\theta_i) - \varphi_i^0\big)^\top M_i \big(\varphi_i(\theta_i) - \varphi_i^0\big),
$$

正则化度量 $M_i$ 与 §7.1 完全相同。用 Gauss-Newton / Levenberg-Marquardt 迭代：

$$
\big(J_\varphi^\top (G + \lambda M) J_\varphi + \mu E\big)\,\Delta\theta
= -J_\varphi^\top\big(G\varphi - \mathcal{A}^\top b + \lambda M (\varphi - \varphi^0)\big),
\qquad
J_\varphi = \frac{\partial \varphi}{\partial \theta}\in\mathbb{R}^{30\times 30},
$$

同样只用 $30\times 30$ 的 Gram 量，不碰 12000 行的原始矩阵。
论文证明了这个问题的良性景观（局部最优即全局最优），实践中初始化取
$\theta^{(0)} = \varphi^{-1}(\varphi^0)$（对名义伪惯量做 Cholesky 再取对数）。

一个实现注意点：Hessian 在 13 个零空间方向上奇异，迭代在这些方向上
收敛极慢甚至跑满迭代上限——不影响可辨识方向的解，属正常现象，
不要当成不收敛的 bug 去调。

两个求解器的取舍在 §10 的实测结果里量化。定性地说：
NLS 无约束、快、拟合精度高，但零空间方向只受正则化约束；
LMI 慢一些、拟合被约束和正则化拉住，但椭球和总质量把物理知识
注入到数据没有信息的方向上。

---

## 9. 仿真验证方法论

### 9.1 信息边界

验证一个辨识算法，最怕把答案喂给算法。整个流程的信息流严格分成两侧：

![仿真验证数据流](assets/sim_pipeline.svg)

算法能看到的只有两样：URDF 名义参数 $\varphi^0$（作先验）和数据
$(q, \dot q, \ddot q, \tau)$。真值 $\varphi^{\mathrm{true}}$
只出现在两处：生成数据（MuJoCo 用它建模）和最后打分。它从不进入求解。

为什么必须扰动：若不扰动，$\varphi^{\mathrm{true}} = \varphi^0$，
正则化中心就是答案，一个什么都不做的“算法”也能拿满分。
扰动扮演的是“CAD 与实物的差距”——真机上这个差距由物理现实提供（未知），
仿真里由我们提供（已知，所以能打分）。验证的命题是：
**如果真实参数偏离名义值这么多，算法能不能从数据里把偏差找回来。**

### 9.2 扰动模型

对每个刚体独立采样（`leg_data_gen.py::perturb_inertias`，实验取 $\delta = 0.2$）：

$$
\begin{aligned}
m' &= m\,(1 + u_m), & u_m &\sim \mathcal{U}(-\delta, \delta),\\
c' &= c + u_c, & u_c &\sim \mathcal{U}(-1,1)^3 \times 0.03\,\delta\ \mathrm{m},\\
I^{C\prime} &= R_\psi \big(\Sigma_\sigma\, I^C\, \Sigma_\sigma\big) R_\psi^\top, &
\Sigma_\sigma &= \operatorname{diag}(1+u_1, 1+u_2, 1+u_3),\ u_k \sim \mathcal{U}(-\delta,\delta).
\end{aligned}
$$

$\Sigma_\sigma I^C \Sigma_\sigma$ 是合同变换，保正定；
$R_\psi$ 是小角度随机旋转（角度 $\sim 0.3\,\delta$ rad），
用来制造非零惯性积——不然 $\bar I_{xy}, \bar I_{xz}, \bar I_{yz}$
恒为零，这些列的辨识就没得考。

采样出的候选必须通过三道检查，不过就收缩重采：

1. $\mathcal{J}(\varphi') \succ 0$（完全物理一致）；
2. $(c' - s)^\top E (c' - s) \le 1$（质心在包围椭球内）；
3. $\operatorname{tr}(\mathcal{J}(\varphi')\,Q) \ge 0$（椭球密度可实现）。

第 2、3 条不能省。真实机器人的质量分布必然在它自己的几何内部；
扰动如果造出一台“质量跑到几何外面”的机器人，LMI 的椭球约束会
把解硬推离这个不可能的“真值”，实验就在考一道无解的题。
实测 seed=7 时 thigh 的扰动就曾违反第 3 条（$\operatorname{tr}(\mathcal{J}Q) = -0.178$）。

### 9.3 两个引擎必须严格一致

MuJoCo 演真机、Pinocchio 建回归器，两边的模型若有一丝不一致，
后面所有数字都失去意义。三道防线：

**几何一致。** `dobot_leg.xml`（MuJoCo）与 `dobot_leg.urdf`（Pinocchio）
是两份手写文件，启动时逐项断言 body 位置、关节轴、关节顺序相同（容差 $10^{-12}$）。

**惯量按主轴写入。** MuJoCo 读 XML 里的 `fullinertia` 时用解析特征值算法
（`mju_eig3`）对角化，特征值近简并时只有约 $10^{-8}$ 相对精度。
绕过它：先用 LAPACK（`numpy.linalg.eigh`）分解
$I^C = V \operatorname{diag}(w) V^\top$，把 $w$ 和 $V$
对应的四元数直接写进 `body_inertia` / `body_iquat`，MuJoCo 原样存储。

**逆动力学交叉验证。** 随机状态下比较 MuJoCo `mj_inverse` 与 Pinocchio RNEA：

$$
\max_{(q,\dot q,\ddot q)} \big\lVert \tau_{\mathrm{MuJoCo}} - \tau_{\mathrm{Pinocchio}} \big\rVert_\infty
= 5.6\times 10^{-16}.
$$

机器精度。这个数字是整条管线的地基。

### 9.4 激励与采集

关节参考轨迹取归一化多频正弦：

$$
q_k^{\mathrm{ref}}(t) = q_{c,k} + A_k \frac{\sum_{j=1}^{5} w_{kj}\sin(2\pi f_j t + \phi_{kj})}{\sum_j |w_{kj}|},
\qquad
f \in \{0.31, 0.53, 0.79, 1.13, 1.61\}\ \mathrm{Hz},
$$

权重 $w_{kj} \sim \mathcal{U}(0.4, 1)$、相位随机。分母的归一化保证
$|q_k - q_{c,k}| \le A_k$，轨迹严格落在关节限位内（$A = [0.50, 0.80, 0.80]$ rad）。
频率互不成整数比，轨迹不会提前闭合、激励维度不塌缩。
这是 Gautier & Khalil 一路的关节空间激励；原论文的 Cheetah 实验用的是
笛卡尔阻抗控制让足端扫椭球壳面，两者都满足持续激励，
关节空间版的幅度和频率逐关节可控，实测子空间条件数 49.7。

跟踪用逐关节 PD：$K_{p,k} = \hat I_k \omega_n^2$，$K_{d,k} = 2\hat I_k \omega_n$，
$\hat I_k$ 取中心位形下质量矩阵 `crba` 的对角元，$\omega_n = 2\pi \times 8$ rad/s。

采集约定（当前阶段刻意取最干净的设定）：
$\ddot q$ 直接读 MuJoCo 的解析量 `qacc`（不做数值微分），
$\tau$ 读 `qfrc_actuator`——无接触、无阻尼、无摩擦、无 armature 时它严格等于
RNEA 力矩。每个采样点先 `mj_forward` 再记录，保证 `qacc` 与当步 `ctrl` 一致。
积分器 RK4，步长 $10^{-4}$ s，采样 200 Hz。
数据落盘为 `data/dobot_leg_robot_{q,dq,ddq,tau}.dat`
（与真机日志同格式；写文件用 `%.18e`，double 无损往返——
用 float32 存会把 $10^{-16}$ 级的自洽性截断到 $10^{-7}$）。

自检指标：用 $\varphi^{\mathrm{true}}$ 算力矩预测残差，
$\mathrm{RMSE} = 3.6\times 10^{-16}\ \mathrm{N\cdot m}$。
数据、回归器、真值三者精确自洽，管线里没有任何隐藏误差源。
后续的“加脏”实验（数值微分、摩擦、噪声）在这个零基线上逐项进行，
每个因素的代价可以被单独量化。

---

## 10. 实测结果

配置：seed 0，扰动幅度 0.2，20 s @ 200 Hz，干净数据。
$\mathcal{A} \in \mathbb{R}^{12000\times 30}$，可辨识秩 17/30，子空间条件数 49.7。
LMI 取 $\lambda = 10^{-4}$（CLARABEL），NLS 取 $\lambda = 10^{-6}$。

| | $\lVert V_r^\top(\varphi - \varphi^{\mathrm{true}})\rVert$ 可辨识 | $\lVert (E - V_r V_r^\top)(\varphi - \varphi^{\mathrm{true}})\rVert$ 不可辨识 | 力矩 RMSE (N·m) | 总质量误差 (g) |
|---|---|---|---|---|
| 名义值 | $2.29\times 10^{-3}$ | $5.23\times 10^{-2}$ | $1.34\times 10^{-2}$ | $-53.9$ |
| LMI | $3.06\times 10^{-4}$ | $1.50\times 10^{-2}$ | $5.80\times 10^{-4}$ | $0.0$ |
| NLS | $1\times 10^{-6}$ 量级 | $3.71\times 10^{-2}$ | $2.10\times 10^{-7}$ | $-24.9$ |

参考值：用 $\varphi^{\mathrm{true}}$ 本身预测力矩，RMSE $= 3.6\times 10^{-16}$。

读法：

- **可辨识方向**：NLS 把误差压到数值精度；LMI 稍差（正则化更强、约束拉扯），
  但也比名义值好一个量级。数据有信息的地方两者都能干活。
- **不可辨识方向**：名义值误差 0.052，NLS 降到 0.037（只靠正则化），
  LMI 降到 0.015 且总质量**精确**归零（硬约束）。约束注入的物理信息
  恰好补在数据的盲区——这是 LMI 那篇论文的核心论点在这组数字里的直接体现。
- 力矩 RMSE 的排序（NLS < LMI）与参数误差的排序相反。
  拟合残差小不等于参数好——过拟合正是发生在零空间方向上。
  只看 RMSE 选算法会选错。

工程结论：只做力矩前馈控制，NLS 够用；辨识结果要写回 URDF
给仿真或 MPC 复用（零空间方向也会被下游使用），用 LMI。

---

## 11. 代码对照表

| 数学对象 | 代码位置 |
|---|---|
| $\varphi_i$ = `toDynamicParameters()` | `rigid_body_dynamics.py::_compute_phi_nom_pin` |
| $S(\cdot)$ / $A(\cdot)$ | `pin.skew` / `rigid_body_dynamics.py::_braket_operator` |
| 单体 $Y_i$（6×10） | `rigid_body_dynamics.py::_compute_Y_i` |
| 链装配 $Y$（含 ${}^{k}X^{*}_{i}$ 与 $\Sigma$ 交换） | `rigid_body_dynamics.py::_compute_regressor_matrix` |
| 堆叠 $\mathcal{A}, b$ | `leg_identify.py::get_y_tau` |
| 可辨识秩 / $f_j$ | `leg_identify.py::print_identifiable_rank` |
| $\mathcal{J}(\varphi)$ | `lmi_solver.py::_construct_pseudo_inertia_matrix` |
| $Q$ | `lmi_solver.py::_construct_ellipsoid_matrix` |
| $C(\varphi)$ | `lmi_solver.py::_construct_com_constraint_matrix` |
| pull-back 度量 $M_i$ | `lmi_solver.py::_pullback_metric`（NLS 侧同名实现） |
| Gram 压缩 $R, z$ | `lmi_solver.py::_compressed_ls_residual` |
| SDP 求解 | `lmi_solver.py::solve_fully_consistent` |
| $U(\theta)$、$\varphi(\theta)$、$\partial\varphi/\partial\theta$ | `nls_solver.py::_build_casadi_link_maps` |
| $\theta^{(0)}$ 初始化 | `nls_solver.py::_phi_to_log_cholesky` |
| GN/LM 迭代 | `nls_solver.py::solve_gn_exp` |
| 扰动 + 三道可行性检查 | `leg_data_gen.py::perturb_inertias` / `_ellipsoid_feasible` |
| 主轴惯量写入 MuJoCo | `leg_data_gen.py::set_mj_inertias` |
| 逆动力学交叉验证 | `leg_data_gen.py::rnea_cross_check` |
| 包围椭球（STL 包围盒 × 裕量） | `rigid_body_dynamics.py::_compute_bounding_ellipsoids` |

## 参考文献

1. P. M. Wensing, S. Kim, J.-J. E. Slotine, "Linear Matrix Inequalities for
   Physically Consistent Inertial Parameter Identification: A Statistical
   Perspective on the Mass Distribution," IEEE RA-L, 2018.
2. C. Rucker, P. M. Wensing, "Smooth Parameterization of Rigid-Body Inertia,"
   IEEE RA-L, 2022.
3. T. Lee, P. M. Wensing, F. C. Park, "Geometric Robot Dynamic Identification:
   A Convex Programming Approach," IEEE T-RO, 2020.
4. M. Gautier, W. Khalil, "Exciting Trajectories for the Identification of
   Base Inertial Parameters of Robots," CDC, 1991.
5. C. G. Atkeson, C. H. An, J. M. Hollerbach, "Estimation of Inertial
   Parameters of Manipulator Loads and Links," IJRR, 1986.
