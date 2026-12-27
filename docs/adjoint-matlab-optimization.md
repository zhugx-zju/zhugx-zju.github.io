# 伴随法模量反演中的数值优化算法与步长策略调控笔记（adjoint-method-Matlab）

**对应仓库**：[`zhugx-zju/adjoint-method-Matlab`](https://github.com/zhugx-zju/adjoint-method-Matlab)  
**核心技术栈**：MATLAB · 等参梯度有限元（IGFE）· 伴随灵敏度分析 · BFGS / DFP / 非线性共轭梯度（CG）· Wolfe 线搜索

> 💡 **【文档定位】** 本文总结在 MATLAB 中从零搭建二维梯度材料伴随法模量反演算法时的数值优化演进过程，重点记录**伴随梯度计算加速、无约束变量重参数化、拟牛顿（BFGS）与共轭梯度（CG）算法对比以及 Wolfe 线搜索步长调控**的工程实践经验。

---

## 一、问题背景与伴随法求解框架

已知二维平面应力试样在单轴拉伸载荷下的全场位移观测 $U_{\text{obs}}$，反演连续分布的节点杨氏模量向量 $E$，使正演位移 $u(E)$ 与观测位移的归一化残差最小：

$$J(E) = \frac{\|u(E) - U_{\text{obs}}\|_2^2}{2\,\|U_{\text{obs}}\|_2^2}, \qquad \text{s.t. } K(E)\,u(E) = F$$

如果用有限差分逐节点扰动模量计算梯度，每轮迭代需要求解 $N_{\text{nod}}$ 次有限元正问题，在 $100 \times 100$ 网格上完全不可行。采用**伴随状态法（Adjoint Method）**后，每次梯度计算只需 **1 次正演 + 1 次伴随求解**：

1. **正演求解**（`FEM_Assemble.m` + `Forward_Solver.m`）：基于 `stenglib` 的快速稀疏组装 `fsparse` 构造全局刚度矩阵 $K$，利用 Cholesky 分解求解 $K u = F$。
2. **伴随方程求解**（`Lambda_Distance.m`）：求解伴随变量（拉格朗日乘子）$\lambda$：
   $$K_{\text{free}}\,\lambda_{\text{free}} = -\frac{u_{\text{free}} - U_{\text{obs,free}}}{\|U_{\text{obs}}\|_2^2}$$
   代码中采用对称正定矩阵的 Cholesky 分解 `decomposition(K(freedof,freedof), 'chol', 'lower') \ delta(freedof,:)` 显著提速。
3. **节点灵敏度组装**（`Get_Grad.m`）：利用单元刚度对节点模量的解析导数 $\partial K_e / \partial E_a$，逐单元计算 $\lambda_e^T (\partial K_e / \partial E_a) u_e$，再通过 MATLAB 内置 `accumarray` 汇总为全局节点梯度向量。

---

## 二、优化算法与步长策略的四阶段演进

仓库中保留了从基础版本到稳定版本的四个主入口脚本，清晰反映了数值反演中解决“步长发散、物理边界越界、内存开销”三个核心问题的迭代路径：

| 阶段 | 入口脚本 | 优化变量与约束处理 | 搜索方向 | 步长策略 | 解决的核心痛点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `adjoint_inversion_BFGS.m` | 模量 $E$，硬截断 `[E_min, E_max]` | BFGS 拟牛顿 | 固定单位步长 $\alpha = 1$ | 搭建端到端伴随反演最小原型 |
| 2 | `adjoint_inversion_BFGS_Wolfe.m` | 模量 $E$，硬截断 `[E_min, E_max]` | BFGS 拟牛顿 | Wolfe 线搜索 (`c1=1e-4, c2=0.9`) | 抑制单位步长震荡，保证目标函数充分下降 |
| 3 | `adjoint_inversion_rho_BFGS_Wolfe.m` | 无约束重参数化 $E = E_{\min} + \rho^2$ | BFGS / DFP 拟牛顿 | Wolfe 线搜索（$\rho$ 空间） | 消除硬截断造成的梯度不连续与曲率失真 |
| 4 | `adjoint_inversion_rho_CG.m` | 无约束重参数化 $E = E_{\min} + \rho^2$ | Fletcher–Reeves 非线性 CG | CG 线搜索 | 消除 $O(N^2)$ 稠密逆 Hessian 矩阵内存瓶颈 |

---

## 三、核心数值工程细节

### 1. 为什么必须引入 Wolfe 线搜索？

在阶段 1 中直接采用 $E_{k+1} = E_k - H_k g_k$（固定步长 $\alpha = 1$）时，反问题初值远离真解阶段很容易一步跨过谷底甚至产生负模量。引入 `Wolfe_Line_Search_rho.m` 后，步长 $\alpha$ 需同时满足两条 Wolfe 条件：

* **Armijo 充分下降条件**（防止步长过大导致目标函数上升）：
  $$J(\rho_k + \alpha d_k) \le J(\rho_k) + c_1 \alpha\, g_k^T d_k \qquad (c_1 = 10^{-4})$$
* **曲率条件**（防止步长过小导致停滞，并确保 BFGS 满足 $d_k^T y_k > 0$ 正定性）：
  $$g(\rho_k + \alpha d_k)^T d_k \ge c_2\, g_k^T d_k \qquad (c_2 = 0.9)$$

代码采用简洁的自适应倍增/折半步长调控策略：

```matlab
if tarFun_next > tarFun + c1 * alpha * (grad' * dk)
    alpha = alpha / 2;          % 未满足充分下降，回退折半
elseif grad_next' * dk < c2 * (grad' * dk)
    alpha = alpha * 2;          % 步长过保守，尝试倍增
else
    success = true;
    break;
end
```

### 2. 变量重参数化：$E = E_{\min} + \rho^2$ 替代硬截断

杨氏模量必须严格为正（$E \ge E_{\min} > 0$），否则刚度矩阵 $K$ 失去正定性导致 Cholesky 分解失败。

* **硬截断的弊端**：在阶段 1/2 中直接将越界节点强制置为 `E_min` 或 `E_max`，会破坏实际更新步长 $s_k = E_{k+1} - E_k$ 与梯度差 $y_k = g_{k+1} - g_k$ 之间的拟牛顿割线关系，容易导致 BFGS 逆 Hessian 矩阵 $H_k$ 退化。
* **光滑重参数化**：阶段 3/4 引入无约束变量 $\rho$，令 $E = E_{\min} + \rho^2$。由链式法则直接得到 $\rho$ 空间的精确梯度：

```matlab
Evec_next = E_min + rho_next.^2;
grad_next = 2 * Get_Grad(femInfo, nextLambda, U_next) .* rho_next;
```

这一变换天然保证模量下界且处处光滑可微，使无约束 BFGS / CG 与 Wolfe 线搜索能够稳定收敛至 $J < 10^{-9}$。

### 3. BFGS 拟牛顿与非线性共轭梯度（CG）的权衡

* **BFGS（`adjoint_inversion_rho_BFGS_Wolfe.m`）**：维护逆 Hessian 近似矩阵 $H \in \mathbb{R}^{N \times N}$：
  ```matlab
  H = H + (1 + y_k'*H*y_k/(dk'*y_k)) * (dk*dk')/(dk'*y_k) ...
        - (dk*y_k'*H + H*y_k*dk')/(dk'*y_k);
  ```
  在中小规模网格（如 $40 \times 40$，$N = 1681$）下收敛速度快、迭代步数少；代码中也保留了 DFP 与 BFGS 的公式对照注释便于切换验证。
* **非线性共轭梯度（`adjoint_inversion_rho_CG.m`）**：仅需保存上一步梯度与搜索方向，通过 Fletcher–Reeves 系数 $\beta_k = (g_{k+1}^T g_{k+1}) / (g_k^T g_k)$ 更新共轭方向，空间复杂度从 $O(N^2)$ 降至 $O(N)$，更适合大规模高分辨率网格，也为后续迁移到 Python/SciPy 的 `L-BFGS-B`（见 `FE-GIN/asm_log`）奠定了算法验证基础。

---

## 四、调试与工程经验小结

* **稀疏组装与分解提速**：有限元反演的 90% 以上耗时在正演与伴随求解，使用 `fsparse` 替代原生 `sparse` 组装、使用 Cholesky 分解替代通用 `\` 求解器，能显著缩短每次线搜索试探的耗时。
* **目标函数归一化**：将位移残差除以 `U'*U` 进行归一化后，目标函数与梯度量级不再随外载大小剧烈变化，Wolfe 参数（`alpha0 = 1, c1 = 1e-4, c2 = 0.9`）在不同算例间更具通用性。
* **从原型到生产**：在 MATLAB 中跑通灵敏度推导、重参数化与线搜索逻辑后，后续在 `FE-GIN` 与 `Adjoint-InvFGM` 中进一步演进为对数模量空间 $\ln E$ + Tikhonov 正则化 + `L-BFGS-B` 的 Python 工程化求解器。
