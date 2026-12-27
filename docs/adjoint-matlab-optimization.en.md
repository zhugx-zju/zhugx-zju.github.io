# Numerical Optimization & Step-Size Control for Adjoint Inversion (adjoint-method-Matlab)

**Repository**: [`zhugx-zju/adjoint-method-Matlab`](https://github.com/zhugx-zju/adjoint-method-Matlab)  
**Tech Stack**: MATLAB · Isoparametric Graded Finite Elements (IGFE) · Adjoint Sensitivity Analysis · BFGS / DFP / Nonlinear Conjugate Gradient (CG) · Wolfe Line Search

> **Scope**: Based on the four progressive driver scripts and core solver modules (`Lambda_Distance.m`, `Get_Grad.m`, `Wolfe_Line_Search_rho.m`), this note documents how step overshoot, positivity constraints, and dense Hessian memory limits were addressed systematically in MATLAB.

---

## 1. Adjoint Sensitivity Framework

Given full-field displacement observations $U_{\text{obs}}$ of a 2D plane-stress FGM specimen under uniaxial tension, we invert the nodal Young's modulus vector $E$ by minimizing the normalized displacement misfit:

$$J(E) = \frac{\|u(E) - U_{\text{obs}}\|_2^2}{2\,\|U_{\text{obs}}\|_2^2}, \qquad \text{s.t. } K(E)\,u(E) = F$$

Using the **adjoint-state method**, each gradient evaluation requires only **one forward solve + one adjoint solve** regardless of mesh size:

1. **Forward solve** (`FEM_Assemble.m` + `Forward_Solver.m`): Fast sparse assembly via `stenglib`'s `fsparse` followed by Cholesky factorization of $K$.
2. **Adjoint solve** (`Lambda_Distance.m`): Solves $K_{\text{free}}\,\lambda_{\text{free}} = -(u_{\text{free}} - U_{\text{obs,free}}) / \|U_{\text{obs}}\|_2^2$ via `decomposition(K(freedof,freedof), 'chol', 'lower')`.
3. **Nodal gradient assembly** (`Get_Grad.m`): Evaluates element-wise sensitivities $\lambda_e^T (\partial K_e / \partial E_a) u_e$ and accumulates them onto nodes via MATLAB's `accumarray`.

---

## 2. Four-Stage Solver Evolution

| Stage | Entry Script | Parameterization | Search Direction | Step-Size Strategy | Problem Solved |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `adjoint_inversion_BFGS.m` | Direct $E$ + clamping `[E_min, E_max]` | BFGS | Fixed unit step $\alpha = 1$ | End-to-end adjoint inversion baseline |
| 2 | `adjoint_inversion_BFGS_Wolfe.m` | Direct $E$ + clamping `[E_min, E_max]` | BFGS | Wolfe line search (`c1=1e-4, c2=0.9`) | Prevents step overshoot and ensures descent |
| 3 | `adjoint_inversion_rho_BFGS_Wolfe.m` | Smooth $E = E_{\min} + \rho^2$ | BFGS / DFP | Wolfe line search in $\rho$-space | Eliminates hard-clipping curvature distortion |
| 4 | `adjoint_inversion_rho_CG.m` | Smooth $E = E_{\min} + \rho^2$ | Fletcher–Reeves CG | CG line search | Removes $O(N^2)$ dense inverse-Hessian memory cost |

---

## 3. Core Numerical Details

### 3.1 Wolfe Line-Search Step-Size Control

With a fixed unit step $E_{k+1} = E_k - H_k g_k$, early iterations easily overshoot or produce negative moduli. `Wolfe_Line_Search_rho.m` enforces both the **Armijo sufficient-decrease condition** ($c_1 = 10^{-4}$) and the **curvature condition** ($c_2 = 0.9$, ensuring $d_k^T y_k > 0$ for positive-definite BFGS updates) via adaptive halving/doubling of $\alpha$:

```matlab
if tarFun_next > tarFun + c1 * alpha * (grad' * dk)
    alpha = alpha / 2;          % Backtrack when Armijo fails
elseif grad_next' * dk < c2 * (grad' * dk)
    alpha = alpha * 2;          % Expand when curvature is too conservative
else
    success = true;
    break;
end
```

### 3.2 Smooth Reparameterization: $E = E_{\min} + \rho^2$ vs. Hard Clamping

Young's modulus must stay strictly positive ($E \ge E_{\min} > 0$) so $K$ remains positive definite for Cholesky factorization. Hard box-clamping corrupts the quasi-Newton secant pair $(s_k, y_k)$, degrading $H_k$. Stages 3–4 map to an unconstrained variable $\rho$ via $E = E_{\min} + \rho^2$, yielding smooth chain-rule gradients and stable convergence down to $J < 10^{-9}$:

```matlab
Evec_next = E_min + rho_next.^2;
grad_next = 2 * Get_Grad(femInfo, nextLambda, U_next) .* rho_next;
```

### 3.3 BFGS Quasi-Newton vs. Nonlinear Conjugate Gradient (CG)

* **BFGS (`adjoint_inversion_rho_BFGS_Wolfe.m`)**: Maintains a dense inverse-Hessian approximation $H \in \mathbb{R}^{N \times N}$ (with DFP kept alongside for comparison), achieving fast convergence on medium meshes (e.g., $40 \times 40$, $N = 1681$):
  ```matlab
  H = H + (1 + y_k'*H*y_k/(dk'*y_k)) * (dk*dk')/(dk'*y_k) ...
        - (dk*y_k'*H + H*y_k*dk')/(dk'*y_k);
  ```
* **Nonlinear CG (`adjoint_inversion_rho_CG.m`)**: Stores only the previous gradient and search direction via Fletcher–Reeves updates $\beta_k = (g_{k+1}^T g_{k+1}) / (g_k^T g_k)$, reducing memory from $O(N^2)$ to $O(N)$ and paving the way for the subsequent Python/SciPy log-modulus `L-BFGS-B` solver in `FE-GIN/asm_log`.

---

## 4. Engineering Takeaways

* **Sparse assembly & Cholesky speedup**: Over 90% of runtime is spent in forward/adjoint solves; replacing built-in `sparse` with `fsparse` and using Cholesky decomposition drastically speeds up line-search trials.
* **Objective normalization**: Dividing displacement misfit by `U'*U` makes objective and gradient magnitudes load-independent, allowing consistent Wolfe parameters (`alpha0 = 1, c1 = 1e-4, c2 = 0.9`) across cases.
* **Prototype to production**: Validating sensitivities, reparameterization, and line-search behavior in MATLAB directly informed the production Python solver using $\ln E$ + Tikhonov regularization + `L-BFGS-B`.
