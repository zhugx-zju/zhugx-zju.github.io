# PyTorch Vectorized Weak-Form FEM & Analytical Gradients (FE-GIN)

**Repository**: [`zhugx-zju/FE-GIN`](https://github.com/zhugx-zju/FE-GIN)  
**Associated Paper**: *Finite-element-guided inversion network for full-field reconstruction of graded modulus distributions*, *International Journal of Mechanical Sciences*, 330, 112126 (2026)  
**Tech Stack**: Python · PyTorch (`einsum` / `scatter_add_` / `scatter_reduce` / custom `backward`) · 2D Plane-Stress Isoparametric Graded Finite Elements (IGFE)

> **Scope**: These engineering notes distill the physics-loss engine in `igfe_unet/architectures/feminfo.py`, `losses.py`, and `model/train.py`, showing how to assemble weak-form finite element stiffness and residuals in mini-batches on GPU and backpropagate exact analytical gradients without autograd memory blow-up.

---

## 1. Why Naive FEM Fails in Neural Network Training Loops

During FE-GIN training, a U-Net maps noisy full-field displacements `[B, 2, 40, 40]` to a nodal Young's modulus field `E` (`[B, 40, 40]`), after which the finite element equilibrium residual must be evaluated and differentiated for every mini-batch. Naively embedding a standard FEM solver with PyTorch autograd hits three bottlenecks:

1. **Per-sample / per-element loops**: Integrating $K_e = \int_{\Omega_e} B^T D(x,y) B\,\mathrm{d}\Omega$ sequentially across samples and elements severely underutilizes GPU parallelism.
2. **Global stiffness memory explosion**: On a 40×40 nodal mesh (`nDOF = 3200`), materializing a dense batched matrix `[B, 3200, 3200]` consumes excessive VRAM and memory bandwidth.
3. **Autograd tape overhead & scale mismatch**: Tracking autograd graphs through assembly and scatter operations doubles memory usage, while the large scale gap between physics residuals and MSE easily destabilizes gradients.

---

## 2. Core Architecture Overview

`FE-GIN` decouples mesh geometry from material parameters: geometric invariants are precomputed once on GPU at initialization, leaving only high-throughput tensor contractions (`einsum`) and matrix-free scatters (`scatter_add_` / `scatter_reduce`) inside the training loop.

```text
[Initialization · Once on GPU]
  Nodal coordinates & 4-Gauss shape functions N, dNs, dNt
      └──> Precompute unit-modulus element stiffness K0: [4, nEl, 8, 8]

[Training · Every mini-batch (B)]
  U-Net nodal modulus prediction output [B, 40, 40]
      ├──> 1. Nodal-to-Gauss interpolation: GaussE = Eele @ N.T -> [B, nEl, 4]
      ├──> 2. Batched element stiffness: einsum('ijk,kjl->ijl') -> [B, nEl, 8, 8]
      ├──> 3. Local (LocRes) or matrix-free global (GloRes) residual -> res_ele
      ├──> 4. Analytical gradients: 2 * res_ele^T @ dKdE_a @ u_e -> [B, nEl, 4]
      ├──> 5. Nodal scatter reduction: scatter_reduce('sum')     -> [B, 40, 40]
      └──> 6. Hybrid gradient clipping & injection: output.backward(grad)
```

---

## 3. Key Implementation Details

### 3.1 Precomputing the Unit-Modulus Stiffness Tensor `K0`

For 2D plane-stress linear elasticity with fixed Poisson's ratio $\nu = 0.3$, the constitutive matrix factors as $D(x,y) = E(x,y)\,D_0$. In a 4-node isoparametric graded element (IGFE), $E(\xi,\eta) = \sum_{a=1}^{4} N_a(\xi,\eta) E_a$.

Thus `MeshInfo.get_K0()` precomputes the unit-modulus stiffness contribution at all 4 Gauss points once on GPU:

$$K_0^{(g, e)} = w_g \det J^{(g,e)}\, (B^{(g,e)})^T D_0 B^{(g,e)} \in \mathbb{R}^{8 \times 8}$$

Stacked across all elements as `K0` (`[4, nEl, 8, 8]`), a single `torch.einsum` assembles all element stiffness matrices across the entire mini-batch:

```python
# Nodal modulus -> element nodes -> Gauss points: [B, nEl, 4]
gaussE = sample.get_gauss_modulus(output)  # Eele @ N.T

# Batched element stiffness assembly via one einsum: [B, nEl, 8, 8]
totK = sample.K0.reshape((4, -1, 64))
Kele = torch.einsum('ijk,kjl->ijl', gaussE, totK).reshape((batch_size, -1, 8, 8))
```

### 3.2 Local Equilibrium (`LocResloss`) vs. Matrix-Free Global Residual (`GloResloss`)

* **Local element residual (`LocResloss`)**: Evaluates $r_e = K_e u_e - f_e$ purely in element space `[B, nEl, 8, 1]` with zero inter-element communication.
* **Matrix-free global residual (`GloResloss`)**: Instead of assembling a dense `[B, nDOF, nDOF]` global stiffness matrix, computes element internal forces `Ku_ele = Kele @ dof_ele` and scatters them directly into `Ku_global` (`[B, nDOF]`) via `scatter_add_`, cutting memory from $O(B \cdot n_{\text{DOF}}^2)$ to $O(B \cdot n_{\text{el}} \cdot 8)$:

```python
Ku_ele = Kele @ dof_ele  # [B, nEl, 8, 1]
cMat_idx = torch.from_numpy(sample.cMat.flatten() - 1).long().to(output.device)
Ku_global = torch.zeros(batch_size, sample.nDOF, device=output.device)
Ku_global.scatter_add_(
    1,
    cMat_idx.unsqueeze(0).expand(batch_size, -1),
    Ku_ele.squeeze(3).reshape(batch_size, -1)
)
res = Ku_global - force
```

### 3.3 Analytical Gradients & Custom Backward Injection

Because $K_e$ is linear in nodal modulus $E_a^{(e)}$, the exact derivative of $L_{\text{phy}} = \|r\|_2^2$ is:

$$\frac{\partial K_e}{\partial E_a^{(e)}} = \sum_{g=1}^{4} N_a(\xi_g, \eta_g)\, K_0^{(g, e)}, \qquad \frac{\partial L_{\text{phy}}}{\partial E_a^{(e)}} = 2\, r_e^T \left(\frac{\partial K_e}{\partial E_a^{(e)}}\right) u_e$$

`MeshInfo.get_ele_grad()` computes element-node sensitivities via `einsum` and reduces them back onto the nodal grid `[B, 40, 40]` via `scatter_reduce(..., reduce='sum')`:

```python
dKdE1 = torch.einsum('i,i...->...', N[:, 0], K0)  # [nEl, 8, 8]
gradE1 = 2 * (torch.einsum('ijkl,jlm->ijkm', res_ele.transpose(2, 3), dKdE1) @ dof_ele).squeeze(-1).squeeze(-1)

grad_all = torch.stack((gradE1, gradE2, gradE3, gradE4), dim=2)
grad = torch.zeros((batch_size * self.nNods), device=device).scatter_reduce(
    0, IDlist, grad_all.reshape(-1), reduce='sum'
).reshape((batch_size, self.nodesy, self.nodesx))
```

In `igfe_unet/model/train.py`, the physics loss receives `output.detach()` so no autograd graph is built for FEM operations. The analytical physics gradient is linearly combined with the MSE gradient, norm-clipped, and injected directly via `output.backward(grad)`:

```python
loss_phy, grad_phy = LocResloss(output.detach(), dof, force_ele, sample)
grad = grad_mse + gamma * grad_phy

grad_norm = grad.norm()
if grad_norm > 1.0:
    grad = grad / grad_norm
output.backward(grad)
torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
optimizer.step()
```

---

## 4. Engineering Takeaways

* **Memory & throughput**: Precomputed `K0` + matrix-free `scatter_add_` + detached analytical gradients eliminate the FEM autograd tape, enabling large mini-batches on a single GPU.
* **Numerical stability**: Because physics residuals and MSE differ by several orders of magnitude ($\gamma$ up to $10^4\text{--}10^8$), two-stage gradient norm clipping (output gradient + parameter gradient) prevents early-epoch divergence.
* **Clean modularity**: Decoupling geometry and differentiation in `MeshInfo` supports controlled ablations across `MSE`, `LocResloss`, `GloResloss`, `LocMixloss`, and `GloMixloss`.
