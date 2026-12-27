# PyTorch 有限元弱形式批量向量化与解析梯度反传工程笔记（FE-GIN）

**对应仓库**：[`zhugx-zju/FE-GIN`](https://github.com/zhugx-zju/FE-GIN)  
**关联论文**：*Finite-element-guided inversion network for full-field reconstruction of graded modulus distributions*, *International Journal of Mechanical Sciences*, 330, 112126 (2026)  
**核心技术栈**：Python · PyTorch（`einsum` / `scatter_add_` / `scatter_reduce` / 自定义 `backward`）· 2D 平面应力等参梯度有限元（IGFE）

> 💡 **【文档定位】** 本文提炼 `FE-GIN` 仓库中物理约束损失（`igfe_unet/architectures/feminfo.py`、`losses.py` 与 `model/train.py`）的底层工程实现，重点介绍如何在 PyTorch 中以 **mini-batch 批量向量化** 方式组装有限元刚度与残差，并通过**解析梯度直接注入反向传播**兼顾计算效率与数值稳定性。

---

## 一、工程痛点：为什么不能直接把传统 FEM 塞进训练循环？

在物理引导神经网络（FE-GIN）的训练中，U-Net 根据含噪全场位移 `[B, 2, 40, 40]` 预测节点杨氏模量场 `E`（`[B, 40, 40]`），随后需要在每个 mini-batch 中计算有限元平衡方程残差并回传梯度。如果直接按传统有限元方式逐样本组装全局刚度矩阵并依赖自动微分（Autograd），会遇到三个典型瓶颈：

1. **逐样本循环开销大**：对每个 batch 样本和每个单元循环计算 $K_e = \int_{\Omega_e} B^T D(x,y) B\,\mathrm{d}\Omega$ 会严重拖慢 GPU 训练。
2. **全局刚度矩阵显存爆炸**：对 40×40 节点网格（自由度 `nDOF = 3200`），如果显式构造 `[B, 3200, 3200]` 的稠密矩阵，显存与带宽开销极高。
3. **自动微分计算图冗余**：刚度组装与散射累加链路长，如果全程开启 Autograd 保留中间张量，不仅显存占用翻倍，而且物理残差与数据损失量级差异大，容易引发梯度不稳定。

---

## 二、核心架构设计

`FE-GIN` 将有限元几何拓扑与材料参数解耦，在初始化阶段一次性预计算几何不变量，训练阶段仅做高并行度的张量缩并（`einsum`）与无矩阵散射（`scatter_add_` / `scatter_reduce`）。

```text
[初始化阶段 · 仅执行一次]
  网格节点坐标 & 4-Gauss 点形函数 N, dNs, dNt
      └──> 预计算单位模量单元刚度张量 K0: shape [4, nEl, 8, 8]

[训练阶段 · 每个 mini-batch (B)]
  U-Net 输出节点模量 output [B, 40, 40]
      ├──> 1. 节点模量插值到高斯点: GaussE = Eele @ N.T      -> [B, nEl, 4]
      ├──> 2. 批量组装单元刚度: einsum('ijk,kjl->ijl', ...) -> [B, nEl, 8, 8]
      ├──> 3. 局部残差 (LocRes) / 无矩阵全局残差 (GloRes)    -> res_ele [B, nEl, 8, 1]
      ├──> 4. 解析梯度计算: 2 * res_ele^T @ dKdE_a @ u_e    -> grad_all [B, nEl, 4]
      ├──> 5. 散射归约回节点网格: scatter_reduce('sum')      -> grad_phy [B, 40, 40]
      └──> 6. 混合梯度裁剪并注入: output.backward(grad)
```

---

## 三、关键实现细节

### 1. 预计算单位模量刚度张量 `K0`（几何与材料解耦）

在二维平面应力线弹性问题中，泊松比 $\nu = 0.3$ 固定，弹性矩阵可写为 $D(x,y) = E(x,y)\,D_0$。对于 4 节点等参梯度单元（IGFE），单元内模量由节点模量经形函数插值得到 $E(\xi,\eta) = \sum_{a=1}^{4} N_a(\xi,\eta) E_a$。

因此，在 `MeshInfo.get_K0()` 中，只需在 GPU 上预计算每个单元在 4 个高斯点处的单位模量刚度贡献：

$$K_0^{(g, e)} = w_g \det J^{(g,e)}\, (B^{(g,e)})^T D_0 B^{(g,e)} \in \mathbb{R}^{8 \times 8}$$

全部单元堆叠为张量 `K0`，形状为 `[4, nEl, 8, 8]`。训练时只需将网络预测的节点模量映射到高斯点，再通过一次 `torch.einsum` 即可并行得到整个 mini-batch 的全部单元刚度矩阵：

```python
# 1. 节点模量 -> 单元节点 -> 高斯点模量: [B, nEl, 4]
gaussE = sample.get_gauss_modulus(output)  # Eele @ N.T

# 2. 一次 einsum 组装整个 mini-batch 的单元刚度矩阵: [B, nEl, 8, 8]
totK = sample.K0.reshape((4, -1, 64))
Kele = torch.einsum('ijk,kjl->ijl', gaussE, totK).reshape((batch_size, -1, 8, 8))
```

### 2. 局部平衡残差（`LocResloss`）与无矩阵全局残差（`GloResloss`）

仓库同时实现了两种弱形式平衡损失（分别对应论文中的 `LE-M/LM-M` 与 `GE-M/GM-M`）：

* **局部单元平衡残差（`LocResloss`）**：直接计算每个单元的内力与单元等效节点力之差 $r_e = K_e u_e - f_e$，全过程完全在单元维度 `[B, nEl, 8, 1]` 并行，无需跨单元通信。
* **全局节点平衡残差（`GloResloss`）**：若直接构造全局刚度矩阵 $K \in \mathbb{R}^{B \times n_{\text{DOF}} \times n_{\text{DOF}}}$ 开销巨大。代码采用**无矩阵（Matrix-free）策略**：先在单元层计算 $K_e u_e$，再按单元自由度索引 `cMat` 用 `scatter_add_` 直接累加得到全局内力向量 `Ku_global`（形状仅 `[B, nDOF]`）：

```python
# 单元内力: [B, nEl, 8, 1]
Ku_ele = Kele @ dof_ele

# 无矩阵组装全局 K @ u: [B, nDOF]
cMat_idx = torch.from_numpy(sample.cMat.flatten() - 1).long().to(output.device)
Ku_global = torch.zeros(batch_size, sample.nDOF, device=output.device)
Ku_global.scatter_add_(
    1,
    cMat_idx.unsqueeze(0).expand(batch_size, -1),
    Ku_ele.squeeze(3).reshape(batch_size, -1)
)
res = Ku_global - force
```

这一改动将全局残差计算的显存复杂度从 $O(B \cdot n_{\text{DOF}}^2)$ 降到 $O(B \cdot n_{\text{el}} \cdot 8)$。

### 3. 解析梯度推导与自定义反向传播注入

对残差平方损失 $L_{\text{phy}} = \|r\|_2^2$ 关于单元第 $a$ 个节点模量 $E_a^{(e)}$ 求偏导，由于 $K_e$ 关于节点模量呈线性关系：

$$\frac{\partial K_e}{\partial E_a^{(e)}} = \sum_{g=1}^{4} N_a(\xi_g, \eta_g)\, K_0^{(g, e)}, \qquad \frac{\partial L_{\text{phy}}}{\partial E_a^{(e)}} = 2\, r_e^T \left(\frac{\partial K_e}{\partial E_a^{(e)}}\right) u_e$$

在 `MeshInfo.get_ele_grad()` 与 `get_tot_grad()` 中，直接利用 `einsum` 批量算出每个单元 4 个节点的解析梯度，再通过 `scatter_reduce(..., reduce='sum')` 归约回全局节点网格 `[B, 40, 40]`：

```python
# 计算单元刚度对 4 个节点模量的偏导 dKdE_a: [nEl, 8, 8]
dKdE1 = torch.einsum('i,i...->...', N[:, 0], K0)
# ... dKdE2, dKdE3, dKdE4 同理

# 批量解析梯度: [B, nEl]
gradE1 = 2 * (torch.einsum('ijkl,jlm->ijkm', res_ele.transpose(2, 3), dKdE1) @ dof_ele).squeeze(-1).squeeze(-1)

# 散射累加回节点网格: [B, nodesy, nodesx]
grad_all = torch.stack((gradE1, gradE2, gradE3, gradE4), dim=2)
grad = torch.zeros((batch_size * self.nNods), device=device).scatter_reduce(
    0, IDlist, grad_all.reshape(-1), reduce='sum'
).reshape((batch_size, self.nodesy, self.nodesx))
```

在训练循环（`igfe_unet/model/train.py`）中，计算物理损失时显式传入 `output.detach()`，阻断物理侧的自动微分建图，随后将解析梯度与 MSE 梯度按权重 $\gamma$ 线性合并，经梯度范数裁剪后通过 `output.backward(grad)` 注入 U-Net：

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

## 四、工程实践总结

* **显存与速度优势**：预计算 `K0` + 无矩阵 `scatter_add_` + `output.detach()` 解析梯度，使物理损失分支不产生庞大的 Autograd 中间图，能够以大 batch 在单卡 GPU 上高效训练。
* **数值稳定性保障**：物理残差与数据项（MSE）在量级上相差多个数量级（如混合权重 $\gamma$ 可达 $10^4 \sim 10^8$），通过对输出端解析梯度与网络参数梯度执行**双层范数裁剪**，有效避免了训练初期的梯度爆炸。
* **可扩展性**：`MeshInfo` 基类将几何与求导逻辑解耦，既支撑了 `LocRes` / `GloRes` 两种物理损失，也方便横向对比纯数据驱动（`MSE`）、纯物理驱动（`LocResloss` / `GloResloss`）与混合驱动（`LocMixloss` / `GloMixloss`）的含噪鲁棒性。
