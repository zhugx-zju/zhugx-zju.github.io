# Abaqus Fortran UEL 二次开发与批量仿真数据流水线笔记（CHTC）

**对应仓库**：[`zhugx-zju/CHTC`](https://github.com/zhugx-zju/CHTC)  
**关联论文**：*Continuous high-throughput characterization of mechanical properties via deep learning*, *International Journal of Mechanical Sciences*, 291–292, 110137 (2025)  
**核心技术栈**：Fortran（Abaqus UEL）· Python（Abaqus Scripting / `odbAccess` / NumPy）· 自动化批量建模、提交与后处理

> 💡 **【文档定位】** 本文总结 `CHTC` 仓库中面向梯度材料深度学习数据集构建的 CAE 自动化工程方案，完整覆盖 **Fortran 用户单元（UEL）开发、标准 `.inp` 文件自动改写、多任务并发提交与异常监控、以及 `.odb` 全场位移批量提取与可视化回写**。

---

## 一、工程背景：为什么需要 UEL + 自动化流水线？

在连续梯度材料（FGM）的高通量表征研究中，神经网络训练需要成百上千组不同杨氏模量空间分布 $E(x,y)$ 对应的全场位移数据。直接使用 Abaqus 内置常规单元（如 `CPS4`）存在两个限制：

1. **材料连续梯度表征精度受限**：常规单元只能在单元级或通过温度场近似赋予分段常数模量，难以在粗网格上精确表达单元内部连续变化的弹性模量。
2. **手动前处理与后处理不可扩展**：逐个在 Abaqus/CAE 界面修改参数、提交作业并导出位移场，既耗时又极易出错。

为此，`CHTC` 构建了一套全自动化的 **“Fortran UEL 求解 + Python 脚本驱动”** 数据生产流水线。

```text
标准 CPS4 模板 (.inp)
  │
  ├──[1. GFE/abqinp.py · Uelinp.ToUel / BatchInp]
  │     自动替换为 *User element (U24)，注入每组样本的 PROPS / JPROPS
  │     生成 Batch/1/1.inp ... Batch/N/N.inp
  │
  ├──[2. API/API_3_Abaqus_Job.py + AbaqusInfo/UEL_Exy.for]
  │     按并发窗口（如每批 15 个任务）调用 Abaqus + Fortran UEL 求解
  │     自动等待完成并记录 ABORTED 异常任务
  │
  └──[3. API/API_11_Read_Odb.py · GFE/odbinfo.py]
        通过 odbAccess 批量读取 .odb 末帧节点位移 U
        重排为 [Batch_Num, nodsy, nodsx, 2] 并保存为 NumPy (.npy) 数据集
```

---

## 二、核心模块与工程实现

### 1. Fortran UEL 等参梯度单元开发（`AbaqusInfo/UEL_Exy.for`）

自定义用户单元类型为 4 节点二维平面应力等参梯度单元（`type=U24`，`NDOFEL=8`，`NSVARS=32`），核心求解逻辑如下：

* **参数传递机制**：通过 `.inp` 中的 `PROPS` 接收浮点材料参数（如指数梯度参数 $\alpha, \beta$ 与泊松比 $\nu$），通过 `JPROPS` 接收整型控制参数（总单元数 `NELE` 与当前批号 `num`）。
* **单元内连续模量插值**：先计算单元 4 个节点的模量 $E_a = E_0 \exp(\alpha x_a + \beta y_a)$，再在 2×2 高斯积分点上通过形函数插值得到高斯点模量 `Ele = matmul(N_i, E)`，实现单元内部的连续梯度刚度积分。
* **刚度矩阵与残差回传**：按 Abaqus UEL 规范组装单元刚度矩阵 `AMATRX` 和右端项 `RHS`：
  ```fortran
  AMATRX(1:NDOFEL,1:NDOFEL) = AMATRX(1:NDOFEL,1:NDOFEL) + &
      w(iGauss)*detJ*thickness*matmul(transpose(B), matmul(Dele, B))
  ...
  RHS(1:NDOFEL,1) = RHS(1:NDOFEL,1) - matmul(AMATRX, U)
  ```
* **自定义场变量输出**：Abaqus 默认不直接绘制 UEL 内部积分点的应力/应变云图，子程序将 4 个高斯点的应变与应力写入状态变量 `SVARS(1:32)`，并支持导出 `.ueldat` 文本及 `Strain.bin` / `Stress.bin` 二进制文件供后续校验与可视化。

### 2. 标准 `.inp` 自动改写与批量生成（`GFE/abqinp.py`）

为了避免手工维护上千份复杂网格 `.inp`，`Uelinp` 类以 Abaqus/CAE 导出的标准 `CPS4` 输入文件为模板，自动完成 UEL 转换：

1. 自动解析 `*Nset, nset=Set-1, generate` 前的末行单元编号，提取网格总单元数 `nEl` 并写入 `JPROPS`。
2. 在 `*Element, type=CPS4` 处插入用户单元声明与自由度定义：
   ```text
   *User element, nodes=4, type=U24, Iproperties=2, properties=4, coordinates=2, variables=32
   1,2
   *Element, type=U24
   ```
3. 在 `*End Part` 前注入 `*Uel property, elset=Set-1` 及对应参数行，同时自动剔除原 `CPS4` 遗留的 `*Solid section`、`*Material`、`*Elastic` 关键字，防止 Abaqus 解析冲突。
4. `BatchInp()` 按设定随机种子批量生成不同梯度参数的独立算例文件夹（`Batch/1/`, `Batch/2/`, ...），保证各任务工作目录互不干扰。

### 3. 批量作业并发调度与容错（`API/API_3_Abaqus_Job.py`）

在 Abaqus/CAE Python 环境中，直接一次性无限制提交数百个作业会导致许可证耗尽或内存溢出。代码采用**分批并发窗口**控制提交节奏：

```python
job_list = []
broken_list = []
for i in range(Batch_Num):
    if i != 0 and i % 15 == 0:
        for job in job_list:
            mdb.jobs[job].waitForCompletion()
            if mdb.jobs[job].status == ABORTED:
                broken_list.append(int(job))
            del mdb.jobs[job]
        job_list = []
    job_list.append(str(i + 1))
    RunJob(i, BatchDir, subroutine, cpus)
```

每提交 15 个作业后阻塞等待该批次全部结束，自动收集状态为 `ABORTED` 的失败编号到 `broken_list`，并及时 `del mdb.jobs[job]` 释放内存句柄，确保大批量数据生成稳定跑完。

### 4. `.odb` 全场位移批量提取与云图回写（`GFE/odbinfo.py`、`API_11_Read_Odb.py`）

* **直接导出深度学习张量**：`BatchDisp()` 遍历各算例目录，调用 `odbAccess.openOdb()` 读取 `Step-1` 末帧的节点位移 `fieldOutputs['U']`，利用 `zip(*...)` 高效解包并重排为 `[Batch_Num, nodsy, nodsx, 2]`（供 CNN/U-Net 直接读取）与 `[2*nNods, Batch_Num]`（供有限元矩阵运算校验），最终以 `np.save` 持久化。
* **UEL 结果可视化回写**：针对 Abaqus 无法直接渲染 UEL 网格云图的痛点，`odbinfo.py` 提供了 `DispFrameValue()`、`AddUELData()` 与 `AddBinData()` 工具函数，可将 UEL 算出的位移（`UEL_U`）及二进制应力/应变数据注入同网格的 `CPS4` 空壳 `.odb` 中，从而在 Abaqus/Viewer 中正常查看变形云图并与解析/常规网格结果交叉验证。

---

## 三、工程踩坑与经验总结

* **UEL 与常规网格一致性校验**：仓库 `API_5` ~ `API_8` 专门编写了刚度矩阵提取（`API_5_Get_SM.py`）、节点力提取（`API_6_Get_Force.py`）及校验脚本（`API_7_Check_Stiff.py`、`API_8_Check_Force.py`），在批量生成数据前先在均匀/简单梯度算例上逐项比对 UEL 与 `CPS4` 的刚度、反力与位移，避免带着单元实现 Bug 跑出整批无效数据。
* **工作目录隔离**：Fortran UEL 读写辅助文件及 Abaqus 生成临时锁文件（`.lck`）时容易产生路径冲突，为每个样本分配独立子目录（`Batch/<id>/`）并在脚本中 `os.chdir()` 切换目录，是保证并发提交稳定的关键。
* **路径解耦建议**：开源复用或迁移到新机器时，建议将 `UEL_Exy.for` 中的输出根目录与 `API_*.py` 中的相对路径统一通过环境变量或配置文件传入，减少硬编码路径修改成本。
