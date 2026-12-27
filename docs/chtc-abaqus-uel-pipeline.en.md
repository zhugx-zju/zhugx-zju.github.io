# Abaqus Fortran UEL Development & Batch Simulation Pipeline (CHTC)

**Repository**: [`zhugx-zju/CHTC`](https://github.com/zhugx-zju/CHTC)  
**Associated Paper**: *Continuous high-throughput characterization of mechanical properties via deep learning*, *International Journal of Mechanical Sciences*, 291–292, 110137 (2025)  
**Tech Stack**: Fortran (Abaqus UEL) · Python (Abaqus Scripting / `odbAccess` / NumPy) · Automated Batch Modeling, Submission & Postprocessing

> **Scope**: Distills `AbaqusInfo/UEL_Exy.for`, `GFE/abqinp.py`, `GFE/odbinfo.py`, and the `API/` automation scripts in `CHTC` into a reusable blueprint for CAE-driven scientific machine learning datasets.

---

## 1. Motivation & Pipeline Overview

Training deep learning models for functionally graded materials requires hundreds to thousands of full-field displacement samples under varying modulus distributions $E(x,y)$. Built-in Abaqus elements (e.g., `CPS4`) represent properties piecewise-constantly per element and manual GUI workflows do not scale. `CHTC` combines a custom Fortran isoparametric graded user element (UEL) with Python scripting to automate the full pipeline:

```text
Standard CPS4 Template (.inp)
  │
  ├──[1. GFE/abqinp.py · Uelinp.ToUel / BatchInp]
  │     Rewrite to *User element (U24), inject per-sample PROPS / JPROPS
  │     Generate isolated Batch/1/1.inp ... Batch/N/N.inp
  │
  ├──[2. API/API_3_Abaqus_Job.py + AbaqusInfo/UEL_Exy.for]
  │     Submit Abaqus + Fortran UEL jobs in concurrency windows (15 jobs/wave)
  │     Wait for completion & log ABORTED jobs to broken_list
  │
  └──[3. API/API_11_Read_Odb.py · GFE/odbinfo.py]
        Read final-frame nodal displacements U via odbAccess
        Reshape to [Batch_Num, nodsy, nodsx, 2] & export NumPy (.npy)
```

---

## 2. Core Modules & Implementation

### 2.1 Fortran UEL Isoparametric Graded Element (`AbaqusInfo/UEL_Exy.for`)

Implements a 4-node 2D plane-stress graded element (`type=U24`, `NDOFEL=8`, `NSVARS=32`):

* **Parameter passing**: Receives floating-point gradient parameters ($\alpha, \beta, \nu$) via `PROPS` and integer controls (total elements `NELE`, batch ID `num`) via `JPROPS`.
* **Intra-element modulus interpolation**: Evaluates nodal moduli $E_a = E_0 \exp(\alpha x_a + \beta y_a)$ and interpolates to 2×2 Gauss points via `Ele = matmul(N_i, E)` for continuous stiffness integration.
* **Stiffness, RHS & custom outputs**: Assembles `AMATRX` and `RHS` per Abaqus UEL conventions, stores Gauss-point strains/stresses in `SVARS(1:32)`, and exports `.ueldat` / binary files (`Strain.bin`, `Stress.bin`):

```fortran
AMATRX(1:NDOFEL,1:NDOFEL) = AMATRX(1:NDOFEL,1:NDOFEL) + &
    w(iGauss)*detJ*thickness*matmul(transpose(B), matmul(Dele, B))
...
RHS(1:NDOFEL,1) = RHS(1:NDOFEL,1) - matmul(AMATRX, U)
```

### 2.2 Automated `.inp` Rewriting & Batch Generation (`GFE/abqinp.py`)

Starting from a standard `CPS4` Abaqus/CAE input template, `Uelinp.ToUel()` parses element count `nEl`, injects `*User element` (`U24`) and `*Uel property`, strips conflicting `*Solid section` / `*Material` / `*Elastic` cards, and `BatchInp()` generates isolated parameterized subdirectories (`Batch/1/`, `Batch/2/`, ...):

```text
*User element, nodes=4, type=U24, Iproperties=2, properties=4, coordinates=2, variables=32
1,2
*Element, type=U24
```

### 2.3 Concurrency-Controlled Job Submission (`API/API_3_Abaqus_Job.py`)

Submitting hundreds of Abaqus jobs simultaneously exhausts licenses and memory. The runner submits jobs in controlled waves of 15, blocks on `waitForCompletion()`, records any `ABORTED` jobs into `broken_list`, and cleans up job handles:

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

### 2.4 Batch `.odb` Extraction & Visualization Back-Injection (`GFE/odbinfo.py`)

* **Direct tensor export**: `BatchDisp()` opens each `.odb` via `odbAccess.openOdb()`, extracts final-frame nodal displacements `U`, reshapes into `[Batch_Num, nodsy, nodsx, 2]` and `[2*nNods, Batch_Num]`, and saves `.npy` arrays ready for PyTorch.
* **UEL contour visualization**: Since Abaqus/Viewer cannot natively contour UEL integration-point fields, `DispFrameValue()`, `AddUELData()`, and `AddBinData()` inject UEL displacements and binary stress/strain fields into a matching dummy `CPS4` `.odb` for visual inspection.

---

## 3. Verification & Engineering Pitfalls

* **Stiffness & force verification before batching**: Scripts `API_5`–`API_8` extract global stiffness matrices and nodal forces to verify UEL output against standard `CPS4` on benchmark cases before launching large sweeps.
* **Working-directory isolation**: Assigning each sample its own directory (`Batch/<id>/`) prevents `.lck` lockfile and auxiliary Fortran I/O collisions during concurrent runs.
* **Portability**: When migrating across machines, externalize the UEL output root path and script paths via environment variables or a config file.
