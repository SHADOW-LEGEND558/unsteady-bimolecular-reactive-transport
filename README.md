# 2D Unsteady Advection-Diffusion-Reaction Solver

A modular, finite-volume 2D Computational Fluid Dynamics (CFD) solver for unsteady multi-species scalar transport ($\bar{\phi}_A, \bar{\phi}_B, \bar{\phi}_C$) in Python. Uses a uniform grid mesh with Finite Volume Method to solve the problem with multiple supported time-integration schemes.

## Simulation Preview

<p align="center">
  <img src="Results/demo_simulation.gif" alt="Simulation Preview" width="700">
</p>

## Problem Domain & Boundary Conditions

<p align="center">
  <img src="Results/Domain.png" alt="Computational Domain and Boundary Conditions" width="700">
</p>

---

## Features

* **Data Container:** `SimulationData` encapsulates domain geometry, structured Cartesian grids, dimensionless numbers ($Pe, Da$), boundary conditions, and arbitrary 2D velocity fields (callable functions or NumPy arrays).
* **Flexible Spatial Discretization:** Sparse discrete operators supporting both first-order **Upwind** and second-order **Central Differencing (CDS)** schemes.
* **Modular Time Integration:**
  * `Scheme1Solver`: Implicit time integration for advection and diffusion with explicit reaction treatment.
  * `Scheme2Solver`: IMEX scheme combining 3rd-order Adams-Bashforth (AB3) for explicit advection/reaction with implicit diffusion.
* **Built-in Post-Processing & Diagnostics:** Tools for computing global reaction rates ($R_g$), total product mass ($M_C$), multi-time species contour plots, and transient `.gif`/`.mp4` animations.

$$R_g(\bar{t}) = \int_{0}^{1} \int_{0}^{\bar{L}} \left(\bar{\phi}_A \bar{\phi}_B\right) d\bar{x} \, d\bar{y}$$

$$M_C(\bar{t}) = \int_{0}^{1} \int_{0}^{\bar{L}} \bar{\phi}_C \, d\bar{x} \, d\bar{y}$$

---

## Governing Equations

The solver models the dimensionless transport of two reactants ($\bar{\phi}_A, \bar{\phi}_B$) forming a product ($\bar{\phi}_C$) via an irreversible second-order reaction:

$$\frac{\partial \bar{\phi}_A}{\partial \bar{t}} + \nabla \cdot (\bar{\mathbf{u}} \bar{\phi}_A) = \frac{1}{Pe} \nabla^2 \bar{\phi}_A - Da \, \bar{\phi}_A \bar{\phi}_B$$

$$\frac{\partial \bar{\phi}_B}{\partial \bar{t}} + \nabla \cdot (\bar{\mathbf{u}} \bar{\phi}_B) = \frac{1}{Pe} \nabla^2 \bar{\phi}_B - Da \, \bar{\phi}_A \bar{\phi}_B$$

$$\frac{\partial \bar{\phi}_C}{\partial \bar{t}} + \nabla \cdot (\bar{\mathbf{u}} \bar{\phi}_C) = \frac{1}{Pe} \nabla^2 \bar{\phi}_C + Da \, \bar{\phi}_A \bar{\phi}_B$$

where $Pe$ is the Péclet number and $Da$ is the Damköhler number.

---

## Project Structure

```text
├── Results/
│   ├── Plots/                  # Contour plots and global metrics figures
│   ├── Video/                  # Rendered flow and reaction animations
│   └── demo_simulation.gif     
├── src/
│   ├── Solver.py               # Core SimulationData dataclass, operators, BaseSolver, and factory
│   ├── Run_File.py             # Driver script for running simulations, parameter sweeps, and post-processing
│   └── Mesh_Independence_5.py  # Grid convergence and mesh independence verification
├── LICENSE                     # Apache License 2.0
└── README.md                   # Project documentation
```

---

## Installation

Clone the repository and install the required scientific Python dependencies:

```bash
git clone https://github.com/SHADOW-LEGEND558/unsteady-bimolecular-reactive-transport.git
cd unsteady-bimolecular-reactive-transport
pip install numpy scipy matplotlib
```

*(Optional: Install `ffmpeg` if exporting transient animations to `.mp4` format.)*

---

## Quick Start

Configure a plane Poiseuille flow simulation ($\bar{u}(\bar{y}) = \bar{y}(1 - \bar{y}), \bar{v} = 0$) and run the solver using the `create_solver` factory:

```python
import numpy as np
from cfd_solver import SimulationData, create_solver
from post_processing import compute_global_metrics, plot_species_contours

# 1. Define simulation parameters and velocity field
data = SimulationData(
    Lx=5.0,
    Ly=1.0,
    Nx=100,
    Ny=40,
    Pe=10.0,
    Da=1.0,
    dt=0.005,
    t_final=25.0,
    u_func=lambda X, Y: Y * (1.0 - Y),
    v_func=lambda X, Y: np.zeros_like(X),
    time_scheme="scheme1",   # Options: "scheme1" (Implicit), "scheme2" (IMEX AB3)
    conv_scheme="upwind",    # Options: "upwind", "central" ("cds")
)

# 2. Instantiate and run the solver
solver = create_solver(data)
results = solver.solve_all()

# 3. Compute integral metrics and visualize results
time, Rg, Mc = compute_global_metrics(results, data)
plot_species_contours(results, target_times=(1.0, 5.0, 20.0), save_path="contours.png")
```

---

## Numerical Guidelines

* **Grid Resolution & Cell Péclet Criterion:** When using Central Differencing (`conv_scheme="central"`), ensure the cell Péclet number satisfies $Pe_{\Delta x} = \bar{u}_{\max} Pe \, \Delta \bar{x} < 2$ to avoid non-physical spatial oscillations. For $`\text{Pe} \le 100`$ on $`\bar{L}_x = 5`$, $`N_x = 100`$, $`N_y = 40`$ ($`\Delta \bar{x} = 0.05`$) keeps $`\text{Pe}_{\Delta x} \le 1.25`$.
* **Advective Transit Time:** For plane Poiseuille flow ($`\bar{u}_{\max} = 0.25`$) over $`\bar{L}_x = 5`$, the characteristic channel residence time is $`\bar{t}_{\text{adv}} = 20`$. Setting $`t_{\text{final}} \ge 25.0`$ captures both transient startup and steady-state development.
* **Mesh Independence Logic:** The mesh independence is determined by calculating the percentage change of a parameter in the domain for increasing spatial and temporal resolution until it is less than the prescribed tolerance. This is done seperately for each x,y and time dimension to ensure grid independence in all dimensions. The chosen parameter is the global reaction rate $R_g$. 

---
