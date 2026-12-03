# 2D Unsteady Advection-Diffusion-Reaction Solver

A modular, finite-volume 2D Computational Fluid Dynamics (CFD) solver for unsteady multi-species scalar transport ($\bar{\phi}_A, \bar{\phi}_B, \bar{\phi}_C$) in Python. Built around **SOLID** object-oriented design principles, the solver decouples problem configuration, spatial discretization, and time integration to support clean parameter sweeps and post-processing.

---

## Features

* **Problem-Agnostic Data Container:** `SimulationData` encapsulates domain geometry, structured Cartesian grids, dimensionless numbers ($Pe, Da$), boundary conditions, and arbitrary 2D velocity fields (callable functions or NumPy arrays).
* **Flexible Spatial Discretization:** Sparse discrete operators supporting both first-order **Upwind** and second-order **Central Differencing (CDS)** schemes.
* **Modular Time Integration:**
  * `Scheme1Solver`: Implicit time integration for advection and diffusion with explicit reaction treatment.
  * `Scheme2Solver`: IMEX scheme combining 3rd-order Adams-Bashforth (AB3) for explicit advection/reaction with implicit diffusion.
* **Built-in Post-Processing & Diagnostics:** Tools for computing global reaction rates ($R_g$), total product mass ($M_C$), multi-time species contour plots, and transient `.gif`/`.mp4` animations.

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
├── cfd_solver.py          # Core SimulationData dataclass, operators, BaseSolver, and factory
├── post_processing.py     # Contour plotting, parameter sweeps, global metrics, and animations
├── main.py                # Driver script for running simulations and sweeps
└── README.md
```

---

## Installation

Clone the repository and install the required scientific Python dependencies:

```bash
git clone https://github.com/your-username/2d-adr-cfd-solver.git
cd 2d-adr-cfd-solver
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

* **Grid Resolution & Cell Péclet Criterion:** When using Central Differencing (`conv_scheme="central"`), ensure the cell Péclet number satisfies $Pe_{\Delta x} = \bar{u}_{\max} Pe \, \Delta \bar{x} < 2$ to avoid non-physical spatial oscillations. For $Pe \le 100$ on $\bar{L}_x = 5$, $N_x = 100, N_y = 40$ ($\Delta \bar{x} = 0.05$) keeps $Pe_{\Delta x} \le 1.25$.
* **Advective Transit Time:** For plane Poiseuille flow ($\bar{u}_{\max} = 0.25$) over $\bar{L}_x = 5$, the characteristic channel residence time is $\bar{t}_{\text{adv}} = 20$. Setting `t_final >= 25.0` captures both transient startup and steady-state development.

---

## Roadmap

* [ ] Extend `BaseSolver` to a `NavierStokesProjectionSolver` using a fractional-step projection method.
* [ ] Add staggered MAC grid / Rhie-Chow interpolation support for velocity-pressure coupling.
* [ ] Add unit tests covering operator conservation and analytical steady-state limits.