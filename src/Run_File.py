import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter, writers
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from Solver import SimulationData, BaseSolver

if "__file__" in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    cwd = os.getcwd()
    BASE_DIR = cwd if os.path.basename(cwd) == "unsteady-bimolecular-reactive-transport" else os.path.join(cwd, "unsteady-bimolecular-reactive-transport")

PLOTS_DIR = os.path.join(BASE_DIR, r"Results\Plots")
VIDS_DIR = os.path.join(BASE_DIR, r"Results\Video")

class Scheme1Solver(BaseSolver):
#Scheme 1: Implicit Advection & Diffusion, Explicit Reaction Source.
    def _matrix_build(self, A_c: sp.csr_matrix, A_d: sp.csr_matrix) -> sp.csr_matrix:
        N = self.data.Nx * self.data.Ny
        I_sp = sp.eye(N, format="csr")
        dt_dV = self.data.dt / self.data.dV
        return (I_sp + dt_dV * (A_c - A_d)).tocsr()
    
    def _compute_source_terms(self, phi_A: np.ndarray, phi_B: np.ndarray):
        """Computes reaction source terms S = (Da / Pe) * phi_A * phi_B."""
        rate = (self.data.Da / self.data.Pe) * (phi_A * phi_B)
        return -rate, -rate, +rate
    
    def _step(self, phi_A, phi_B, phi_C, hist_A=None, hist_B=None, hist_C=None):
        dt_dV = self.data.dt / self.data.dV
        S_A, S_B, S_C = self._compute_source_terms(phi_A, phi_B)
        W_A = phi_A + dt_dV * (self.Q_c_A + self.Q_d_A) + self.data.dt * S_A
        W_B = phi_B + dt_dV * (self.Q_c_B + self.Q_d_B) + self.data.dt * S_B
        W_C = phi_C + dt_dV * (self.Q_c_C + self.Q_d_C) + self.data.dt * S_C

        phi_A_new = spla.spsolve(self.Psi_A, W_A)
        phi_B_new = spla.spsolve(self.Psi_B, W_B)
        phi_C_new = spla.spsolve(self.Psi_C, W_C)

        return phi_A_new, phi_B_new, phi_C_new, [], [], []
    
class Scheme2Solver(BaseSolver):
#Scheme 2: Implicit Diffusion, 3rd-Order Adams-Bashforth (AB3) for Advection & Reaction.
    def _matrix_build(self, A_c: sp.csr_matrix, A_d: sp.csr_matrix) -> sp.csr_matrix:
        N = self.data.Nx * self.data.Ny
        I_sp = sp.eye(N, format="csr")
        dt_dV = self.data.dt / self.data.dV
        return (I_sp - dt_dV * A_d).tocsr()
    
    def _compute_source_terms(self, phi_A: np.ndarray, phi_B: np.ndarray):
        """Computes reaction source terms S = (Da / Pe) * phi_A * phi_B."""
        rate = (self.data.Da / self.data.Pe) * (phi_A * phi_B)
        return -rate, -rate, +rate

    def _step(self, phi_A, phi_B, phi_C, hist_A=None, hist_B=None, hist_C=None):
        dt_dV = self.data.dt / self.data.dV
        dV = self.data.dV

        S_A, S_B, S_C = self._compute_source_terms(phi_A, phi_B)
        F_A = -(self.A_c_A @ phi_A - self.Q_c_A) / dV + S_A
        F_B = -(self.A_c_B @ phi_B - self.Q_c_B) / dV + S_B
        F_C = -(self.A_c_C @ phi_C - self.Q_c_C) / dV + S_C

        if hist_A is None:
            hist_A, hist_B, hist_C = [], [], []

        hist_A.append(F_A)
        hist_B.append(F_B)
        hist_C.append(F_C)

        # AB3 weights (with 1st- and 2nd-order startup steps)
        if len(hist_A) == 1:
            AB_A, AB_B, AB_C = hist_A[-1], hist_B[-1], hist_C[-1]
        elif len(hist_A) == 2:
            AB_A = 1.5 * hist_A[-1] - 0.5 * hist_A[-2]
            AB_B = 1.5 * hist_B[-1] - 0.5 * hist_B[-2]
            AB_C = 1.5 * hist_C[-1] - 0.5 * hist_C[-2]
        else:
            AB_A = (23.0 * hist_A[-1] - 16.0 * hist_A[-2] + 5.0 * hist_A[-3]) / 12.0
            AB_B = (23.0 * hist_B[-1] - 16.0 * hist_B[-2] + 5.0 * hist_B[-3]) / 12.0
            AB_C = (23.0 * hist_C[-1] - 16.0 * hist_C[-2] + 5.0 * hist_C[-3]) / 12.0
            hist_A, hist_B, hist_C = hist_A[-3:], hist_B[-3:], hist_C[-3:]

        W_A = phi_A + dt_dV * self.Q_d_A + self.data.dt * AB_A
        W_B = phi_B + dt_dV * self.Q_d_B + self.data.dt * AB_B
        W_C = phi_C + dt_dV * self.Q_d_C + self.data.dt * AB_C

        phi_A_new = spla.spsolve(self.Psi_A, W_A)
        phi_B_new = spla.spsolve(self.Psi_B, W_B)
        phi_C_new = spla.spsolve(self.Psi_C, W_C)

        return phi_A_new, phi_B_new, phi_C_new, hist_A, hist_B, hist_C

def create_solver(data: SimulationData) -> BaseSolver:
    solvers = {
        "scheme1": Scheme1Solver,
        "scheme2": Scheme2Solver,
    }
    solver_cls = solvers[data.time_scheme]
    return solver_cls(data, scheme=data.conv_scheme)

def compute_global_metrics(res, data: SimulationData):
    dV = data.hx * data.hy
    Rg = np.sum(res["phi_A"] * res["phi_B"], axis=(1, 2)) * dV
    Mc = np.sum(res["phi_C"], axis=(1, 2)) * dV
    return res["time"], Rg, Mc

def plot_species_contours(res, target_times=(1.0, 5.0, 20.0), save_path=None):
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "contours.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    X, Y = np.meshgrid(res["x"], res["y"], indexing="ij")
    times = res["time"]

    t_indices = [int(np.argmin(np.abs(times - t))) for t in target_times]
    species_keys = [
        ("phi_A", r"$\bar{\phi}_A$", "Blues"),
        ("phi_B", r"$\bar{\phi}_B$", "Oranges"),
        ("phi_C", r"$\bar{\phi}_C$", "Greens"),
    ]

    fig, axes = plt.subplots(len(t_indices), 3, figsize=(15, 7), sharex=True, sharey=True)

    for row, idx in enumerate(t_indices):
        t_val = times[idx]
        for col, (key, label, cmap) in enumerate(species_keys):
            ax = axes[row, col]
            field = res[key][idx]
            vmax = 1.0 if key in ("phi_A", "phi_B") else max(1e-6, np.max(res["phi_C"]))
            levels = np.linspace(0.0, vmax, 25)

            cf = ax.contourf(X, Y, field, levels=levels, cmap=cmap, extend="both")
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(f"Species {label}", fontsize=12)
            if col == 0:
                ax.set_ylabel(rf"$\bar{{t}} = {t_val:.1f}$" + "\n" + r"$\bar{y}$")
            if row == len(t_indices) - 1:
                ax.set_xlabel(r"$\bar{x}$")

            cbar = fig.colorbar(cf, ax=ax, fraction=0.025, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)

def animate_species(res, frame_stride=20, fps=15, filename=None):
    if filename is None:
        filename = os.path.join(VIDS_DIR, "species_evolution.mp4")
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    X, Y = np.meshgrid(res["x"], res["y"], indexing="ij")
    times = res["time"]

    species_cfg = [
        ("phi_A", r"$\bar{\phi}_A$", "Blues", 1.0),
        ("phi_B", r"$\bar{\phi}_B$", "Oranges", 1.0),
        ("phi_C", r"$\bar{\phi}_C$", "Greens", max(1e-6, float(np.max(res["phi_C"])))),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, sharey=True)
    for ax, (key, label, cmap, vmax) in zip(axes, species_cfg):
        levels = np.linspace(0.0, vmax, 30)
        cf = ax.contourf(X, Y, res[key][0], levels=levels, cmap=cmap)
        fig.colorbar(cf, ax=ax, fraction=0.02, pad=0.02, label=label)

    frame_indices = range(0, len(times), frame_stride)

    def update(idx):
        for ax, (key, label, cmap, vmax) in zip(axes, species_cfg):
            ax.clear()
            levels = np.linspace(0.0, vmax, 30)
            ax.contourf(X, Y, res[key][idx], levels=levels, cmap=cmap)
            ax.set_aspect("equal")
            ax.set_xlim(0.0, res["x"][-1])
            ax.set_ylim(0.0, res["y"][-1])
            ax.set_ylabel(r"$\bar{y}$")
        axes[0].set_title(rf"Species Evolution at $\bar{{t}} = {times[idx]:.2f}$")
        axes[-1].set_xlabel(r"$\bar{x}$")

    anim = FuncAnimation(fig, update, frames=frame_indices, interval=1000 // fps, blit=False)

    if filename.endswith(".mp4") and writers.is_available("ffmpeg"):
        output_path = filename
        anim.save(output_path, writer=FFMpegWriter(fps=fps, bitrate=1800))
    else:
        output_path = filename[:-4] + ".gif" if filename.endswith(".mp4") else filename
        anim.save(output_path, writer=PillowWriter(fps=fps))

    plt.close(fig)
    print(f"Animation saved to: {output_path}")

def run_parameter_sweep(solvers: dict):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    Pe_list = [5, 10, 50, 100]
    Da_list = [0.1, 0.5, 1.0, 3.0]
    u_poiseuille = lambda X, Y: Y * (1.0 - Y)
    v_zero = lambda X, Y: np.zeros_like(X)

    for scheme_name, scheme_solver in solvers.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for Da in Da_list:
            data = SimulationData(
                Lx=5.0, Ly=1.0, Nx=100, Ny=40,
                Pe=10.0, Da=Da, dt=0.005, t_final=25.0,
                u_func=u_poiseuille, v_func=v_zero,
                time_scheme=scheme_name, conv_scheme="upwind",
            )
            solver = scheme_solver(data, scheme="upwind")
            results = solver.solve_all()
            t, Rg, Mc = compute_global_metrics(results, data)
            axes[0].plot(t, Rg, label=f"Da = {Da}")
            axes[1].plot(t, Mc, label=f"Da = {Da}")

        axes[0].set_xlabel(r"$\bar{t}$")
        axes[0].set_ylabel(r"$R_g(\bar{t})$")
        axes[0].set_title(r"Global Reaction Rate ($Pe = 10$)")
        axes[1].set_xlabel(r"$\bar{t}$")
        axes[1].set_ylabel(r"$M_C(\bar{t})$")
        axes[1].set_title(r"Total Mass of C ($Pe = 10$)")
        for ax in axes:
            ax.grid(True, alpha=0.35)
            ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"sweep_Da_{scheme_name}.png"), dpi=300)
        plt.close(fig)

    for scheme_name, scheme_solver in solvers.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for Pe in Pe_list:
            data = SimulationData(
                Lx=5.0, Ly=1.0, Nx=100, Ny=40,
                Pe=Pe, Da=1.0, dt=0.005, t_final=25.0,
                u_func=u_poiseuille, v_func=v_zero,
                time_scheme=scheme_name, conv_scheme="upwind",
            )
            solver = scheme_solver(data, scheme="upwind")
            results = solver.solve_all()
            t, Rg, Mc = compute_global_metrics(results, data)
            axes[0].plot(t, Rg, label=f"Pe = {Pe}")
            axes[1].plot(t, Mc, label=f"Pe = {Pe}")

        axes[0].set_xlabel(r"$\bar{t}$")
        axes[0].set_ylabel(r"$R_g(\bar{t})$")
        axes[0].set_title(r"Global Reaction Rate ($Da = 1.0$)")
        axes[1].set_xlabel(r"$\bar{t}$")
        axes[1].set_ylabel(r"$M_C(\bar{t})$")
        axes[1].set_title(r"Total Mass of C ($Da = 1.0$)")
        for ax in axes:
            ax.grid(True, alpha=0.35)
            ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"sweep_Pe_{scheme_name}.png"), dpi=300)
        plt.close(fig)

def main(Solver_arg, scheme_arg, Xcells_arg, Ycells_arg, Pe_arg, Da_arg, run_sweep=False):
    time_scheme_map = {1: "scheme1", 2: "scheme2"}
    if Solver_arg not in time_scheme_map:
        raise ValueError("Solver type must be 1 or 2.")

    data = SimulationData(
        Lx=5.0,
        Ly=1.0,
        Nx=Xcells_arg,
        Ny=Ycells_arg,
        Pe=Pe_arg,
        Da=Da_arg,
        dt=5e-3,
        t_final=25.0,#final time
        u_func=lambda X, Y: Y * (1.0 - Y),
        v_func=lambda X, Y: np.zeros_like(X),
        time_scheme=time_scheme_map[Solver_arg],
        conv_scheme=scheme_arg,
    )

    solver = create_solver(data)
    results = solver.solve_all()
    phi_A_final = solver.solve_A()
    phi_B_final = solver.solve_B()
    phi_C_final = solver.solve_C()

    plot_species_contours(results)
    animate_species(results, frame_stride=20, fps=15)

    if run_sweep:
        run_parameter_sweep({"scheme1": Scheme1Solver, "scheme2": Scheme2Solver})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="To choose scheme details")
    parser.add_argument("-sl","--solver", type=int, default=1, help="Choose the solver type 1 or 2")
    parser.add_argument("-sh","--scheme", type=str, default="upwind", help="Choose upwind or central difference")
    parser.add_argument("-Nx","--Xcells", type=int, default=100, help="number of cells in x")
    parser.add_argument("-Ny","--Ycells", type=int, default=40, help="number of cells in y")
    parser.add_argument("-Pe", type=float, default=10.0, help="Pechle number")
    parser.add_argument("-Da", type=float, default=0.5, help="Damk¨ohler number")
    parser.add_argument("--sweep", action="store_true", help="Run Pe and Da parameter sweeps")
    args = parser.parse_args()
    main(args.solver, args.scheme, args.Xcells, args.Ycells, args.Pe, args.Da, args.sweep)