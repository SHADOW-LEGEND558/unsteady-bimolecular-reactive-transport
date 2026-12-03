import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
from Solver import SimulationData
from Run_File import create_solver

if "__file__" in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    cwd = os.getcwd()
    BASE_DIR = cwd if os.path.basename(cwd) == "unsteady-bimolecular-reactive-transport" else os.path.join(cwd, "unsteady-bimolecular-reactive-transport")
PLOTS_DIR = os.path.join(BASE_DIR, r"Results\Plots")

def compute_steady_Rg(time_scheme, conv_scheme, Nx, Ny, dt, Pe, Da, Lx=5.0, Ly=1.0, t_final=25.0):
    data = SimulationData(
        Lx=Lx,
        Ly=Ly,
        Nx=Nx,
        Ny=Ny,
        Pe=Pe,
        Da=Da,
        dt=dt,
        t_final=t_final,
        u_func=lambda X, Y: Y * (1.0 - Y),
        v_func=lambda X, Y: np.zeros_like(X),
        time_scheme=time_scheme,
        conv_scheme=conv_scheme,
    )
    solver = create_solver(data)
    phi_A = solver.solve_A()
    phi_B = solver.solve_B()
    return float(np.sum(phi_A * phi_B) * data.dV)

def _eval_rg_task(task):
    return compute_steady_Rg(*task)

def run_independence_stage(
    param_list,
    fixed_params,
    vary_param,
    time_scheme,
    conv_scheme,
    Pe,
    Da,
    tol=1.0,
    Lx=5.0,
    Ly=1.0,
    t_final=25.0,):
    tasks = []
    for val in param_list:
        params = dict(fixed_params)
        params[vary_param] = val
        tasks.append((
            time_scheme,
            conv_scheme,
            params["Nx"],
            params["Ny"],
            params["dt"],
            Pe,
            Da,
            Lx,
            Ly,
            t_final,))

    with ProcessPoolExecutor() as executor:
        rg_list = list(executor.map(_eval_rg_task, tasks))

    rel_change_list = [None]
    optimal_val = None

    for idx in range(1, len(rg_list)):
        prev_rg = rg_list[idx - 1]
        current_rg = rg_list[idx]
        rel_change = (abs(current_rg - prev_rg) / abs(prev_rg)) * 100.0
        rel_change_list.append(rel_change)
        if rel_change < tol and optimal_val is None:
            optimal_val = param_list[idx]

    if optimal_val is None:
        optimal_val = param_list[-1]

    return rel_change_list, optimal_val

def mesh_independence(
    Nx_list,
    Ny_list,
    dt_list,
    Ny_init=40,
    dt_init=5e-3,
    time_scheme="scheme1",
    conv_scheme="upwind",
    Pe=10.0,
    Da=0.5,
    tol=1.0,
    save_path=None,):
    if save_path is None:
        save_path = PLOTS_DIR
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    rel_x, Nx_opt = run_independence_stage(
        Nx_list,
        {"Ny": Ny_init, "dt": dt_init},
        vary_param="Nx",
        time_scheme=time_scheme,
        conv_scheme=conv_scheme,
        Pe=Pe,
        Da=Da,
        tol=tol,)

    rel_y, Ny_opt = run_independence_stage(
        Ny_list,
        {"Nx": Nx_opt, "dt": dt_init},
        vary_param="Ny",
        time_scheme=time_scheme,
        conv_scheme=conv_scheme,
        Pe=Pe,
        Da=Da,
        tol=tol,
    )

    rel_dt, dt_opt = run_independence_stage(
        dt_list,
        {"Nx": Nx_opt, "Ny": Ny_opt},
        vary_param="dt",
        time_scheme=time_scheme,
        conv_scheme=conv_scheme,
        Pe=Pe,
        Da=Da,
        tol=tol,
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.plot(Nx_list[1:], rel_x[1:], "s-", color="b", label=rf"$N_y={Ny_init}, \Delta\bar{{t}}={dt_init}$")
    ax1.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax1.axvline(Nx_opt, color="g", linestyle=":", label=rf"Optimal $N_x^*$ = {Nx_opt}")
    ax1.set_xlabel(r"Axial Grid Resolution ($N_x$)")
    ax1.set_ylabel(r"Relative (%) Change in $R_g$")
    ax1.set_title(r"Stage 1: $N_x$ Independence")
    ax1.legend()

    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.plot(Ny_list[1:], rel_y[1:], "s-", color="r", label=rf"$N_x^*={Nx_opt}, \Delta\bar{{t}}={dt_init}$")
    ax2.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax2.axvline(Ny_opt, color="g", linestyle=":", label=rf"Optimal $N_y^*$ = {Ny_opt}")
    ax2.set_xlabel(r"Vertical Grid Resolution ($N_y$)")
    ax2.set_ylabel(r"Relative (%) Change in $R_g$")
    ax2.set_title(r"Stage 2: $N_y$ Independence")
    ax2.legend()

    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.plot(dt_list[1:], rel_dt[1:], "s-", color="m", label=rf"$N_x^*={Nx_opt}, N_y^*={Ny_opt}$")
    ax3.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax3.axvline(dt_opt, color="g", linestyle=":", label=rf"Optimal $\Delta\bar{{t}}^*$ = {dt_opt}")
    ax3.set_xscale("log")
    ax3.invert_xaxis()
    ax3.set_xlabel(r"Dimensionless Time Step ($\Delta\bar{t}$)")
    ax3.set_ylabel(r"Relative (%) Change in $R_g$")
    ax3.set_title(r"Stage 3: $\Delta\bar{t}$ Independence")
    ax3.legend()

    fig.suptitle(f"{time_scheme} | {conv_scheme} Scheme (Tol = {tol}%)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

    return Nx_opt, Ny_opt, dt_opt, fig

def main():
    scheme_tolerances = {
        "scheme1": 0.2,
        "scheme2": 0.2,
    }

    conv_scheme = "upwind"
    Pe = 10.0
    Da = 0.5
    Nx_list = [25, 50, 75, 100, 125, 150, 200]
    Ny_list = [10, 20, 30, 40, 50, 60, 80]
    dt_list = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.001]

    optimal_results = {}
    figs = []
    for time_scheme, tol in scheme_tolerances.items():
        Nx_opt, Ny_opt, dt_opt, fig = mesh_independence(
            Nx_list=Nx_list,
            Ny_list=Ny_list,
            dt_list=dt_list,
            Ny_init=40,
            dt_init=5e-3,
            time_scheme=time_scheme,
            conv_scheme=conv_scheme,
            Pe=Pe,
            Da=Da,
            tol=tol,
        )
        optimal_results[time_scheme] = (Nx_opt, Ny_opt, dt_opt)
        figs.append(fig)

    for time_scheme, (Nx_opt, Ny_opt, dt_opt) in optimal_results.items():
        print(f"{time_scheme} Optimum Mesh & Time Step: Nx = {Nx_opt}, Ny = {Ny_opt}, dt = {dt_opt}")

    plt.show()
    for fig in figs:
        plt.close(fig)

if __name__ == "__main__":
    main()