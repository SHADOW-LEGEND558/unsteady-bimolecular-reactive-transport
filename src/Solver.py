from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Callable, Union
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

#accepts a velocity function or a velocity array to preserve generality
# of the code
VelocityInput = Union[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]
# accepts a function which takes two inputs and one output only

@dataclass
class SimulationData:
#struct which acts as a container with all known information
#of the simulation
    Lx: float#All are Non-dim
    Ly: float          
    Nx: int     
    Ny: int                     
    Pe: float 
    Da: float  
    dt: float  
    t_final: float             
    u_func: VelocityInput
    v_func: VelocityInput
    time_scheme: str = "scheme1"
    conv_scheme: str = "upwind"
    #Derived Quantities
    hx: float = field(init=False)
    hy: float = field(init=False)
    dV: float = field(init=False)
    x: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)
    X: np.ndarray = field(init=False)
    Y: np.ndarray = field(init=False)
    u_vel: np.ndarray = field(init=False)
    v_vel: np.ndarray = field(init=False)
    phi_in_A: np.ndarray = field(init=False)
    phi_in_B: np.ndarray = field(init=False)
    phi_in_C: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.Pe <= 0 or self.dt <= 0 or self.Lx <= 0 or self.Ly <= 0 or self.t_final <= 0:
            raise ValueError("Pe, dt, Lx, Ly, and t_final must be strictly positive.")
        if self.Nx <= 0 or self.Ny <= 0:
            raise ValueError("Nx and Ny must be strictly positive integers.")
        if self.Da < 0:
            raise ValueError("Damkohler number (Da) cannot be negative.")

        self.time_scheme = self.time_scheme.lower().strip()
        self.conv_scheme = self.conv_scheme.lower().strip()
        if self.conv_scheme == "cds":
            self.conv_scheme = "central"

        if self.time_scheme not in ("scheme1", "scheme2"):
            raise ValueError("time_scheme must be 'scheme1' or 'scheme2'.")
        if self.conv_scheme not in ("upwind", "central"):
            raise ValueError("conv_scheme must be 'upwind' or 'central' ('cds').")

        self.hx = self.Lx / self.Nx
        self.hy = self.Ly / self.Ny
        self.dV = self.hx * self.hy
        # Cell-center coordinates
        self.x = np.linspace(self.hx / 2.0, self.Lx - self.hx / 2.0, self.Nx)
        self.y = np.linspace(self.hy / 2.0, self.Ly - self.hy / 2.0, self.Ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        # Initialize 2D velocity field u(x,y), v(x,y)
        self.u_vel = self._resolve_velocity(self.u_func, name="u_func")
        self.v_vel = self._resolve_velocity(self.v_func, name="v_func")
        # Inlet Dirichlet profiles at x = 0
        self.phi_in_A = np.where(self.y >= 0.5, 1.0, 0.0)
        self.phi_in_B = np.where(self.y < 0.5, 1.0, 0.0)
        self.phi_in_C = np.zeros(self.Ny)

    def _resolve_velocity(self, vel_input: VelocityInput, name: str) -> np.ndarray:
        if vel_input is None:
            raise ValueError(f"{name} must be provided.")
        if callable(vel_input):#checks for a function input
            arr = np.asarray(vel_input(self.X, self.Y), dtype=float)
        else:
            arr = np.asarray(vel_input, dtype=float)
        if arr.shape != (self.Nx, self.Ny):
            raise ValueError(
                f"{name} must have shape {(self.Nx, self.Ny)}, got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        return arr

def build_convection(data: SimulationData, phi_in: np.ndarray, scheme: str = "upwind"):
#Convective terms
    Nx, Ny = data.Nx, data.Ny
    hx, hy = data.hx, data.hy
    N = Nx * Ny
    Q_c = np.zeros(N)
    scheme = scheme.lower().strip()
    if scheme == "cds":
        scheme = "central"
    if scheme not in ("upwind", "central"):
        raise ValueError("Scheme must be 'upwind' or 'central'.")

    U = data.u_vel
    V = data.v_vel
    idx = np.arange(N).reshape((Nx, Ny))
    rows, cols, vals = [], [], []

    u_int = 0.5 * (U[:-1, :] + U[1:, :])
    v_int = 0.5 * (V[:, :-1] + V[:, 1:])

    if scheme == "upwind":
        #East
        if Nx > 1:
            k = idx[:-1, :].ravel() #All cells with an east neighbour 
            k_E = idx[1:, :].ravel() #All east neighbours
            ue = u_int.ravel()
            rows.extend([k, k]) #diag array
            cols.extend([k, k_E]) #off- diag terms
            vals.extend([np.maximum(ue, 0.0) * hy, np.minimum(ue, 0.0) * hy])
        k_out = idx[-1, :].ravel()
        rows.append(k_out) #single value from the boundary since not an array
        cols.append(k_out)
        vals.append(U[-1, :].ravel() * hy)

        #West
        if Nx > 1:
            k = idx[1:, :].ravel()
            k_W = idx[:-1, :].ravel()
            uw = u_int.ravel()
            rows.extend([k, k])
            cols.extend([k_W, k])
            vals.extend([-np.maximum(uw, 0.0) * hy, -np.minimum(uw, 0.0) * hy])
        k_in = idx[0, :].ravel()
        uw_in = U[0, :].ravel()
        Q_c[k_in] += np.maximum(uw_in, 0.0) * hy * phi_in
        rows.append(k_in)
        cols.append(k_in)
        vals.append(-np.minimum(uw_in, 0.0) * hy)

        #North
        if Ny > 1:
            k = idx[:, :-1].ravel()
            k_N = idx[:, 1:].ravel()
            vn = v_int.ravel()
            rows.extend([k, k])
            cols.extend([k, k_N])
            vals.extend([np.maximum(vn, 0.0) * hx, np.minimum(vn, 0.0) * hx])

        #South
        if Ny > 1:
            k = idx[:, 1:].ravel()
            k_S = idx[:, :-1].ravel()
            vs = v_int.ravel()
            rows.extend([k, k])
            cols.extend([k_S, k])
            vals.extend([-np.maximum(vs, 0.0) * hx, -np.minimum(vs, 0.0) * hx])

    elif scheme == "central":
        #East
        if Nx > 1:
            k = idx[:-1, :].ravel()
            k_E = idx[1:, :].ravel()
            ue = u_int.ravel()
            rows.extend([k, k])
            cols.extend([k, k_E])
            vals.extend([0.5 * ue * hy, 0.5 * ue * hy])
        k_out = idx[-1, :].ravel()
        rows.append(k_out)
        cols.append(k_out)
        vals.append(U[-1, :].ravel() * hy)

        #West
        if Nx > 1:
            k = idx[1:, :].ravel()
            k_W = idx[:-1, :].ravel()
            uw = u_int.ravel()
            rows.extend([k, k])
            cols.extend([k, k_W])
            vals.extend([-0.5 * uw * hy, -0.5 * uw * hy])
        k_in = idx[0, :].ravel()
        Q_c[k_in] += U[0, :].ravel() * hy * phi_in

        #North
        if Ny > 1:
            k = idx[:, :-1].ravel()
            k_N = idx[:, 1:].ravel()
            vn = v_int.ravel()
            rows.extend([k, k])
            cols.extend([k, k_N])
            vals.extend([0.5 * vn * hx, 0.5 * vn * hx])

        #South
        if Ny > 1:
            k = idx[:, 1:].ravel()
            k_S = idx[:, :-1].ravel()
            vs = v_int.ravel()
            rows.extend([k, k])
            cols.extend([k, k_S])
            vals.extend([-0.5 * vs * hx, -0.5 * vs * hx])

    A_c = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    ).tocsr()
    #the sp.coo_matrix is used to assemble the data as a package (data,(row, col))
    #this joins the chunks of array and assembles to a compressed sparse matrix.
    return A_c, Q_c

def build_diffusion(data: SimulationData, phi_in: np.ndarray):
#Diffusion part function
    Nx, Ny = data.Nx, data.Ny
    hx, hy = data.hx, data.hy
    Pe = data.Pe
    N = Nx * Ny
    Q_d = np.zeros(N)
    coeff_x = hy / (Pe * hx)
    coeff_y = hx / (Pe * hy)

    idx = np.arange(N).reshape((Nx, Ny))
    rows, cols, vals = [], [], []

    # East
    if Nx > 1:
        k = idx[:-1, :].ravel()
        k_E = idx[1:, :].ravel()
        rows.extend([k, k])
        cols.extend([k_E, k])
        vals.extend([np.full_like(k, coeff_x, dtype=float), np.full_like(k, -coeff_x, dtype=float)])

    # West
    if Nx > 1:
        k = idx[1:, :].ravel()
        k_W = idx[:-1, :].ravel()
        rows.extend([k, k])
        cols.extend([k_W, k])
        vals.extend([np.full_like(k, coeff_x, dtype=float), np.full_like(k, -coeff_x, dtype=float)])
    k_in = idx[0, :].ravel()
    rows.append(k_in)
    cols.append(k_in)
    vals.append(np.full_like(k_in, -2.0 * coeff_x, dtype=float))
    Q_d[k_in] += 2.0 * coeff_x * phi_in

    # North
    if Ny > 1:
        k = idx[:, :-1].ravel()
        k_N = idx[:, 1:].ravel()
        rows.extend([k, k])
        cols.extend([k_N, k])
        vals.extend([np.full_like(k, coeff_y, dtype=float), np.full_like(k, -coeff_y, dtype=float)])

    # South
    if Ny > 1:
        k = idx[:, 1:].ravel()
        k_S = idx[:, :-1].ravel()
        rows.extend([k, k])
        cols.extend([k_S, k])
        vals.extend([np.full_like(k, coeff_y, dtype=float), np.full_like(k, -coeff_y, dtype=float)])

    A_d = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    ).tocsr()
    return A_d, Q_d

class BaseSolver(ABC):
#Abstract Base Class for 2 CFD Species Transport Solvers which
#encapsulates spatial matrix assembly, caching, and time-marching loop.

    def __init__(self, data: SimulationData, scheme: str = "upwind"):
        self.data = data
        self.scheme = scheme
        self._cached_results = None
        
        # Build spatial operators for each species
        self.A_c_A, self.Q_c_A = build_convection(self.data, self.data.phi_in_A, scheme)
        self.A_c_B, self.Q_c_B = build_convection(self.data, self.data.phi_in_B, scheme)
        self.A_c_C, self.Q_c_C = build_convection(self.data, self.data.phi_in_C, scheme)

        self.A_d_A, self.Q_d_A = build_diffusion(self.data, self.data.phi_in_A)
        self.A_d_B, self.Q_d_B = build_diffusion(self.data, self.data.phi_in_B)
        self.A_d_C, self.Q_d_C = build_diffusion(self.data, self.data.phi_in_C)

        # Precompute LHS implicit system matrices [Psi]
        self.Psi_A = self._matrix_build(self.A_c_A, self.A_d_A)
        self.Psi_B = self._matrix_build(self.A_c_B, self.A_d_B)
        self.Psi_C = self._matrix_build(self.A_c_C, self.A_d_C)
        self.lu = spla.splu(self.Psi_A.tocsc())

    @abstractmethod
    def _matrix_build(self, A_c: sp.csr_matrix, A_d: sp.csr_matrix) -> sp.csr_matrix:
        #Constructs Psi matrix
        pass
    @abstractmethod
    def _step(self, phi_A, phi_B, phi_C, hist_A=None, hist_B=None, hist_C=None):
        #Advances concentration fields by one time step.
        pass
    @abstractmethod
    def _compute_source_terms(self, phi_A: np.ndarray, phi_B: np.ndarray):
        pass

    def solve_all(self, force_recompute: bool = False, save_history: bool = True, save_stride: int = 1) -> dict:
    #Solves all 3 equations and the returns the results as a cache
        if self._cached_results is not None and not force_recompute:
            return self._cached_results

        N = self.data.Nx * self.data.Ny
        n_steps = int(np.ceil(self.data.t_final / self.data.dt))

        phi_A = np.zeros(N)
        phi_B = np.zeros(N)
        phi_C = np.zeros(N)

        time_points = [0.0]
        history_A = [phi_A.reshape((self.data.Nx, self.data.Ny))]
        history_B = [phi_B.reshape((self.data.Nx, self.data.Ny))]
        history_C = [phi_C.reshape((self.data.Nx, self.data.Ny))]

        hist_A_rhs, hist_B_rhs, hist_C_rhs = [], [], []

        for step in range(1, n_steps + 1):
            t_curr = step * self.data.dt
            phi_A, phi_B, phi_C, hist_A_rhs, hist_B_rhs, hist_C_rhs = self._step(
                phi_A, phi_B, phi_C, hist_A_rhs, hist_B_rhs, hist_C_rhs)

            if not (np.all(np.isfinite(phi_A)) and np.all(np.isfinite(phi_B)) and np.all(np.isfinite(phi_C))):
                raise RuntimeError(f"Solver diverged to non-finite values at t = {t_curr:.4f}.")

            if save_history and (step % save_stride == 0 or step == n_steps):
                time_points.append(t_curr)
                history_A.append(phi_A.reshape((self.data.Nx, self.data.Ny)))
                history_B.append(phi_B.reshape((self.data.Nx, self.data.Ny)))
                history_C.append(phi_C.reshape((self.data.Nx, self.data.Ny)))

        if not save_history:
            time_points = [n_steps * self.data.dt]
            history_A = [phi_A.reshape((self.data.Nx, self.data.Ny))]
            history_B = [phi_B.reshape((self.data.Nx, self.data.Ny))]
            history_C = [phi_C.reshape((self.data.Nx, self.data.Ny))]

        self._cached_results = {
            "time": np.array(time_points),
            "phi_A": np.array(history_A),
            "phi_B": np.array(history_B),
            "phi_C": np.array(history_C),
            "x": self.data.x,
            "y": self.data.y,
        }
        return self._cached_results
    
# this just takes the data from the cached results of solve_all
    def solve_A(self) -> np.ndarray:
        #Returns final species A concentration field
        if self._cached_results is not None:#safety and performance
            return self._cached_results["phi_A"][-1]
        else:
            return self.solve_all(save_history=False)["phi_A"][-1]
    def solve_B(self) -> np.ndarray:
        #Returns final species B concentration field
        if self._cached_results is not None:
            return self._cached_results["phi_B"][-1]
        else:
            return self.solve_all(save_history=False)["phi_B"][-1]
    def solve_C(self) -> np.ndarray:
        #Returns final species C concentration field 
        if self._cached_results is not None:
            return self._cached_results["phi_C"][-1]
        else:
            return self.solve_all(save_history=False)["phi_C"][-1]