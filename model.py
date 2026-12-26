"""
Structure-Informed Multiscale ODE Model of BCR-ABL1 T315I Clonal Resistance in CML.

This module implements:
  - Thermodynamic mapping from molecular docking binding energy shifts (ddG)
    to mutant IC50 fold-changes: Phi = exp(ddG / RT) at T = 310 K.
  - 2D QSSA-reduced nonlinear ODE system for Wild-Type (x) and T315I-mutant (y)
    BCR-ABL1+ leukemic cell populations under TKI therapy and immune surveillance.
  - Exact analytical nullclines, fixed points, Jacobian matrix, trace-determinant
    eigenvalue classification, and closed-form saddle-node / transcritical
    bifurcation thresholds.
  - Numerical integration via scipy.integrate.solve_ivp.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

RT_310K = 0.6160  # kcal/mol at physiological temperature T = 310 K


@dataclass
class CMLParams:
    """Biologically grounded parameters for the 2D QSSA CML clonal dynamics model."""
    r1: float = 0.050       # WT BCR-ABL1+ proliferation rate (day^-1)
    r2: float = 0.044       # T315I mutant proliferation rate (day^-1; 12% fitness cost)
    d1: float = 0.006       # WT basal apoptosis/turnover rate (day^-1)
    d2: float = 0.006       # T315I basal apoptosis/turnover rate (day^-1)
    kmax: float = 0.055     # Maximum TKI-induced cytoreduction rate (day^-1)
    rho: float = 0.0018     # QSSA immune clearance strength (day^-1)
    h: float = 0.036        # Immune exhaustion half-saturation (normalized burden)
    mu: float = 1.0e-5      # Per-division WT -> T315I mutation rate (dimensionless)
    K1: float = 0.25        # WT cellular IC50 (uM; default Imatinib)
    ddG: float = 2.10       # Docking resistance penalty ddG_3IK3 (kcal/mol; default Imatinib)
    D: float = 2.0          # Plasma TKI concentration (uM; default Imatinib trough)

    @property
    def phi(self) -> float:
        """Thermodynamic affinity fold-change K_d,mut / K_d,WT = exp(ddG / RT)."""
        return float(np.exp(self.ddG / RT_310K))

    @property
    def K2(self) -> float:
        """Structure-informed mutant IC50 (uM)."""
        return self.K1 * self.phi

    @property
    def delta1(self) -> float:
        """Total effective WT death rate (basal + TKI-induced), day^-1."""
        return self.d1 + self.kmax * (self.D / (self.D + self.K1))

    @property
    def delta2(self) -> float:
        """Total effective T315I death rate (basal + TKI-induced), day^-1."""
        return self.d2 + self.kmax * (self.D / (self.D + self.K2))


def cml_ode(t: float, state: np.ndarray, p: CMLParams) -> np.ndarray:
    """Right-hand side of the 2D QSSA BCR-ABL1 WT/T315I clonal dynamics ODE."""
    x, y = state
    z = x + y
    imm = p.rho / (p.h + z)
    d1_eff = p.delta1
    d2_eff = p.delta2

    dx = p.r1 * (1.0 - p.mu) * x * (1.0 - z) - d1_eff * x - imm * x
    dy = p.r2 * y * (1.0 - z) + p.mu * p.r1 * x * (1.0 - z) - d2_eff * y - imm * y
    return np.array([dx, dy], dtype=float)


def jacobian(state: np.ndarray, p: CMLParams) -> np.ndarray:
    """Exact analytical 2x2 Jacobian matrix J(x, y) = df/d(x, y)."""
    x, y = state
    z = x + y
    r1m = p.r1 * (1.0 - p.mu)
    d1_eff = p.delta1
    d2_eff = p.delta2
    denom = p.h + z
    denom2 = denom * denom

    J11 = r1m * (1.0 - 2.0 * x - y) - d1_eff - p.rho * (p.h + y) / denom2
    J12 = -r1m * x + p.rho * x / denom2
    J21 = -p.r2 * y + p.mu * p.r1 * (1.0 - 2.0 * x - y) + p.rho * y / denom2
    J22 = p.r2 * (1.0 - x - 2.0 * y) - p.mu * p.r1 * x - d2_eff - p.rho * (p.h + x) / denom2
    return np.array([[J11, J12], [J21, J22]], dtype=float)


def classify_equilibrium(state: np.ndarray, p: CMLParams) -> Dict:
    """Compute Jacobian, trace, determinant, eigenvalues, and stability class."""
    J = jacobian(state, p)
    tr = float(np.trace(J))
    det = float(np.linalg.det(J))
    disc = tr * tr - 4.0 * det
    eigvals = np.linalg.eigvals(J)
    # Sort by real part descending
    eigvals = sorted(eigvals, key=lambda v: (np.real(v), np.imag(v)), reverse=True)
    re1, re2 = float(np.real(eigvals[0])), float(np.real(eigvals[1]))
    im1 = float(np.imag(eigvals[0]))

    tol = 1e-9
    if det < -tol:
        cls = "Saddle (Unstable)"
        stable = False
    elif abs(det) <= tol:
        cls = "Non-hyperbolic (Bifurcation)"
        stable = False
    else:
        if disc < -tol:
            if re1 < -tol:
                cls = "Stable Focus"
                stable = True
            elif re1 > tol:
                cls = "Unstable Focus"
                stable = False
            else:
                cls = "Center"
                stable = False
        else:
            if re1 < -tol and re2 < -tol:
                cls = "Stable Node"
                stable = True
            elif re1 > tol and re2 > tol:
                cls = "Unstable Node"
                stable = False
            else:
                cls = "Degenerate / Marginal"
                stable = (re1 < 0 and re2 < 0)

    return {
        "x": float(state[0]),
        "y": float(state[1]),
        "z": float(state[0] + state[1]),
        "trace": tr,
        "det": det,
        "disc": float(disc),
        "eig1": complex(eigvals[0]),
        "eig2": complex(eigvals[1]),
        "re1": re1,
        "re2": re2,
        "im1": im1,
        "stable": stable,
        "classification": cls,
    }


def analytical_z_roots(r_eff: float, delta_eff: float, rho: float, h: float) -> List[float]:
    """
    Solve r_eff * (1 - z) - delta_eff - rho / (h + z) = 0 for z in (0, 1).
    Quadratic: r_eff * z^2 - [r_eff*(1 - h) - delta_eff] * z + [rho - (r_eff - delta_eff)*h] = 0.
    """
    a = r_eff
    b = -(r_eff * (1.0 - h) - delta_eff)
    c = rho - (r_eff - delta_eff) * h
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return []
    sq = np.sqrt(max(disc, 0.0))
    roots = [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)]
    return sorted([float(z) for z in roots if 0.0 < z < 1.0])


def analytical_bifurcation_thresholds(p: CMLParams, compute_switch: bool = True) -> Dict[str, float]:
    """
    Compute exact closed-form Saddle-Node (SN) and Transcritical (TC) bifurcation thresholds.

    Saddle-node on invariant manifold x = 0 (T315I eradication):
      delta2_SN = r2 * (1 + h) - 2 * sqrt(r2 * rho)
      D_SN_R    = K2 * (delta2_SN - d2) / (kmax - (delta2_SN - d2))

    Saddle-node for WT (in mu -> 0 limit, r1_eff = r1*(1-mu)):
      delta1_SN = r1_eff * (1 + h) - 2 * sqrt(r1_eff * rho)
      D_SN_S    = K1 * (delta1_SN - d1) / (kmax - (delta1_SN - d1))

    Critical ddG for T315I eradication at fixed drug concentration D:
      From delta2(D, ddG_crit) = delta2_SN => K2_crit = D * (kmax / (delta2_SN - d2) - 1)
      ddG_crit = RT * ln(K2_crit / K1)

    Transcritical clonal-switch threshold D_switch (where WT and T315I have equal
    invasion/net fitness at z_WT):
      r1*(1-mu)*(1-z) - delta1(D) = r2*(1-z) - delta2(D)
    """
    r1m = p.r1 * (1.0 - p.mu)
    d1_sn = r1m * (1.0 + p.h) - 2.0 * np.sqrt(r1m * p.rho)
    d2_sn = p.r2 * (1.0 + p.h) - 2.0 * np.sqrt(p.r2 * p.rho)

    def invert_dose(delta_target: float, d_basal: float, K_ic50: float) -> float:
        eff = delta_target - d_basal
        if eff <= 0.0:
            return 0.0
        if eff >= p.kmax:
            return float(np.inf)
        return float(K_ic50 * eff / (p.kmax - eff))

    D_sn_S = invert_dose(d1_sn, p.d1, p.K1)
    D_sn_R = invert_dose(d2_sn, p.d2, p.K2)

    # Critical ddG at fixed D to push T315I past its saddle-node
    eff2 = d2_sn - p.d2
    if 0.0 < eff2 < p.kmax and p.D > 0:
        K2_crit = p.D * (p.kmax / eff2 - 1.0)
        ddG_crit = float(RT_310K * np.log(K2_crit / p.K1))
    else:
        K2_crit = np.nan
        ddG_crit = np.nan

    # Transcritical bifurcation at E0 (where lambda_i = 0):
    # r_i - delta_i - rho/h = 0  =>  delta_i_TC = r_i - rho/h
    d1_tc0 = r1m - p.rho / p.h
    d2_tc0 = p.r2 - p.rho / p.h

    # Clonal switch dose D_TC_switch where WT-dominated interior branch exchanges
    # stability with pure-T315I branch: find D where z1+(D) == z2+(D)
    D_switch = np.nan
    if compute_switch:
        D_grid = np.linspace(0.0, min(D_sn_S * 0.999, 5.0), 400)
        prev_diff = None
        for D_val in D_grid:
            del1 = p.d1 + p.kmax * D_val / (D_val + p.K1)
            del2 = p.d2 + p.kmax * D_val / (D_val + p.K2)
            r_s = analytical_z_roots(r1m, del1, p.rho, p.h)
            r_r = analytical_z_roots(p.r2, del2, p.rho, p.h)
            if len(r_s) == 2 and len(r_r) == 2:
                diff = r_s[1] - r_r[1]
                if prev_diff is not None and prev_diff * diff <= 0:
                    D_switch = float(D_val)
                    break
                prev_diff = diff

    return {
        "delta1_SN": float(d1_sn),
        "delta2_SN": float(d2_sn),
        "D_SN_WT": D_sn_S,
        "D_SN_T315I": D_sn_R,
        "D_TC_switch": D_switch,
        "K2_crit_at_D": float(K2_crit),
        "ddG_crit_at_D": ddG_crit,
        "delta1_TC0": float(d1_tc0),
        "delta2_TC0": float(d2_tc0),
        "z_SN_WT": float(np.sqrt(p.rho / r1m) - p.h),
        "z_SN_T315I": float(np.sqrt(p.rho / p.r2) - p.h),
    }


def find_all_equilibria(p: CMLParams) -> List[Dict]:
    """
    Find all biologically feasible (x >= 0, y >= 0, x + y <= 1) equilibria
    analytically + polish with Newton root-finding for exact mu > 0 interior states.
    """
    eqs: List[np.ndarray] = [np.array([0.0, 0.0])]

    # 1. Pure T315I equilibria on invariant manifold x = 0
    for y_star in analytical_z_roots(p.r2, p.delta2, p.rho, p.h):
        eqs.append(np.array([0.0, y_star]))

    # 2. Interior WT-dominated equilibria (x > 0, y >= 0):
    # From dx/dt = 0 => z = x + y must be a root of analytical_z_roots(r1*(1-mu), delta1, rho, h).
    # Then from dy/dt = 0, substitute x = z - y:
    #   r2*y*(1-z) + mu*r1*(z-y)*(1-z) - delta2*y - rho*y/(h+z) = 0
    #   y * [ (r2 - mu*r1)*(1-z) - delta2 - rho/(h+z) ] = - mu*r1*z*(1-z)
    # Using r1*(1-mu)*(1-z) - delta1 - rho/(h+z) = 0 => rho/(h+z) = r1*(1-mu)*(1-z) - delta1,
    # we get the EXACT closed-form y* for each z*:
    r1m = p.r1 * (1.0 - p.mu)
    for z_star in analytical_z_roots(r1m, p.delta1, p.rho, p.h):
        imm_z = p.rho / (p.h + z_star)
        denom = (p.r2 - p.mu * p.r1) * (1.0 - z_star) - p.delta2 - imm_z
        if abs(denom) > 1e-12:
            y_star = -p.mu * p.r1 * z_star * (1.0 - z_star) / denom
            x_star = z_star - y_star
            if x_star > 1e-10 and y_star >= -1e-12 and (x_star + y_star) < 1.0:
                y_star = max(0.0, y_star)
                # Polish with scipy.optimize.root for machine-precision verification
                sol = root(lambda s: cml_ode(0.0, s, p), np.array([x_star, y_star]), tol=1e-13)
                if sol.success and sol.x[0] >= -1e-10 and sol.x[1] >= -1e-10:
                    cand = np.maximum(sol.x, 0.0)
                    eqs.append(cand)

    # Deduplicate and classify
    unique_eqs: List[np.ndarray] = []
    for cand in eqs:
        if not any(np.linalg.norm(cand - u) < 1e-5 for u in unique_eqs):
            unique_eqs.append(cand)

    results = []
    for idx, st in enumerate(unique_eqs):
        info = classify_equilibrium(st, p)
        if st[0] < 1e-8 and st[1] < 1e-8:
            info["label"] = "E_0 (TFR / Disease-Free)"
        elif st[0] < 1e-8:
            # Distinguish lower saddle vs upper relapse
            info["label"] = "E_R^+ (T315I Relapse)" if info["stable"] else "E_R^- (T315I Threshold)"
        else:
            info["label"] = "E_WT^+ (WT Chronic Phase)" if info["stable"] else "E_WT^- (WT Threshold)"
        results.append(info)

    # Sort cleanly: E_0 first, then WT, then R
    order = {"E_0": 0, "E_WT": 1, "E_R": 2}
    results.sort(key=lambda d: (order.get(d["label"][:4].strip(), 3), d["z"]))
    return results


def simulate(
    p: CMLParams,
    y0: Tuple[float, float],
    t_span: Tuple[float, float] = (0.0, 500.0),
    t_eval: Optional[np.ndarray] = None,
    method: str = "Radau",
    rtol: float = 1e-9,
    atol: float = 1e-12,
):
    """Integrate the 2D CML ODE system using scipy.integrate.solve_ivp."""
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 1001)
    extra = {"jac": (lambda t, s: jacobian(s, p))} if method in ("Radau", "BDF") else {}
    sol = solve_ivp(
        fun=lambda t, s: cml_ode(t, s, p),
        t_span=t_span,
        y0=np.array(y0, dtype=float),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        **extra,
    )
    return sol


def simulate_switching(
    p_first: CMLParams,
    p_second: CMLParams,
    y0: Tuple[float, float],
    t_switch: float = 180.0,
    t_end: float = 540.0,
    method: str = "Radau",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate first-line Imatinib followed by second-line switch at t_switch."""
    t1 = np.linspace(0.0, t_switch, 361)
    sol1 = simulate(p_first, y0, (0.0, t_switch), t_eval=t1, method=method)
    y_mid = (float(sol1.y[0, -1]), float(sol1.y[1, -1]))
    t2 = np.linspace(t_switch, t_end, 721)
    sol2 = simulate(p_second, y_mid, (t_switch, t_end), t_eval=t2, method=method)
    t_all = np.concatenate([sol1.t[:-1], sol2.t])
    x_all = np.concatenate([sol1.y[0, :-1], sol2.y[0]])
    y_all = np.concatenate([sol1.y[1, :-1], sol2.y[1]])
    return t_all, x_all, y_all
