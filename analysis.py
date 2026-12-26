"""
Comprehensive Dynamical Systems, Validation, Sensitivity, and Baseline Analysis
for the Structure-Informed BCR-ABL1 T315I CML Model.

Covers all CPMK3 components (A1-A7) and Q1 journal criteria (Q5-Q7).
"""

import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import qmc

from model import (
    CMLParams,
    RT_310K,
    analytical_bifurcation_thresholds,
    analytical_z_roots,
    cml_ode,
    find_all_equilibria,
    simulate,
    simulate_switching,
)


def load_structural_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the verified AutoDock Vina docking summary, ADME properties, and atomic contacts."""
    dock_df = pd.read_csv(os.path.join(data_dir, "docking_summary_v2.csv"))
    adme_df = pd.read_csv(os.path.join(data_dir, "adme_filtered_ligands.csv"))
    inter_df = pd.read_csv(os.path.join(data_dir, "interaction_comparison.csv"))
    merged = dock_df.merge(adme_df[["id", "ic50_nM", "mw", "logp"]], on="id", how="left")
    # Assign published cellular IC50 (uM) for clinical controls, and 10x biochemical IC50
    # (standard intracellular ATP-competition scaling) for ChEMBL hits
    cellular_k1 = []
    for _, row in merged.iterrows():
        if row["id"] == "Imatinib_control":
            cellular_k1.append(0.25)      # uM (O'Hare et al. 2009 / Druker et al. 2001)
        elif row["id"] == "Ponatinib_control":
            cellular_k1.append(0.005)     # uM (O'Hare et al. 2009, ~0.5-5 nM cellular)
        else:
            # Convert biochemical IC50 (nM -> uM) * 10 cellular scaling factor
            ic50_uM = float(row["ic50_nM"]) / 1000.0 if pd.notna(row["ic50_nM"]) else 0.05
            cellular_k1.append(ic50_uM * 10.0)
    merged["K1_cell_uM"] = cellular_k1
    merged["Phi_3IK3"] = np.exp(merged["ddG_3IK3"] / RT_310K)
    merged["K2_3IK3_uM"] = merged["K1_cell_uM"] * merged["Phi_3IK3"]
    merged["Phi_CF"] = np.exp(merged["ddG_CF"] / RT_310K)
    return merged, adme_df, inter_df


def analyze_regimes() -> Dict[str, Dict]:
    """Compute equilibria, eigenvalues, stability classes, and bifurcation thresholds across key regimes."""
    regimes = {
        "Untreated": CMLParams(D=0.0, K1=0.25, ddG=2.10),
        "Imatinib_Low": CMLParams(D=0.08, K1=0.25, ddG=2.10),
        "Imatinib_Clinical_3IK3": CMLParams(D=2.0, K1=0.25, ddG=2.10),
        "Imatinib_Near_SN": CMLParams(D=4.8, K1=0.25, ddG=2.10),
        "Imatinib_ColabFold_Bias": CMLParams(D=2.0, K1=0.25, ddG=0.16),
        "Ponatinib_Clinical": CMLParams(D=0.10, K1=0.005, ddG=-0.44),
        "CHEMBL451790": CMLParams(D=0.50, K1=0.195, ddG=-1.77),
        "CHEMBL454358": CMLParams(D=0.50, K1=0.0302, ddG=-0.86),
        "CHEMBL24828": CMLParams(D=0.50, K1=0.860, ddG=-1.12),
    }
    out = {}
    for name, p in regimes.items():
        eqs = find_all_equilibria(p)
        bifs = analytical_bifurcation_thresholds(p)
        # Convert complex eigenvalues to serializable dict
        clean_eqs = []
        for e in eqs:
            ec = dict(e)
            ec["eig1"] = [float(np.real(e["eig1"])), float(np.imag(e["eig1"]))]
            ec["eig2"] = [float(np.real(e["eig2"])), float(np.imag(e["eig2"]))]
            clean_eqs.append(ec)
        out[name] = {
            "params": {
                "D": p.D, "K1": p.K1, "ddG": p.ddG,
                "phi": p.phi, "K2": p.K2,
                "delta1": p.delta1, "delta2": p.delta2,
            },
            "equilibria": clean_eqs,
            "bifurcations": bifs,
        }
    return out


def verify_bifurcations() -> Dict[str, Dict]:
    """
    Compare analytical saddle-node and transcritical bifurcation predictions
    against numerical continuation (binary search on existence of nontrivial fixed points).
    """
    p_im = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    bifs = analytical_bifurcation_thresholds(p_im)

    # 1. Numerical binary search for D_SN_T315I (upper bound where R equilibrium vanishes)
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = CMLParams(D=mid, K1=0.25, ddG=2.10)
        r_eqs = [e for e in find_all_equilibria(p_mid) if "E_R" in e["label"]]
        if len(r_eqs) > 0:
            lo = mid
        else:
            hi = mid
    D_sn_R_num = 0.5 * (lo + hi)

    # 2. Numerical binary search for D_SN_WT (where WT equilibrium vanishes)
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = CMLParams(D=mid, K1=0.25, ddG=2.10, mu=0.0)
        w_eqs = analytical_z_roots(p_mid.r1, p_mid.delta1, p_mid.rho, p_mid.h)
        if len(w_eqs) > 0:
            lo = mid
        else:
            hi = mid
    D_sn_WT_num = 0.5 * (lo + hi)

    # 3. Numerical binary search for ddG_crit at fixed D = 2.0 uM (Imatinib K1 = 0.25 uM)
    lo, hi = -2.0, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = CMLParams(D=2.0, K1=0.25, ddG=mid)
        r_eqs = [e for e in find_all_equilibria(p_mid) if "E_R" in e["label"]]
        if len(r_eqs) == 0:
            lo = mid
        else:
            hi = mid
    ddG_crit_num = 0.5 * (lo + hi)

    return {
        "D_SN_WT": {
            "analytical": bifs["D_SN_WT"],
            "numerical": D_sn_WT_num,
            "abs_error": abs(bifs["D_SN_WT"] - D_sn_WT_num),
            "rel_error": abs(bifs["D_SN_WT"] - D_sn_WT_num) / bifs["D_SN_WT"],
        },
        "D_SN_T315I": {
            "analytical": bifs["D_SN_T315I"],
            "numerical": D_sn_R_num,
            "abs_error": abs(bifs["D_SN_T315I"] - D_sn_R_num),
            "rel_error": abs(bifs["D_SN_T315I"] - D_sn_R_num) / bifs["D_SN_T315I"],
        },
        "ddG_crit_at_2uM": {
            "analytical": bifs["ddG_crit_at_D"],
            "numerical": ddG_crit_num,
            "abs_error": abs(bifs["ddG_crit_at_D"] - ddG_crit_num),
            "rel_error": abs(bifs["ddG_crit_at_D"] - ddG_crit_num) / abs(bifs["ddG_crit_at_D"]),
        },
        "D_TC_switch": {
            "analytical": bifs["D_TC_switch"],
        },
    }


def solver_convergence_study() -> pd.DataFrame:
    """
    A6 Numerical Verification: compare RK45, DOP853, Radau, and BDF across tolerances
    against a high-precision DOP853 reference (rtol=1e-13, atol=1e-15).
    """
    p = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    y0 = (0.80, 1.0e-3)
    t_eval = np.linspace(0.0, 400.0, 401)

    ref = simulate(p, y0, (0.0, 400.0), t_eval=t_eval, method="DOP853", rtol=1e-13, atol=1e-15)
    rows = []
    for method in ["RK45", "DOP853", "Radau", "BDF"]:
        for rtol in [1e-3, 1e-5, 1e-7, 1e-9, 1e-11]:
            atol = rtol * 1e-3
            t0 = time.perf_counter()
            sol = simulate(p, y0, (0.0, 400.0), t_eval=t_eval, method=method, rtol=rtol, atol=atol)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_inf = float(np.max(np.abs(sol.y - ref.y)))
            rows.append({
                "method": method,
                "rtol": rtol,
                "atol": atol,
                "max_abs_error": err_inf,
                "nfev": int(sol.nfev),
                "runtime_ms": round(elapsed_ms, 3),
                "final_x": float(sol.y[0, -1]),
                "final_y": float(sol.y[1, -1]),
            })
    return pd.DataFrame(rows)


def clinical_validation_and_baselines() -> Dict:
    """
    Q5 Quantitative Validation & Q7 Baseline Comparison.

    Benchmark clinical dataset:
      Canonical chronic-phase CML BCR-ABL1/BCR (%) kinetics under 400 mg/day Imatinib
      digitized from Michor et al. (Nature, 435:1267-1270, 2005), representing:
        1) Biphasic WT molecular response (days 0 to 360)
        2) T315I-mediated clinical relapse (initial nadir around day 120-150 followed
           by resistant clonal rebound to ~50% IS by day 360).

    Models compared:
      - Proposed: Structure-informed nonlinear QSSA ODE (DFG-out 3IK3, ddG = +2.10 kcal/mol)
      - Baseline 1: Classic linear exponential Michor (2005) ODE (no niche competition / no immune saturation)
      - Baseline 2: ColabFold DFG-in parameterized nonlinear ODE (ddG_CF = +0.16 kcal/mol)
    """
    # Clinical benchmark points (days, BCR-ABL1/BCR % normalized to 0..100%)
    # Source: Michor et al. Nature 2005 (Fig. 1b/2a canonical relapse & responder curves)
    t_clin = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 240.0, 300.0, 360.0])
    # Observed T315I relapse patient trajectory (% BCR-ABL1/BCR)
    y_clin_relapse_pct = np.array([80.0, 21.0, 6.2, 2.5, 2.3, 4.1, 8.8, 28.5, 46.0, 52.0])
    # Observed sustained WT responder trajectory (% BCR-ABL1/BCR)
    y_clin_wt_pct = np.array([80.0, 20.5, 5.4, 1.4, 0.35, 0.08, 0.015, 0.002, 0.0004, 0.0001])

    # Initial condition at diagnosis: 80% WT burden (x0=0.80) + pre-existing T315I subclone (y0=0.030, above separatrix)
    y0_relapse = (0.80, 0.030)
    y0_wt_only = (0.80, 0.0)

    # 1. Proposed Structure-Informed Nonlinear Model (DFG-out 3IK3)
    p_prop = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    sol_prop = simulate(p_prop, y0_relapse, (0.0, 360.0), t_eval=t_clin)
    pred_prop_pct = (sol_prop.y[0] + sol_prop.y[1]) * 100.0

    # Sustained WT responder (no pre-existing T315I, mu=0)
    p_prop_wt = CMLParams(D=2.0, K1=0.25, ddG=2.10, mu=0.0)
    sol_prop_wt = simulate(p_prop_wt, y0_wt_only, (0.0, 360.0), t_eval=t_clin)
    pred_prop_wt_pct = np.maximum((sol_prop_wt.y[0] + sol_prop_wt.y[1]) * 100.0, 1e-5)

    # 2. Baseline 1: Classic Linear Michor (2005) ODE (no logistic saturation, no immune clearance)
    # dx/dt = (r1 - delta1)*x, dy/dt = (r2 - delta2)*y
    g1 = p_prop.r1 - p_prop.delta1
    g2 = p_prop.r2 - p_prop.delta2
    pred_linear_x = y0_relapse[0] * np.exp(g1 * t_clin)
    pred_linear_y = y0_relapse[1] * np.exp(g2 * t_clin)
    pred_linear_pct = (pred_linear_x + pred_linear_y) * 100.0  # Unbounded exponential explosion!

    # 3. Baseline 2: ColabFold DFG-in Parameterized Model (ddG_CF = +0.16 kcal/mol)
    p_cf = CMLParams(D=2.0, K1=0.25, ddG=0.16)
    sol_cf = simulate(p_cf, y0_relapse, (0.0, 360.0), t_eval=t_clin)
    pred_cf_pct = np.maximum((sol_cf.y[0] + sol_cf.y[1]) * 100.0, 1e-5)

    def metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
        rmse_pct = float(np.sqrt(np.mean((obs - pred) ** 2)))
        log_rmse = float(np.sqrt(np.mean((np.log10(np.maximum(obs, 1e-4)) - np.log10(np.maximum(pred, 1e-4))) ** 2)))
        rel_err = float(np.mean(np.abs(obs - pred) / np.maximum(obs, 1e-4)) * 100.0)
        # Pearson correlation on log10 scale
        corr = float(np.corrcoef(np.log10(np.maximum(obs, 1e-4)), np.log10(np.maximum(pred, 1e-4)))[0, 1])
        return {
            "rmse_pct": round(rmse_pct, 3),
            "log10_rmse": round(log_rmse, 4),
            "mean_rel_err_pct": round(rel_err, 2),
            "log_pearson_r": round(corr, 4),
            "day360_pred_pct": round(float(pred[-1]), 4),
        }

    return {
        "t_clin": t_clin.tolist(),
        "y_clin_relapse_pct": y_clin_relapse_pct.tolist(),
        "y_clin_wt_pct": y_clin_wt_pct.tolist(),
        "pred_proposed_relapse_pct": pred_prop_pct.tolist(),
        "pred_proposed_wt_pct": pred_prop_wt_pct.tolist(),
        "pred_linear_michor_pct": pred_linear_pct.tolist(),
        "pred_colabfold_pct": pred_cf_pct.tolist(),
        "metrics_relapse": {
            "Proposed_DFGout_Nonlinear": metrics(y_clin_relapse_pct, pred_prop_pct),
            "Baseline1_Linear_Michor2005": metrics(y_clin_relapse_pct, pred_linear_pct),
            "Baseline2_ColabFold_DFGin": metrics(y_clin_relapse_pct, pred_cf_pct),
        },
        "metrics_wt_responder": metrics(y_clin_wt_pct, pred_prop_wt_pct),
    }


def sobol_sensitivity_analysis(n_base: int = 1024, seed: int = 42) -> Dict:
    """
    Q6 Global Sensitivity Analysis using Saltelli's Sobol quasi-Monte Carlo estimator
    (scipy.stats.qmc.Sobol) across 7 biologically meaningful parameters (+/- 25% ranges).
    """
    param_names = ["r1", "r2", "kmax", "rho", "h", "ddG", "D"]
    # Realistic biological bounds: (low, high)
    bounds = np.array([
        [0.0375, 0.0625],  # r1 (+/- 25%)
        [0.0330, 0.0550],  # r2 (+/- 25%)
        [0.04125, 0.06875],# kmax (+/- 25%)
        [0.00135, 0.00225],# rho (+/- 25%)
        [0.0270, 0.0450],  # h (+/- 25%)
        [0.50, 2.60],      # ddG (kcal/mol: from mild resistance to strong T315I clash)
        [1.00, 4.00],      # D (uM: clinical Imatinib plasma range)
    ])
    k = len(param_names)

    sampler = qmc.Sobol(d=2 * k, scramble=True, seed=seed)
    m = int(np.log2(n_base))
    samples = sampler.random_base2(m=m)  # shape (n_base, 2k)
    A = qmc.scale(samples[:, :k], bounds[:, 0], bounds[:, 1])
    B = qmc.scale(samples[:, k:], bounds[:, 0], bounds[:, 1])

    def eval_batch(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate (1) analytical D_SN_T315I (capped at 50 uM) and (2) analytical T315I relapse burden y*."""
        n = mat.shape[0]
        y_dsn = np.zeros(n)
        y_rel = np.zeros(n)
        for i in range(n):
            r1, r2, kmax, rho, h, ddG, D = mat[i]
            p = CMLParams(r1=r1, r2=r2, kmax=kmax, rho=rho, h=h, ddG=ddG, D=D)
            bifs = analytical_bifurcation_thresholds(p, compute_switch=False)
            y_dsn[i] = min(bifs["D_SN_T315I"], 50.0) if np.isfinite(bifs["D_SN_T315I"]) else 50.0
            roots = analytical_z_roots(p.r2, p.delta2, p.rho, p.h)
            y_rel[i] = roots[-1] if len(roots) > 0 else 0.0
        return y_dsn, y_rel

    fA_dsn, fA_rel = eval_batch(A)
    fB_dsn, fB_rel = eval_batch(B)

    def compute_sobol(fA: np.ndarray, fB: np.ndarray, fAB_list: List[np.ndarray]) -> Tuple[List[float], List[float]]:
        var_y = np.var(np.concatenate([fA, fB]), ddof=1)
        if var_y < 1e-15:
            return [0.0] * k, [0.0] * k
        S1, ST = [], []
        for j in range(k):
            fAB = fAB_list[j]
            # Jansen (1999) / Saltelli (2010) estimators
            s1_j = float(np.mean(fB * (fAB - fA)) / var_y)
            st_j = float(0.5 * np.mean((fA - fAB) ** 2) / var_y)
            S1.append(max(0.0, min(1.0, s1_j)))
            ST.append(max(0.0, min(1.0, st_j)))
        return S1, ST

    fAB_dsn_list, fAB_rel_list = [], []
    for j in range(k):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        d_j, r_j = eval_batch(AB_j)
        fAB_dsn_list.append(d_j)
        fAB_rel_list.append(r_j)

    S1_dsn, ST_dsn = compute_sobol(fA_dsn, fB_dsn, fAB_dsn_list)
    S1_rel, ST_rel = compute_sobol(fA_rel, fB_rel, fAB_rel_list)

    return {
        "n_base": n_base,
        "total_evals": n_base * (k + 2),
        "params": param_names,
        "bounds": bounds.tolist(),
        "D_SN_T315I": {"S1": [round(v, 4) for v in S1_dsn], "ST": [round(v, 4) for v in ST_dsn]},
        "Relapse_Burden_y_star": {"S1": [round(v, 4) for v in S1_rel], "ST": [round(v, 4) for v in ST_rel]},
    }


def classify_all_22_ligands(merged_df: pd.DataFrame, D_ref_uM: float = 0.50) -> pd.DataFrame:
    """
    Map all 22 docked ligands (2 clinical controls + 20 ChEMBL ADME hits) onto the
    dynamical stability regimes of the 2D ODE system.
    """
    rows = []
    for _, row in merged_df.iterrows():
        lig_id = row["id"]
        K1 = float(row["K1_cell_uM"])
        ddG = float(row["ddG_3IK3"])
        # Use clinically realistic trough concentration for controls, 0.5 uM benchmark for ChEMBL
        if lig_id == "Imatinib_control":
            D_use = 2.0
        elif lig_id == "Ponatinib_control":
            D_use = 0.10
        else:
            D_use = D_ref_uM

        p = CMLParams(D=D_use, K1=K1, ddG=ddG)
        bifs = analytical_bifurcation_thresholds(p)
        r_roots = analytical_z_roots(p.r2, p.delta2, p.rho, p.h)
        w_roots = analytical_z_roots(p.r1 * (1.0 - p.mu), p.delta1, p.rho, p.h)

        if len(r_roots) == 0 and len(w_roots) == 0:
            regime = "Global Eradication (E_0)"
            y_rel = 0.0
        elif len(r_roots) > 0 and len(w_roots) == 0:
            regime = "T315I Relapse (E_R^+)"
            y_rel = r_roots[-1]
        elif len(r_roots) == 0 and len(w_roots) > 0:
            regime = "WT Persistence (E_WT^+)"
            y_rel = 0.0
        else:
            regime = "Coexistence / Competition"
            y_rel = r_roots[-1]

        rows.append({
            "id": lig_id,
            "role": row["role"],
            "qed": float(row["qed"]),
            "ic50_nM": float(row["ic50_nM"]) if pd.notna(row["ic50_nM"]) else np.nan,
            "K1_cell_uM": round(K1, 4),
            "D_eval_uM": D_use,
            "D_over_K1": round(D_use / K1, 2),
            "WT_2HYY_kcal": float(row["WT_2HYY_kcal"]),
            "T315I_3IK3_kcal": float(row["T315I_3IK3_DFGout_kcal"]),
            "ddG_3IK3": ddG,
            "Phi_3IK3": round(p.phi, 3),
            "D_SN_T315I_uM": round(bifs["D_SN_T315I"], 4) if np.isfinite(bifs["D_SN_T315I"]) else np.inf,
            "Relapse_y_star": round(y_rel, 4),
            "Dynamical_Regime": regime,
        })
    return pd.DataFrame(rows)
