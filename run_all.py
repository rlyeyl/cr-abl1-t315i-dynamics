"""
Single-Command Reproducible Pipeline for the IEEE TCBB Manuscript:
"Structure-Informed Multiscale Phase-Plane and Bifurcation Analysis of
BCR-ABL1 T315I Clonal Resistance Dynamics in Chronic Myeloid Leukemia"

Usage:
    python run_all.py

Reproduces all analytical tables, numerical verifications, clinical validation metrics,
global Sobol sensitivity indices, 22-ligand dynamical classifications, and all 6
publication-grade figures (vector PDF and 300 DPI PNG).
"""

import json
import os
import sys

# Ensure local module imports work regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from analysis import (
    analyze_regimes,
    classify_all_22_ligands,
    clinical_validation_and_baselines,
    load_structural_data,
    sobol_sensitivity_analysis,
    solver_convergence_study,
    verify_bifurcations,
)
from plotting import (
    plot_fig1_framework,
    plot_fig2_phase_portraits,
    plot_fig3_bifurcation,
    plot_fig4_validation_baseline,
    plot_fig5_sensitivity_convergence,
    plot_fig6_structural_bridge,
)


def main():
    data_dir = os.path.join(SCRIPT_DIR, "data")
    out_dir = os.path.join(SCRIPT_DIR, "outputs")
    fig_dir_local = os.path.join(out_dir, "figures")
    fig_dir_latex = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "latex", "figures"))
    os.makedirs(out_dir, exist_ok=True)
    fig_dirs = [fig_dir_local]
    if os.path.isdir(os.path.abspath(os.path.join(SCRIPT_DIR, "..", "latex"))):
        fig_dirs.append(fig_dir_latex)

    print("[1/6] Loading verified AutoDock Vina & ChEMBL structural datasets...")
    merged_df, adme_df, inter_df = load_structural_data(data_dir)
    ligands_22_df = classify_all_22_ligands(merged_df, D_ref_uM=0.50)
    ligands_22_df.to_csv(os.path.join(out_dir, "ligands_22_dynamical_classification.csv"), index=False)

    print("[2/6] Computing equilibria, Jacobians, eigenvalues, and bifurcation thresholds (A2-A3)...")
    regimes = analyze_regimes()
    bif_verif = verify_bifurcations()

    print("[3/6] Running numerical solver convergence verification (A6)...")
    conv_df = solver_convergence_study()
    conv_df.to_csv(os.path.join(out_dir, "solver_convergence.csv"), index=False)

    print("[4/6] Running quantitative clinical validation & baseline comparison (Q5, Q7)...")
    val_data = clinical_validation_and_baselines()

    print("[5/6] Running global Sobol sensitivity analysis (Q6, N=9,216 evaluations)...")
    sobol_data = sobol_sensitivity_analysis(n_base=1024, seed=42)

    summary = {
        "regimes": regimes,
        "bifurcation_verification": bif_verif,
        "clinical_validation": val_data,
        "sobol_sensitivity": sobol_data,
        "ligands_regime_counts": ligands_22_df["Dynamical_Regime"].value_counts().to_dict(),
    }
    summary_path = os.path.join(out_dir, "results_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[6/6] Generating all 6 IEEE TCBB publication figures (PDF + 300 DPI PNG)...")
    plot_fig1_framework(fig_dirs)
    plot_fig2_phase_portraits(fig_dirs)
    plot_fig3_bifurcation(ligands_22_df, fig_dirs)
    plot_fig4_validation_baseline(val_data, fig_dirs)
    plot_fig5_sensitivity_convergence(sobol_data, conv_df, fig_dirs)
    plot_fig6_structural_bridge(merged_df, inter_df, fig_dirs)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Summary JSON : {summary_path}")
    print(f"Figures saved: {fig_dirs}")
    print("\nKey Quantitative Highlights:")
    print(f"  D_SN_WT (analytical vs numerical)   : {bif_verif['D_SN_WT']['analytical']:.6f} vs {bif_verif['D_SN_WT']['numerical']:.6f} uM (rel err={bif_verif['D_SN_WT']['rel_error']:.2e})")
    print(f"  D_SN_T315I (analytical vs numerical): {bif_verif['D_SN_T315I']['analytical']:.6f} vs {bif_verif['D_SN_T315I']['numerical']:.6f} uM (rel err={bif_verif['D_SN_T315I']['rel_error']:.2e})")
    print(f"  ddG_crit at 2 uM (analyt vs num)    : {bif_verif['ddG_crit_at_2uM']['analytical']:.6f} vs {bif_verif['ddG_crit_at_2uM']['numerical']:.6f} kcal/mol (rel err={bif_verif['ddG_crit_at_2uM']['rel_error']:.2e})")
    print(f"  D_TC_switch (Imatinib clonal switch): {bif_verif['D_TC_switch']['analytical']:.6f} uM")
    print(f"  Relapse Validation Metrics (Proposed): {val_data['metrics_relapse']['Proposed_DFGout_Nonlinear']}")
    print(f"  Relapse Validation Metrics (Linear)  : {val_data['metrics_relapse']['Baseline1_Linear_Michor2005']}")
    print(f"  Relapse Validation Metrics (ColabF)  : {val_data['metrics_relapse']['Baseline2_ColabFold_DFGin']}")
    print(f"  22-Ligand Dynamical Regimes          : {summary['ligands_regime_counts']}")


if __name__ == "__main__":
    main()
