# Structure-Informed Multiscale Phase-Plane and Bifurcation Analysis of BCR-ABL1 T315I Clonal Resistance Dynamics in CML

Reproducible Python codebase accompanying the IEEE TCBB manuscript (Proyek Akhir Komputasi Biologi TBM263214, DTETI FT UGM).

## Repository Structure

```text
kode/
├── data/
│   ├── docking_summary_v2.csv        # 110 AutoDock Vina simulations (22 ligands x 5 receptors)
│   ├── adme_filtered_ligands.csv     # ChEMBL bioactive library (IC50 <= 100 nM, Lipinski/QED/PAINS)
│   └── interaction_comparison.csv    # Atomic contact audit (Res315, Met318, Glu286, Asp381)
├── model.py                          # 2D QSSA ODE system, analytical Jacobian, equilibria & bifurcations
├── analysis.py                       # Regime catalog, bifurcation verification, clinical validation, Sobol GSA
├── plotting.py                       # Publication-grade IEEE TCBB figure generator (PDF + 300 DPI PNG)
├── run_all.py                        # Single-command reproduction entry point
├── requirements.txt                  # Python dependencies
└── README.md
```

## Quick Start (One-Command Reproduction)

1. Install Python 3.10+ dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Reproduce **all** numerical tables, analytical verifications, Sobol sensitivity indices, and all 6 publication figures (`PDF` + `300 DPI PNG`):
   ```bash
   python run_all.py
   ```

## Outputs Generated

- `outputs/results_summary.json`: Complete equilibria, eigenvalues, bifurcation verification errors, clinical validation metrics (RMSE, log10-RMSE, Pearson $r$), and Sobol sensitivity indices ($S_1, S_T$).
- `outputs/ligands_22_dynamical_classification.csv`: Thermodynamic $\Phi(\Delta\Delta G)$ mapping and dynamical stability classification for all 22 screened ligands.
- `outputs/solver_convergence.csv`: Convergence verification across `RK45`, `DOP853`, `Radau`, and `BDF` over `rtol` $\in [10^{-3}, 10^{-11}]$.
- `outputs/figures/fig1_framework.{pdf,png}` through `fig6_structural_bridge.{pdf,png}`.

## License & Citation

Released under the MIT License. See the Data and Code Availability section of the accompanying manuscript for GitHub/Zenodo archiving details.
