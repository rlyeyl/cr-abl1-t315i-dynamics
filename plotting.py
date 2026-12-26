"""
Publication-Grade IEEE TCBB Figure Generator (Vector PDF + 300 DPI PNG).

Generates all 6 figures for the manuscript:
  - fig1_framework: Multiscale structure-to-dynamics workflow & ODE interaction network (A1)
  - fig2_phase_portraits: 2x2 Phase portraits across 4 therapeutic regimes (A4)
  - fig3_bifurcation: 1D bifurcation diagrams (D, ddG) + 2D stability map of all 22 ligands (A5)
  - fig4_validation_baseline: Clinical validation (Q5), baseline comparison (Q7), & switching (A7)
  - fig5_sensitivity_convergence: Global Sobol sensitivity (Q6) & solver convergence (A6)
  - fig6_structural_bridge: Conformational bias (DFG-out vs ColabFold) & atomic contact heatmap
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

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

# IEEE TCBB publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.6,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
COL_BLUE = "#0072B2"
COL_RED = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_ORANGE = "#E69F00"
COL_SKY = "#56B4E9"
COL_DARK = "#222222"
COL_GRAY = "#7F7F7F"


def _save_fig(fig: plt.Figure, out_dirs: List[str], basename: str):
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, f"{basename}.pdf"), bbox_inches="tight", dpi=300)
        fig.savefig(os.path.join(d, f"{basename}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig1_framework(out_dirs: List[str]):
    """Fig. 1: Multiscale Structure-to-Dynamics Interaction & QSSA Reduction Diagram (A1)."""
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.3
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top",
                fontsize=7.4, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=6.8, color=COL_DARK, linespacing=1.28)

    # Stage 1: Structural Docking
    box(0.12, 2.28, 2.72, 1.82,
        "1. Structural Docking (DFG-out)",
        "WT ABL1 (2HYY) vs T315I (3IK3)\n110 AutoDock Vina runs\n22 ligands (2 controls + 20 ChEMBL)\n"
        r"$\Delta\Delta G = \Delta G_{\mathrm{3IK3}} - \Delta G_{\mathrm{2HYY}}$",
        "#EDF4FA", COL_BLUE)

    # Stage 2: Thermodynamic Bridge
    box(0.12, 0.20, 2.72, 1.62,
        "2. Thermodynamic Bridge",
        r"$\Phi = K_{d,\mathrm{mut}}/K_{d,\mathrm{WT}} = e^{\Delta\Delta G / RT}$" + "\n"
        r"$\mathrm{IC}_{50,\mathrm{mut}} = \mathrm{IC}_{50,\mathrm{WT}} \cdot \Phi$" + "\n"
        r"Imatinib: $\Delta\Delta G=+2.10 \Rightarrow 30.2\times$" + "\n"
        r"Ponatinib: $\Delta\Delta G=-0.44 \Rightarrow 0.49\times$",
        "#FEF6EC", COL_RED)

    # Arrow 1 -> 2
    ax.annotate("", xy=(1.48, 1.88), xytext=(1.48, 2.22),
                arrowprops=dict(arrowstyle="-|>", color=COL_DARK, lw=1.3))

    # Stage 3: Interaction Network (Activation / Repression)
    net_rect = patches.FancyBboxPatch(
        (3.22, 0.20), 4.22, 3.90, boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#F9FAF9", edgecolor="#444444", linewidth=1.1, linestyle="--"
    )
    ax.add_patch(net_rect)
    ax.text(5.33, 3.98, "3. CML Clonal–Immune Network (QSSA)",
            ha="center", va="top", fontsize=7.6, fontweight="bold", color=COL_DARK)

    # Nodes inside network
    def node(cx, cy, r, label, sub, fc, ec):
        circ = patches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=1.5, zorder=4)
        ax.add_patch(circ)
        ax.text(cx, cy + 0.08, label, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec, zorder=5)
        ax.text(cx, cy - 0.16, sub, ha="center", va="center", fontsize=6.4, color=COL_DARK, zorder=5)

    node(4.25, 2.55, 0.54, "WT (x)", r"$r_1(1-z)$", "#E3F1FA", COL_BLUE)
    node(6.40, 2.55, 0.54, "T315I (y)", r"$r_2(1-z)$", "#FDECE4", COL_RED)
    node(5.33, 1.00, 0.50, "Immune E*", r"$\rho/(h+z)$", "#E6F6F0", COL_GREEN)

    # TKI pill at top
    tki_box = patches.FancyBboxPatch((4.77, 3.22), 1.12, 0.40, boxstyle="round,pad=0.06",
                                     facecolor="#F6EBF3", edgecolor=COL_PURPLE, lw=1.3, zorder=4)
    ax.add_patch(tki_box)
    ax.text(5.33, 3.42, "TKI (D)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=COL_PURPLE, zorder=5)

    # Mutation arrow x -> y
    ax.annotate("", xy=(5.80, 2.70), xytext=(4.85, 2.70),
                arrowprops=dict(arrowstyle="-|>", color=COL_DARK, lw=1.2))
    ax.text(5.33, 2.84, r"mutation $\mu$", ha="center", va="bottom", fontsize=6.6, color=COL_DARK)

    # Competition double-blunt arrow between x and y
    ax.annotate("", xy=(5.80, 2.38), xytext=(4.85, 2.38),
                arrowprops=dict(arrowstyle="<->", color=COL_GRAY, lw=1.1, ls=":"))
    ax.text(5.33, 2.24, "niche comp.", ha="center", va="top", fontsize=6.3, color=COL_GRAY)

    # TKI repression on x (strong) and y (attenuated by Phi)
    ax.annotate("", xy=(4.52, 3.04), xytext=(4.90, 3.22),
                arrowprops=dict(arrowstyle="-[", color=COL_PURPLE, lw=1.4))
    ax.annotate("", xy=(6.12, 3.04), xytext=(5.74, 3.22),
                arrowprops=dict(arrowstyle="-[", color=COL_PURPLE, lw=1.4, ls="--"))
    ax.text(6.32, 3.28, r"$\Phi(\Delta\Delta G)$", ha="left", va="center", fontsize=6.6, color=COL_PURPLE)

    # Immune repression on x and y
    ax.annotate("", xy=(4.45, 2.00), xytext=(5.00, 1.42),
                arrowprops=dict(arrowstyle="-[", color=COL_GREEN, lw=1.3))
    ax.annotate("", xy=(6.20, 2.00), xytext=(5.66, 1.42),
                arrowprops=dict(arrowstyle="-[", color=COL_GREEN, lw=1.3))
    ax.text(5.33, 0.34, r"QSSA ($dE/dt \approx 0$): fast T-cell exhaustion", ha="center", va="center",
            fontsize=6.5, style="italic", color=COL_GREEN)

    # Arrow Stage 2 -> Stage 3
    ax.annotate("", xy=(3.18, 1.00), xytext=(2.90, 1.00),
                arrowprops=dict(arrowstyle="-|>", color=COL_RED, lw=1.5))

    # Stage 4: Dynamical Analysis
    box(7.80, 0.20, 2.48, 3.90,
        "4. CPMK3 Analysis",
        "• Exact nullclines &\n  fixed points (A2)\n"
        "• Jacobian & trace–det\n  stability (A3)\n"
        "• Phase portraits &\n  TFR separatrix (A4)\n"
        "• Saddle-node & TC\n  bifurcations (A5)\n"
        "• Clinical validation &\n  Sobol GSA (Q5–Q7)",
        "#F2F7F4", COL_GREEN)

    # Arrow Stage 3 -> Stage 4
    ax.annotate("", xy=(7.74, 2.15), xytext=(7.48, 2.15),
                arrowprops=dict(arrowstyle="-|>", color=COL_DARK, lw=1.5))

    _save_fig(fig, out_dirs, "fig1_framework")


def plot_fig2_phase_portraits(out_dirs: List[str]):
    """Fig. 2: 2x2 Phase Portraits with Nullclines, Vector Field, Fixed Points, and Trajectories (A4)."""
    configs = [
        ("(a) Untreated CML ($D = 0\\,\\mu$M)", CMLParams(D=0.0, K1=0.25, ddG=2.10),
         [(0.05, 0.02), (0.20, 0.55), (0.85, 0.08), (0.008, 0.004), (0.50, 0.30)]),
        ("(b) Clinical Imatinib — DFG-out 3IK3 ($D = 2.0\\,\\mu$M)", CMLParams(D=2.0, K1=0.25, ddG=2.10),
         [(0.80, 0.02), (0.70, 0.15), (0.40, 0.45), (0.20, 0.015), (0.10, 0.80)]),
        ("(c) Near Saddle-Node ($D = 4.2\\,\\mu$M)", CMLParams(D=4.2, K1=0.25, ddG=2.10),
         [(0.60, 0.05), (0.40, 0.18), (0.30, 0.55), (0.15, 0.08), (0.75, 0.20)]),
        ("(d) Rescue Therapy (Ponatinib / C451790)", CMLParams(D=0.50, K1=0.195, ddG=-1.77),
         [(0.80, 0.15), (0.50, 0.40), (0.20, 0.70), (0.70, 0.05), (0.10, 0.30)]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()

    X, Y = np.meshgrid(np.linspace(0.01, 0.95, 18), np.linspace(0.01, 0.95, 18))

    for ax, (title, p, ics) in zip(axes, configs):
        # Mask biologically infeasible region x + y > 1
        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if X[i, j] + Y[i, j] <= 0.99:
                    d = cml_ode(0.0, np.array([X[i, j], Y[i, j]]), p)
                    mag = np.hypot(d[0], d[1]) + 1e-12
                    U[i, j] = d[0] / mag
                    V[i, j] = d[1] / mag
                else:
                    U[i, j] = np.nan
                    V[i, j] = np.nan

        ax.quiver(X, Y, U, V, color="#B0B8C0", alpha=0.65, scale=26, width=0.0032, headwidth=3.5)

        # Infeasible region shade x + y > 1
        ax.fill_between([0, 1], [1, 0], [1, 1], color="#F0F0F0", alpha=0.85, zorder=1)
        ax.plot([0, 1], [1, 0], color=COL_GRAY, ls=":", lw=0.9, zorder=2)

        # Nullclines: x-nullclines (z = z1+-) and y-nullclines (z = z2+-)
        z_x = analytical_z_roots(p.r1 * (1.0 - p.mu), p.delta1, p.rho, p.h)
        z_y = analytical_z_roots(p.r2, p.delta2, p.rho, p.h)
        for idx, zx in enumerate(z_x):
            ax.plot([0, zx], [zx, 0], color=COL_BLUE, ls="--", lw=1.25,
                    label=r"$\dot{x}=0$ nullcline" if idx == 0 else None, zorder=3)
        for idx, zy in enumerate(z_y):
            ax.plot([0, zy], [zy, 0], color=COL_RED, ls="-.", lw=1.25,
                    label=r"$\dot{y}=0$ nullcline" if idx == 0 else None, zorder=3)

        # Trajectories from >= 5 distinct initial conditions
        traj_colors = [COL_DARK, "#1B9E77", "#7570B3", "#E7298A", "#A6761D"]
        for k, ic in enumerate(ics):
            sol = simulate(p, ic, (0.0, 900.0), t_eval=np.linspace(0.0, 900.0, 901))
            ax.plot(sol.y[0], sol.y[1], color=traj_colors[k % len(traj_colors)], lw=1.35, alpha=0.9, zorder=4)
            ax.scatter([ic[0]], [ic[1]], color=traj_colors[k % len(traj_colors)], s=16, marker="s", zorder=5)
            # Midpoint arrow
            mid = min(40, len(sol.t) - 2)
            ax.annotate("", xy=(sol.y[0, mid + 1], sol.y[1, mid + 1]),
                        xytext=(sol.y[0, mid], sol.y[1, mid]),
                        arrowprops=dict(arrowstyle="-|>", color=traj_colors[k % len(traj_colors)], lw=1.1), zorder=5)

        # Fixed points (filled = stable, open = saddle/unstable)
        eqs = find_all_equilibria(p)
        for e in eqs:
            if e["stable"]:
                ax.scatter([e["x"]], [e["y"]], facecolor=COL_GREEN, edgecolor=COL_DARK,
                           s=58, marker="o", linewidth=1.2, zorder=7)
            else:
                ax.scatter([e["x"]], [e["y"]], facecolor="white", edgecolor=COL_RED,
                           s=58, marker="o", linewidth=1.6, zorder=7)

        ax.set_title(title, fontsize=8.8)
        ax.set_xlim(-0.02, 0.98)
        ax.set_ylim(-0.02, 0.98)

    axes[2].set_xlabel("WT BCR-ABL1 Burden, $x = S/K$ (dimensionless)")
    axes[3].set_xlabel("WT BCR-ABL1 Burden, $x = S/K$ (dimensionless)")
    axes[0].set_ylabel("T315I Mutant Burden, $y = R/K$ (dimensionless)")
    axes[2].set_ylabel("T315I Mutant Burden, $y = R/K$ (dimensionless)")

    legend_elems = [
        Line2D([0], [0], color=COL_BLUE, ls="--", lw=1.3, label=r"$\dot{x}=0$ nullcline"),
        Line2D([0], [0], color=COL_RED, ls="-.", lw=1.3, label=r"$\dot{y}=0$ nullcline"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_GREEN, markeredgecolor=COL_DARK,
               markersize=6.5, label="Stable equilibrium"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=COL_RED,
               markeredgewidth=1.5, markersize=6.5, label="Saddle / Unstable equilibrium"),
        Line2D([0], [0], marker="s", color=COL_DARK, markersize=4.5, lw=1.2, label="Initial condition & trajectory"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save_fig(fig, out_dirs, "fig2_phase_portraits")


def plot_fig3_bifurcation(ligands_df: pd.DataFrame, out_dirs: List[str]):
    """Fig. 3: 1D Bifurcation Diagrams (D and ddG) + 2D Stability Regime Map of all 22 Ligands (A5)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))

    # --- Panel (a): 1D Bifurcation vs Imatinib Dose D ---
    ax = axes[0]
    p_base = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    bifs = analytical_bifurcation_thresholds(p_base)
    D_vals = np.linspace(0.0, 6.2, 600)

    r_up, r_lo, w_up, w_lo = [], [], [], []
    for D_val in D_vals:
        p = CMLParams(D=D_val, K1=0.25, ddG=2.10)
        zr = analytical_z_roots(p.r2, p.delta2, p.rho, p.h)
        zw = analytical_z_roots(p.r1 * (1.0 - p.mu), p.delta1, p.rho, p.h)
        r_lo.append(zr[0] if len(zr) == 2 else np.nan)
        r_up.append(zr[1] if len(zr) == 2 else np.nan)
        w_lo.append(zw[0] if len(zw) == 2 else np.nan)
        w_up.append(zw[1] if len(zw) == 2 else np.nan)

    r_up, r_lo, w_up, w_lo = map(np.array, (r_up, r_lo, w_up, w_lo))
    # Stable E_0 always at y=0
    ax.plot(D_vals, np.zeros_like(D_vals), color=COL_GREEN, lw=1.8, label=r"$E_0$ (Stable)")
    # T315I upper branch: stable for D > D_TC_switch, unstable for D < D_TC_switch
    d_sw = bifs["D_TC_switch"]
    mask_r_stab = D_vals >= d_sw
    ax.plot(D_vals[mask_r_stab], r_up[mask_r_stab], color=COL_RED, lw=1.8, label=r"$E_R^+$ (Stable)")
    ax.plot(D_vals[~mask_r_stab], r_up[~mask_r_stab], color=COL_RED, ls="--", lw=1.2)
    ax.plot(D_vals, r_lo, color=COL_RED, ls="--", lw=1.2, label=r"$E_R^-$ (Saddle)")
    # WT upper branch: stable for D < D_TC_switch
    mask_w_stab = D_vals <= d_sw
    ax.plot(D_vals[mask_w_stab], w_up[mask_w_stab], color=COL_BLUE, lw=1.8, label=r"$E_{\mathrm{WT}}^+$ (Stable)")
    ax.plot(D_vals[~mask_w_stab], w_up[~mask_w_stab], color=COL_BLUE, ls="--", lw=1.2)

    # Mark analytical bifurcation points
    ax.axvline(bifs["D_SN_T315I"], color=COL_RED, ls=":", lw=1.1)
    ax.scatter([bifs["D_SN_T315I"]], [bifs["z_SN_T315I"]], color=COL_RED, s=38, zorder=6, marker="D")
    ax.annotate(f"SN$_R$\n{bifs['D_SN_T315I']:.2f} $\\mu$M",
                xy=(bifs["D_SN_T315I"], bifs["z_SN_T315I"]),
                xytext=(bifs["D_SN_T315I"] - 1.55, 0.34), fontsize=6.8, color=COL_RED,
                arrowprops=dict(arrowstyle="->", color=COL_RED, lw=0.9))
    ax.axvline(2.0, color=COL_GRAY, ls="-.", lw=0.9)
    ax.text(2.08, 0.78, "Clinical\nImatinib\n(2 $\\mu$M)", fontsize=6.4, color=COL_DARK)

    ax.set_title("(a) Bifurcation vs. Dose $D$")
    ax.set_xlabel("Imatinib Concentration, $D$ ($\\mu$M)")
    ax.set_ylabel("Equilibrium Burden, $z^*$")
    ax.set_xlim(0, 6.2)
    ax.set_ylim(-0.04, 0.95)
    ax.legend(loc="upper right", fontsize=6.3, framealpha=0.9)

    # --- Panel (b): 1D Bifurcation vs Resistance Penalty ddG at D = 2.0 uM ---
    ax = axes[1]
    ddg_vals = np.linspace(-2.0, 2.8, 500)
    ru_d, rl_d = [], []
    for ddg in ddg_vals:
        p = CMLParams(D=2.0, K1=0.25, ddG=ddg)
        zr = analytical_z_roots(p.r2, p.delta2, p.rho, p.h)
        rl_d.append(zr[0] if len(zr) == 2 else np.nan)
        ru_d.append(zr[1] if len(zr) == 2 else np.nan)

    ax.plot(ddg_vals, np.zeros_like(ddg_vals), color=COL_GREEN, lw=1.8, label=r"$E_0$ (Stable)")
    ax.plot(ddg_vals, ru_d, color=COL_RED, lw=1.8, label=r"$E_R^+$ (Relapse)")
    ax.plot(ddg_vals, rl_d, color=COL_RED, ls="--", lw=1.2, label=r"$E_R^-$ (Saddle)")

    ddg_c = bifs["ddG_crit_at_D"]
    ax.axvline(ddg_c, color=COL_RED, ls=":", lw=1.1)
    ax.scatter([ddg_c], [bifs["z_SN_T315I"]], color=COL_RED, s=38, zorder=6, marker="D")
    ax.annotate(f"$\\Delta\\Delta G_{{\\mathrm{{crit}}}}$\n= +{ddg_c:.2f}",
                xy=(ddg_c, bifs["z_SN_T315I"]), xytext=(ddg_c - 1.45, 0.28),
                fontsize=6.6, color=COL_RED, arrowprops=dict(arrowstyle="->", color=COL_RED, lw=0.9))

    # Mark Imatinib (3IK3 vs ColabFold) and Ponatinib
    ax.axvline(2.10, color=COL_ORANGE, ls="-.", lw=1.0)
    ax.text(2.14, 0.72, "Imat.\n3IK3", fontsize=6.2, color=COL_RED)
    ax.axvline(0.16, color=COL_SKY, ls="-.", lw=1.0)
    ax.text(0.22, 0.76, "ColabFold\n(+0.16)", fontsize=6.0, color=COL_BLUE)

    ax.set_title("(b) Bifurcation vs. $\\Delta\\Delta G$")
    ax.set_xlabel("Docking Penalty, $\\Delta\\Delta G$ (kcal/mol)")
    ax.set_xlim(-2.0, 2.8)
    ax.set_ylim(-0.04, 0.95)
    ax.legend(loc="upper left", fontsize=6.0, framealpha=0.92)

    # --- Panel (c): 2D Stability Regime Map (log10(D/K1), ddG) with all 22 ligands ---
    ax = axes[2]
    ratio_grid = np.logspace(-0.5, 2.3, 300)  # D / K1
    # Exact analytical boundary: D_SN_R / K1 = Phi * eff2 / (kmax - eff2)
    # => ddG_boundary(D/K1) = RT * ln( (D/K1) * (kmax - eff2) / eff2 )
    eff2 = bifs["delta2_SN"] - p_base.d2
    ddg_bound = RT_310K * np.log(ratio_grid * (p_base.kmax - eff2) / eff2)

    ax.fill_between(np.log10(ratio_grid), ddg_bound, 3.0, color="#FDE8E1", alpha=0.85, label="T315I Relapse Zone")
    ax.fill_between(np.log10(ratio_grid), -2.2, ddg_bound, color="#E2F4EC", alpha=0.85, label="Global Eradication Zone")
    ax.plot(np.log10(ratio_grid), ddg_bound, color=COL_RED, lw=1.6, label="Analytical SN Boundary")

    # Plot all 22 ligands
    for _, row in ligands_df.iterrows():
        x_val = np.log10(max(row["D_over_K1"], 0.35))
        y_val = row["ddG_3IK3"]
        lid = row["id"]
        if lid == "Imatinib_control":
            ax.scatter([x_val], [y_val], color=COL_RED, edgecolor="black", s=58, marker="X", zorder=7)
            ax.text(x_val - 0.05, y_val + 0.14, "Imatinib", fontsize=6.5, fontweight="bold", color=COL_RED, ha="right")
        elif lid == "Ponatinib_control":
            ax.scatter([x_val], [y_val], color=COL_GREEN, edgecolor="black", s=62, marker="*", zorder=7)
            ax.text(x_val + 0.06, y_val + 0.12, "Ponatinib", fontsize=6.2, fontweight="bold", color=COL_GREEN, ha="left")
        elif lid in ("CHEMBL451790", "CHEMBL454358", "CHEMBL24828"):
            ax.scatter([x_val], [y_val], color=COL_BLUE, edgecolor="black", s=38, marker="o", zorder=6)
            short = lid.replace("CHEMBL", "C")
            if lid == "CHEMBL451790":
                ax.text(x_val - 0.05, y_val + 0.14, short, fontsize=6.0, fontweight="bold", color=COL_BLUE, ha="right")
            elif lid == "CHEMBL454358":
                ax.text(x_val + 0.08, y_val - 0.18, short, fontsize=6.0, fontweight="bold", color=COL_BLUE, ha="left")
            else:
                ax.text(x_val, y_val + 0.15, short, fontsize=6.0, fontweight="bold", color=COL_BLUE, ha="center")
        else:
            ax.scatter([x_val], [y_val], color="#555555", alpha=0.75, s=18, marker="o", zorder=5)

    ax.set_title("(c) 2D Regime Map (22 Ligands)")
    ax.set_xlabel(r"Dose-to-Potency Ratio, $\log_{10}(D / K_1)$")
    ax.set_ylabel(r"$\Delta\Delta G_{\mathrm{3IK3}}$ (kcal/mol)")
    ax.set_xlim(-0.4, 2.2)
    ax.set_ylim(-2.25, 2.75)
    ax.legend(loc="lower right", fontsize=5.6, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig3_bifurcation")


def plot_fig4_validation_baseline(val_data: Dict, out_dirs: List[str]):
    """Fig. 4: Quantitative Clinical Validation (Q5), Baseline Comparison (Q7), & Rescue Switching (A7)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))

    # --- Panel (a): Clinical Validation & Baseline Comparison ---
    ax = axes[0]
    t_clin = np.array(val_data["t_clin"])
    y_rel = np.array(val_data["y_clin_relapse_pct"])
    y_wt = np.array(val_data["y_clin_wt_pct"])

    t_fine = np.linspace(0, 360, 361)
    y0_rel = (0.80, 0.030)

    # Proposed DFG-out 3IK3
    p_prop = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    sol_prop = simulate(p_prop, y0_rel, (0, 360), t_eval=t_fine)
    z_prop = (sol_prop.y[0] + sol_prop.y[1]) * 100.0

    # Baseline 1: Linear Michor (2005)
    g1, g2 = p_prop.r1 - p_prop.delta1, p_prop.r2 - p_prop.delta2
    z_lin = (y0_rel[0] * np.exp(g1 * t_fine) + y0_rel[1] * np.exp(g2 * t_fine)) * 100.0

    # Baseline 2: ColabFold DFG-in bias
    p_cf = CMLParams(D=2.0, K1=0.25, ddG=0.16)
    sol_cf = simulate(p_cf, y0_rel, (0, 360), t_eval=t_fine)
    z_cf = np.maximum((sol_cf.y[0] + sol_cf.y[1]) * 100.0, 1e-4)

    # Sustained WT responder
    p_wt = CMLParams(D=2.0, K1=0.25, ddG=2.10, mu=0.0)
    sol_wt = simulate(p_wt, (0.80, 0.0), (0, 360), t_eval=t_fine)
    z_wt = np.maximum((sol_wt.y[0] + sol_wt.y[1]) * 100.0, 1e-4)

    ax.semilogy(t_clin, y_rel, "ko", ms=4.8, label="Clinical T315I Relapse [Michor 2005]", zorder=6)
    ax.semilogy(t_fine, z_prop, color=COL_RED, lw=2.0, label="Proposed Model (DFG-out 3IK3)")
    ax.semilogy(t_fine, np.minimum(z_lin, 2500), color=COL_ORANGE, ls="--", lw=1.4, label="Baseline 1: Linear Michor ODE")
    ax.semilogy(t_fine, z_cf, color=COL_SKY, ls="-.", lw=1.6, label="Baseline 2: ColabFold DFG-in")
    ax.semilogy(t_clin, y_wt, "s", color=COL_GREEN, ms=3.8, alpha=0.8, label="Clinical WT Responder")
    ax.semilogy(t_fine, z_wt, color=COL_GREEN, ls=":", lw=1.4)

    ax.axhline(0.1, color=COL_GRAY, ls=":", lw=0.8)
    ax.text(8, 0.13, "MMR (0.1% IS)", fontsize=6.5, color=COL_GRAY)
    ax.axhline(100.0, color=COL_DARK, ls=":", lw=0.7, alpha=0.5)
    ax.text(8, 125, "100% Carrying Cap.", fontsize=6.3, color=COL_DARK)

    ax.set_title("(a) Clinical Validation & Baseline Comparison")
    ax.set_xlabel("Time on Imatinib Therapy (days)")
    ax.set_ylabel("BCR-ABL1 / BCR Transcript (% IS)")
    ax.set_xlim(0, 365)
    ax.set_ylim(1e-4, 400)
    ax.legend(loc="lower left", fontsize=6.1, framealpha=0.92)

    # --- Panel (b): Therapeutic Switching Simulation at Day 180 ---
    ax = axes[1]
    p_im = CMLParams(D=2.0, K1=0.25, ddG=2.10)
    # Continued Imatinib
    t_c = np.linspace(0, 540, 541)
    sol_cont = simulate(p_im, y0_rel, (0, 540), t_eval=t_c)
    ax.semilogy(t_c, (sol_cont.y[0] + sol_cont.y[1]) * 100.0, color=COL_RED, lw=1.8,
                label="Continue Imatinib (Relapse)")

    switches = [
        ("Switch to Ponatinib (0.1 $\\mu$M)", CMLParams(D=0.10, K1=0.005, ddG=-0.44), COL_GREEN, "-"),
        ("Switch to CHEMBL451790 (0.5 $\\mu$M)", CMLParams(D=0.50, K1=0.195, ddG=-1.77), COL_BLUE, "--"),
        ("Switch to CHEMBL454358 (0.5 $\\mu$M)", CMLParams(D=0.50, K1=0.0302, ddG=-0.86), COL_PURPLE, "-."),
        ("Switch to CHEMBL24828 (0.5 $\\mu$M)", CMLParams(D=0.50, K1=0.860, ddG=-1.12), COL_ORANGE, ":"),
    ]
    for label, p_sec, col, ls in switches:
        t_sw, x_sw, y_sw = simulate_switching(p_im, p_sec, y0_rel, t_switch=180.0, t_end=540.0)
        z_sw = np.maximum((x_sw + y_sw) * 100.0, 1e-5)
        ax.semilogy(t_sw, z_sw, color=col, ls=ls, lw=1.7, label=label)

    ax.axvline(180.0, color=COL_DARK, ls="--", lw=1.0)
    ax.text(186, 48, "Switch\n(Day 180)", fontsize=6.6, fontweight="bold", color=COL_DARK)
    ax.axhline(0.01, color=COL_GRAY, ls=":", lw=0.8)
    ax.text(390, 0.014, "MR4 (0.01% IS)", fontsize=6.4, color=COL_GRAY)

    ax.set_title("(b) Rescue Switching Upon T315I Relapse")
    ax.set_xlabel("Treatment Time (days)")
    ax.set_ylabel("Total Leukemic Burden (% IS)")
    ax.set_xlim(0, 540)
    ax.set_ylim(1e-5, 200)
    ax.legend(loc="lower left", fontsize=6.2, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig4_validation_baseline")


def plot_fig5_sensitivity_convergence(sobol_data: Dict, conv_df: pd.DataFrame, out_dirs: List[str]):
    """Fig. 5: Global Sobol Sensitivity Indices (Q6) & Solver Convergence Verification (A6)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))

    # --- Panel (a): Global Sobol Sensitivity on Relapse Burden y* ---
    ax = axes[0]
    labels_tex = [r"$r_1$", r"$r_2$", r"$k_{\max}$", r"$\rho$", r"$h$", r"$\Delta\Delta G$", r"$D$"]
    s1 = sobol_data["Relapse_Burden_y_star"]["S1"]
    st = sobol_data["Relapse_Burden_y_star"]["ST"]
    x_pos = np.arange(len(labels_tex))
    w = 0.36

    ax.bar(x_pos - w / 2, s1, width=w, color=COL_BLUE, edgecolor=COL_DARK, lw=0.6, label="First-order ($S_1$)")
    ax.bar(x_pos + w / 2, st, width=w, color=COL_ORANGE, edgecolor=COL_DARK, lw=0.6, label="Total-order ($S_T$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_tex)
    ax.set_ylabel("Sobol Sensitivity Index")
    ax.set_xlabel("Model Parameter ($\\pm 25\\%$ biological range)")
    ax.set_title("(a) Global Sobol Sensitivity ($N = 9{,}216$)")
    ax.set_ylim(0, max(st) * 1.18)
    ax.legend(loc="upper left", fontsize=7.0)

    # --- Panel (b): Solver Convergence Study ---
    ax = axes[1]
    styles = {
        "RK45": (COL_BLUE, "o", "-"),
        "DOP853": (COL_GREEN, "s", "--"),
        "Radau": (COL_RED, "^", "-."),
        "BDF": (COL_PURPLE, "D", ":"),
    }
    for method, (col, mk, ls) in styles.items():
        sub = conv_df[conv_df["method"] == method].sort_values("rtol")
        ax.loglog(sub["rtol"], np.maximum(sub["max_abs_error"], 1e-15),
                  color=col, marker=mk, ls=ls, ms=4.5, lw=1.5, label=method)

    ax.invert_xaxis()
    ax.set_title("(b) Numerical Solver Convergence (A6)")
    ax.set_xlabel("Relative Tolerance (rtol)")
    ax.set_ylabel(r"Max Absolute Error, $\|y - y_{\mathrm{ref}}\|_\infty$")
    ax.legend(loc="lower left", fontsize=7.0)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig5_sensitivity_convergence")


def plot_fig6_structural_bridge(merged_df: pd.DataFrame, inter_df: pd.DataFrame, out_dirs: List[str]):
    """Fig. 6: Structural Conformational Bias (DFG-out vs ColabFold) & Atomic Contact Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))

    # --- Panel (a): DFG-out ddG_3IK3 vs ColabFold ddG_CF ---
    ax = axes[0]
    key_ids = ["Imatinib_control", "Ponatinib_control", "CHEMBL451790", "CHEMBL454358", "CHEMBL24828", "CHEMBL20867"]
    sub = merged_df[merged_df["id"].isin(key_ids)].copy()
    sub["short"] = sub["id"].str.replace("_control", "", regex=False).str.replace("CHEMBL", "C", regex=False)
    order_map = {k: i for i, k in enumerate(key_ids)}
    sub["ord"] = sub["id"].map(order_map)
    sub = sub.sort_values("ord")

    x = np.arange(len(sub))
    w = 0.36
    ax.bar(x - w / 2, sub["ddG_3IK3"], width=w, color=COL_RED, edgecolor=COL_DARK, lw=0.6, label=r"DFG-out ($\Delta\Delta G_{\mathrm{3IK3}}$)")
    ax.bar(x + w / 2, sub["ddG_CF"], width=w, color=COL_SKY, edgecolor=COL_DARK, lw=0.6, label=r"ColabFold DFG-in ($\Delta\Delta G_{\mathrm{CF}}$)")
    ax.axhline(0.0, color=COL_DARK, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["short"], rotation=18, ha="right")
    ax.set_ylabel(r"Resistance Penalty, $\Delta\Delta G$ (kcal/mol)")
    ax.set_title("(a) Conformational Bias: DFG-out vs. ColabFold")
    ax.legend(loc="upper right", fontsize=6.8)

    # --- Panel (b): Atomic Contact Distance Heatmap ---
    ax = axes[1]
    cols = ["res315_min_dist_A", "res315_polar_Hbond_A", "hinge_Met318_polar_A", "Glu286_polar_A", "DFG_Asp381_polar_A"]
    col_labels = ["Res315\nMin", "Res315\nH-Bond", "Hinge\nMet318", "Back\nGlu286", "DFG\nAsp381"]
    row_labels = [
        c.replace("WT_2HYY__", "WT+").replace("T315I_3IK3__", "T315I+").replace("CHEMBL", "C")
        for c in inter_df["complex"]
    ]
    mat = inter_df[cols].to_numpy(dtype=float)

    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=2.5, vmax=12.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val < 5.5 else COL_DARK
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="bold")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=7.0)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.0)
    ax.grid(False)
    ax.set_title("(b) Key Atomic Contact Distances (Å)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Distance (Å)", fontsize=7.2)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig6_structural_bridge")
