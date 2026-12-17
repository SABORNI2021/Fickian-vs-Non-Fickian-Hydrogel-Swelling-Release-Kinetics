"""
Crank-Nicolson 1D PDE solver for solvent uptake in a hydrogel slab
(PVA-chitosan-collagen film), with Korsmeyer-Peppas parameter extraction.

Part 1: effect of cross-linking density on D_eff (pure Fickian regime)
Part 2: Fickian -> non-Fickian (anomalous) transition via a Long-Richman
        viscoelastic surface boundary condition C(L,t) = 1 - exp(-k_relax t)

Run:  python hydrogel_swelling_cn.py
Outputs: console table of n, k, R^2; results/korsmeyer_peppas_results.csv;
         figures/hydrogel_swelling.png
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.stats import linregress

# np.trapezoid exists in NumPy >= 2.0; fall back to np.trapz on older versions
_trapz = getattr(np, "trapezoid", None) or np.trapz

OUT_FIG_DIR = "figures"
OUT_RES_DIR = "results"


# ==============================================================================
# 1. CRANK-NICOLSON 1D PDE SOLVER FOR HYDROGEL SLAB
# ==============================================================================
def solve_hydrogel_diffusion(L, D_eff, t_max, Nx=101, Nt=2000, k_relax=None):
    """
    Solves dC/dt = D_eff * d^2C/dx^2 on x in [0, L] using Crank-Nicolson.

    x = 0 is the slab mid-plane (symmetry, dC/dx = 0); x = L is the surface.
    If k_relax is provided, applies Long-Richman viscoelastic boundary condition:
        C(L, t) = 1 - exp(-k_relax * t)
    Otherwise, applies pure Fickian boundary condition: C(L, t) = 1.

    Returns t (s), x (cm), and fractional uptake M_t/M_inf at each time step.
    """
    dx = L / (Nx - 1)
    dt = t_max / Nt
    x = np.linspace(0, L, Nx)
    t = np.linspace(0, t_max, Nt + 1)

    # Dimensionless Fourier mesh number
    alpha = D_eff * dt / (2.0 * dx**2)

    # Initialize normalized concentration C / C_inf
    C = np.zeros(Nx)
    M_frac = np.zeros(Nt + 1)

    # Tridiagonal LHS matrix for unknowns i = 0 .. Nx-2
    # solve_banded format: ab[0] = upper, ab[1] = main, ab[2] = lower
    N_unknowns = Nx - 1
    ab = np.zeros((3, N_unknowns))
    ab[1, :] = 1.0 + 2.0 * alpha          # main diagonal
    ab[0, 1:] = -alpha                    # upper diagonal
    ab[0, 1] = -2.0 * alpha               # symmetry BC at x=0: ghost C[-1] = C[1]
    ab[2, :-1] = -alpha                   # lower diagonal

    for n in range(1, Nt + 1):
        t_curr = t[n]
        t_prev = t[n - 1]

        # Boundary value at x = L
        if k_relax is None:
            C_L_prev = 1.0
            C_L_curr = 1.0
        else:
            C_L_prev = 1.0 - np.exp(-k_relax * t_prev)
            C_L_curr = 1.0 - np.exp(-k_relax * t_curr)

        C[-1] = C_L_prev

        # RHS vector
        b = np.zeros(N_unknowns)
        b[0] = (1.0 - 2.0 * alpha) * C[0] + 2.0 * alpha * C[1]          # symmetry node
        b[1:] = alpha * C[:-2] + (1.0 - 2.0 * alpha) * C[1:-1] + alpha * C[2:]  # interior
        b[-1] += alpha * C_L_curr        # known boundary contribution at new time level

        C[:-1] = solve_banded((1, 1), ab, b)
        C[-1] = C_L_curr

        # Total mass uptake (trapezoidal rule)
        M_frac[n] = _trapz(C, x) / L

    return t, x, M_frac


# ==============================================================================
# 2. KORSMEYER-PEPPAS PARAMETER EXTRACTION (Mt/Minf = k * t^n)
# ==============================================================================
def fit_korsmeyer_peppas(t, M_frac, lower_bound=0.05, upper_bound=0.60):
    """Fits ln(Mt/Minf) = ln(k) + n ln(t) over the valid range (5% to 60% uptake)."""
    mask = (M_frac >= lower_bound) & (M_frac <= upper_bound) & (t > 0)
    ln_t = np.log(t[mask])
    ln_M = np.log(M_frac[mask])
    slope, intercept, r_value, _, _ = linregress(ln_t, ln_M)
    return np.exp(intercept), slope, r_value**2


def main():
    os.makedirs(OUT_FIG_DIR, exist_ok=True)
    os.makedirs(OUT_RES_DIR, exist_ok=True)

    # ==========================================================================
    # 3. SIMULATION & ANALYSIS
    # ==========================================================================
    L = 0.05        # Half-thickness of film (cm) -> 1 mm total
    t_max = 3600.0  # 1 hour (s)
    D0 = 1.2e-6     # Base diffusivity in uncrosslinked network (cm^2/s)
    beta = 4.5      # Cross-linking obstruction constant

    rows = []

    # Case A: varying cross-linking density (pure Fickian)
    crosslink_densities = [0.05, 0.15, 0.30, 0.50]
    fickian_results = {}
    print("=== PART 1: EFFECT OF CROSS-LINKING DENSITY (PURE FICKIAN) ===")
    for rho_x in crosslink_densities:
        D_eff = D0 * np.exp(-beta * rho_x)
        t, x, M_frac = solve_hydrogel_diffusion(L, D_eff, t_max)
        k, n, r2 = fit_korsmeyer_peppas(t, M_frac)
        fickian_results[rho_x] = (t, M_frac, D_eff, k, n)
        print(f"rho_x = {rho_x:.2f} | D_eff = {D_eff:.2e} cm^2/s | n = {n:.3f} "
              f"| k = {k:.4f} s^-n | R^2 = {r2:.5f}")
        rows.append(("crosslinking", f"rho_x={rho_x}", D_eff, "", n, k, r2, M_frac[-1]))

    # Case B: Fickian -> anomalous, fixed D_eff at rho_x = 0.15, varying k_relax
    D_mid = D0 * np.exp(-beta * 0.15)
    tau_diff = L**2 / D_mid
    print(f"\nCharacteristic diffusion time L^2/D = {tau_diff:.0f} s")
    relaxation_rates = [None, 5e-2, 5e-3, 1.5e-3, 5e-4]
    anomalous_results = {}
    print("\n=== PART 2: FICKIAN TO NON-FICKIAN TRANSITION (VISCOELASTIC RELAXATION) ===")
    for kr in relaxation_rates:
        t, x, M_frac = solve_hydrogel_diffusion(L, D_mid, t_max, k_relax=kr)
        k, n, r2 = fit_korsmeyer_peppas(t, M_frac)
        label = "Instant (Pure Fickian)" if kr is None else f"k_r = {kr:.1e} s^-1"
        anomalous_results[label] = (t, M_frac, k, n)
        print(f"{label:24s} | n = {n:.3f} | k = {k:.5f} s^-n | R^2 = {r2:.5f}")
        rows.append(("relaxation", label, D_mid, "" if kr is None else kr, n, k, r2, M_frac[-1]))

    with open(os.path.join(OUT_RES_DIR, "korsmeyer_peppas_results.csv"), "w") as f:
        f.write("case,label,D_eff_cm2_s,k_relax_s-1,n,k_s-n,R2,Mt_Minf_at_60min\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")

    # ==========================================================================
    # 4. VISUALIZATION
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for rho_x, (t, M_frac, D_eff, k, n) in fickian_results.items():
        axes[0].plot(t / 60, M_frac, lw=2,
                     label=rf"$\rho_x={rho_x}$ ($D_{{eff}}={D_eff:.1e}$)")
    axes[0].set_title("Effect of Cross-Linking Density", fontweight="bold")
    axes[0].set_xlabel("Time (min)")
    axes[0].set_ylabel(r"Fractional Uptake ($M_t / M_\infty$)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    for label, (t, M_frac, k, n) in anomalous_results.items():
        axes[1].plot(t / 60, M_frac, lw=2, label=f"{label} (n={n:.2f})")
    axes[1].set_title("Fickian vs. Non-Fickian Swelling", fontweight="bold")
    axes[1].set_xlabel("Time (min)")
    axes[1].set_ylabel(r"Fractional Uptake ($M_t / M_\infty$)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    for label, (t, M_frac, k, n) in anomalous_results.items():
        mask = (M_frac >= 0.05) & (M_frac <= 0.60)
        axes[2].loglog(t[mask], M_frac[mask], lw=2, label=f"Slope n = {n:.2f}")
    axes[2].set_title(r"Korsmeyer–Peppas Fit ($M_t/M_\infty \leq 0.6$)", fontweight="bold")
    axes[2].set_xlabel("Time, t (s) [Log Scale]")
    axes[2].set_ylabel(r"$M_t / M_\infty$ [Log Scale]")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out_png = os.path.join(OUT_FIG_DIR, "hydrogel_swelling.png")
    fig.savefig(out_png, dpi=300)
    print(f"\nSaved figure -> {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
