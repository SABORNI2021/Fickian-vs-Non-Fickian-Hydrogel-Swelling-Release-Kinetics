# Hydrogel Slab Swelling: Crank–Nicolson Solver + Korsmeyer–Peppas Fit

Simulates solvent uptake in a 1 mm PVA–chitosan–collagen hydrogel film using a
1D Crank–Nicolson finite-difference solver, then extracts the Korsmeyer–Peppas
release exponent *n* from the simulated curves.

## Files
| File | Purpose |
|---|---|
| `hydrogel_swelling_cn.py` | Solver, Korsmeyer–Peppas fit, simulations and plots |
| `requirements.txt` | Python dependencies |
| `figures/hydrogel_swelling.png` | 3-panel figure (made when you run the script) |
| `results/korsmeyer_peppas_results.csv` | n, k, R², D_eff, final uptake for every case (made when you run the script) |

## Setup and run
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python hydrogel_swelling_cn.py
```
Python 3.9+ works. The script runs on NumPy 1.x and 2.x (it falls back to `np.trapz` when `np.trapezoid` is not available).

## Model
- PDE: ∂C/∂t = D_eff ∂²C/∂x² on 0 ≤ x ≤ L (L = 0.05 cm half-thickness)
- x = 0: symmetry (mid-plane), ∂C/∂x = 0
- x = L, Fickian case: C = 1
- x = L, viscoelastic case (Long–Richman): C = 1 − exp(−k_relax·t)
- Cross-linking effect: D_eff = D0·exp(−β·ρx), D0 = 1.2×10⁻⁶ cm²/s, β = 4.5
- Grid: Nx = 101, Nt = 2000, t_max = 3600 s
- Korsmeyer–Peppas: Mt/M∞ = k·tⁿ, fitted on a log–log scale over 0.05 ≤ Mt/M∞ ≤ 0.60

## Expected output
| Case | n | R² |
|---|---|---|
| ρx = 0.05 / 0.15 / 0.30 / 0.50 (Fickian) | ≈ 0.50 | > 0.9999 |
| k_relax = 5e-2 s⁻¹ | 0.57 | 0.992 |
| k_relax = 5e-3 s⁻¹ | 0.88 | 0.985 |
| k_relax = 1.5e-3 s⁻¹ | 1.10 | 0.994 |
| k_relax = 5e-4 s⁻¹ | 1.20 | 0.996 |

Interpretation for a thin film: n ≈ 0.5 means Fickian diffusion, 0.5 < n < 1 means anomalous transport, and n ≥ 1 means Case II or Super Case II transport.

## Changing parameters
Edit the values at the top of `main()`: `L`, `t_max`, `D0`, `beta`,
`crosslink_densities`, and `relaxation_rates`. To get a finer grid, pass `Nx`/`Nt` to `solve_hydrogel_diffusion`.
