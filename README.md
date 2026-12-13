# Relativistic Fermi Gas & the Chandrasekhar Mass Limit

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Numerical_Integration-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Data_Visualization-11557C)
![OpenPyXL](https://img.shields.io/badge/OpenPyXL-Excel_Export-217346)

A computational statistical mechanics project modeling the interior of a **carbon–oxygen white dwarf ($\mu_e = 2$)** as a **degenerate relativistic electron gas** in the grand canonical ensemble across $n \in [10^{34}, 10^{38}]\,\mathrm{m}^{-3}$ ($x_F \in [0.26, 5.55]$) and $T \in [10^6, 10^8]\,\mathrm{K}$. It evaluates exact finite-temperature Fermi–Dirac integrals and numerically integrates Newtonian hydrostatic equilibrium via RK4 to obtain the **mass–radius relation $M(R)$** and recover the **Chandrasekhar mass limit**.

---

## Results Preview

### 1. Equation of State $P(n, T)$ & Thermal Corrections
![Relativistic Equation of State](figures/figura1_ecuacion_estado.png)

### 2. Effective Adiabatic Index $\gamma(x_F)$ & Heat Capacity $C_V / (N k_B)$
![Adiabatic Index and Heat Capacity](figures/figura2_gamma_cv.png)

### 3. White Dwarf Mass–Radius Relation $M(R)$ & Chandrasekhar Limit
![White Dwarf Mass-Radius Curve](figures/figura3_masa_radio.png)

---

## Physical & Mathematical Framework

### 1. Relativistic Degenerate Electron Gas ($T = 0$ & $T > 0$)
Introducing the dimensionless Fermi momentum $x_F = \dfrac{p_F}{m_e c}$, where $p_F = \hbar(3\pi^2 n)^{1/3}$, the electron number density and zero-temperature degeneracy pressure follow from Fermi–Dirac statistics in the grand canonical ensemble:

$$n(x_F) = \frac{m_e^3 c^3}{3\pi^2 \hbar^3} x_F^3$$

$$P_0(x_F) = \frac{m_e^4 c^5}{24\pi^2 \hbar^3}\left[ x_F(2x_F^2 - 3)\sqrt{1 + x_F^2} + 3\,\mathrm{arsinh}(x_F) \right]$$

This single analytical equation of state smoothly bridges both physical limits:
- **Non-relativistic limit ($x_F \ll 1$):** $P_0 \propto n^{5/3}$, with effective adiabatic index $\gamma = \dfrac{d \ln P_0}{d \ln n} \to \dfrac{5}{3}$.
- **Ultra-relativistic limit ($x_F \gg 1$):** $P_0 \propto n^{4/3}$, softening the equation of state down to the marginal stability threshold $\gamma \to \dfrac{4}{3}$.

At finite temperature ($T > 0$), the chemical potential $\mu(n, T)$ is obtained by inverting the exact Fermi–Dirac density integral via Brent's method (`scipy.optimize.brentq`) and adaptive quadrature (`scipy.integrate.quad`).

### 2. Electronic Heat Capacity: Fermi–Dirac vs. Sommerfeld
Using analytical derivatives of the Fermi–Dirac distribution to avoid finite-difference noise, we compute $C_V / (N k_B)$ exactly across all degeneracy regimes and compare it against the first-order relativistic Sommerfeld expansion ($C_V / (N k_B) \propto T / T_F$, accurate to $< 0.8\%$ for $T/T_F \lesssim 0.05$) and the classical equipartition limits ($3/2$ NR, $3$ UR).

### 3. Hydrostatic Equilibrium & Stellar Structure
For a cold ($T = 0$), spherically symmetric white dwarf with mass density $\rho(r) = \mu_e m_u n(r)$ ($\mu_e = 2$ for $^{12}\mathrm{C}/^{16}\mathrm{O}$), mechanical balance against Newtonian self-gravity is governed by:

$$\frac{dM}{dr} = 4\pi r^2 \rho(r), \qquad \frac{dP}{dr} = -\frac{G M(r)\rho(r)}{r^2}$$

Integrating outward from central parameter $x_c$ to the stellar surface ($x \to 0$) with a custom 4th-order Runge–Kutta solver (**RK4**, validated against SciPy's **DOP853** with $< 10^{-5}\%$ relative error in mass, as well as exact Lane–Emden polytropes $n = 3/2$ and $n = 3$) yields the $M(R)$ curve. As $x_c \to \infty$, relativistic softening ($\gamma \to 4/3$) forces $R \to 0$ at a finite asymptotic maximum mass, the **Chandrasekhar limit**:
- $M_{\mathrm{Ch}} = 1.456\,M_\odot$ (using $m_u$, $\mu_e = 2$)
- $M_{\mathrm{Ch}} = 1.435\,M_\odot$ (using $m_p$, $\mu_e = 2$)

---

## Repository Structure

```text
chandrasekhar-fermi-gas/
├── tablas_termodinamica.py         # Module 1: Exact T=0 & T>0 thermodynamics + CSV/Excel export
├── figuras_proyecto.py             # Module 2: RK4/DOP853 hydrostatic solver, 3 figures & CSV/Excel export
├── articulo_proyecto_final.tex     # LaTeX source of the 4-page scientific article
├── presentacion_proyecto_final.tex # LaTeX Beamer source of the oral presentation
├── requirements.txt                # Python dependencies (numpy, scipy, matplotlib, openpyxl)
├── data/
│   ├── datos_termodinamica.csv     # Exported thermodynamic quantities across regimes (SI, UTF-8 BOM)
│   ├── datos_termodinamica.xlsx    # Native Excel workbook (3 sheets, formulas & chart)
│   ├── datos_masa_radio.csv        # Exported M(R) integration results (RK4, mu_e = 2)
│   └── datos_masa_radio.xlsx       # Native Excel workbook (2 sheets, DOP853 validation & M(R) chart)
├── figures/
│   ├── figura1_ecuacion_estado.png # Equation of state P(n, T) & polytropic/thermal errors
│   ├── figura2_gamma_cv.png        # Effective adiabatic index gamma(x_F) & C_V/(N k_B)
│   └── figura3_masa_radio.png      # White dwarf mass-radius curve M(R) & M_Ch
└── README.md
```

---

## Getting Started

### Prerequisites
- Python 3.9+
- `numpy`, `scipy`, `matplotlib`, `openpyxl`

### Installation & Usage
```bash
git clone https://github.com/EzequielG0/chandrasekhar-fermi-gas.git
cd chandrasekhar-fermi-gas
pip install -r requirements.txt

# 1. Compute thermodynamic tables and export datos_termodinamica.csv & .xlsx
python tablas_termodinamica.py

# 2. Run RK4/DOP853 hydrostatic integration, generate the 3 figures, and export datos_masa_radio.csv & .xlsx
python figuras_proyecto.py
```

---

## References

- F. Reif, *Fundamentals of Statistical and Thermal Physics*, McGraw-Hill, 1965.
- R. K. Pathria & P. D. Beale, *Statistical Mechanics*, 4th ed., Academic Press, 2021.
- S. Chandrasekhar, "The highly collapsed configurations of a stellar mass (second paper)", *Mon. Not. R. Astron. Soc.*, vol. 95, pp. 207–225, 1935.
- S. L. Shapiro & S. A. Teukolsky, *Black Holes, White Dwarfs, and Neutron Stars*, Wiley, 1983.

---

## Author

**Martin Ezequiel Guerrero Guamán**  
B.S. in Physics & Mathematics — Universidad San Francisco de Quito (USFQ)  
Course: *Statistical Mechanics* (Final Project)