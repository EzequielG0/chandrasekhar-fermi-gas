# Relativistic Fermi Gas & the Chandrasekhar Mass Limit

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Numerical_Integration-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Data_Visualization-11557C)

A computational statistical mechanics project modeling a **degenerate relativistic electron gas** across the transition from the non-relativistic to the ultra-relativistic regime, and numerically integrating the equations of hydrostatic equilibrium to obtain the **mass–radius relation $M(R)$ of white dwarfs** and recover the **Chandrasekhar mass limit**.

---

## Results Preview

### 1. Equation of State $P(n)$
![Relativistic Equation of State](figures/figura1_ecuacion_estado.png)

### 2. Effective Adiabatic Index $\gamma(x)$ & Heat Capacity $C_V / (N k_B)$
![Adiabatic Index and Heat Capacity](figures/figura2_gamma_cv.png)

### 3. White Dwarf Mass–Radius Relation $M(R)$ & Chandrasekhar Limit
![White Dwarf Mass-Radius Curve](figures/figura3_masa_radio.png)

---

## Physical & Mathematical Framework

### 1. Relativistic Degenerate Electron Gas ($T \to 0$)
Introducing the dimensionless Fermi momentum $x = \dfrac{p_F}{m_e c}$, where $p_F = \hbar(3\pi^2 n_e)^{1/3}$, the electron number density and degeneracy pressure follow from Fermi–Dirac statistics:

$$n_e(x) = \frac{m_e^3 c^3}{3\pi^2 \hbar^3}\, x^3$$

$$P(x) = \frac{m_e^4 c^5}{24\pi^2 \hbar^3}\left[ x(2x^2 - 3)\sqrt{1 + x^2} + 3\,\operatorname{arsinh}(x) \right]$$

This single analytical equation of state smoothly bridges both physical limits:
* **Non-relativistic limit ($x \ll 1$):** $P \propto n_e^{5/3}$, with effective polytropic index $\gamma = \dfrac{d \ln P}{d \ln n_e} = \dfrac{5}{3}$.
* **Ultra-relativistic limit ($x \gg 1$):** $P \propto n_e^{4/3}$, softening the equation of state down to the marginal stability threshold $\gamma = \dfrac{4}{3}$.

### 2. Low-Temperature Specific Heat
Using the Sommerfeld expansion at finite temperature ($k_B T \ll \varepsilon_F$), the electronic heat capacity scales linearly with temperature ($C_V / (N k_B) \propto T / T_F$), reflecting that only fermions within $\sim k_B T$ of the Fermi surface can be thermally excited.

### 3. Hydrostatic Equilibrium & Stellar Structure
For a cold, spherically symmetric white dwarf with mass density $\rho(r) = \mu_e m_u n_e(r)$ (typically $\mu_e \approx 2$ for He/C/O compositions), mechanical balance against Newtonian self-gravity is governed by the coupled ODE system:

$$\frac{dM}{dr} = 4\pi r^2 \rho(r), \qquad \frac{dP}{dr} = -\frac{G M(r)\rho(r)}{r^2}$$

Integrating outward from central density $\rho_c$ (parameterized by $x_c$) to the stellar surface $P(R) = 0$ yields the $M(R)$ curve. As $x_c \to \infty$, the softening of $\gamma \to 4/3$ forces the stellar radius $R \to 0$ at a finite asymptotic maximum mass, the **Chandrasekhar limit** ($M_{\text{Ch}} \approx 1.44\,M_\odot$ for $\mu_e = 2$).

---

## Repository Structure

```text
chandrasekhar-fermi-gas/
├── proyecto_fermi.py               # Core physical model & numerical calculations
├── figuras_proyecto.py             # Generates the three publication-style figures
├── tablas_termodinamica.py         # Computes thermodynamic & stellar tables
├── requirements.txt                # Python dependencies (numpy, scipy, matplotlib)
├── data/
│   ├── datos_termodinamica.csv     # Exported thermodynamic quantities across regimes
│   └── datos_masa_radio.csv        # Exported M(R) integration results
├── figures/
│   ├── figura1_ecuacion_estado.png # Equation of state P(n)
│   ├── figura2_gamma_cv.png        # Effective gamma & low-T heat capacity
│   └── figura3_masa_radio.png      # White dwarf mass-radius curve & M_Ch
└── README.md
```

---

## Getting Started

### Prerequisites
* Python 3.9+
* `numpy`, `scipy`, `matplotlib`

### Installation & Usage
```bash
git clone [https://github.com/EzequielG0/chandrasekhar-fermi-gas.git](https://github.com/EzequielG0/chandrasekhar-fermi-gas.git)
cd chandrasekhar-fermi-gas
pip install -r requirements.txt

# Run core calculations, thermodynamic tables, and figure generation
python proyecto_fermi.py
python tablas_termodinamica.py
python figuras_proyecto.py
```

---

## References

* F. Reif, *Fundamentals of Statistical and Thermal Physics*, McGraw-Hill.
* S. Chandrasekhar, *An Introduction to the Study of Stellar Structure*, University of Chicago Press.

---

## Author

**Martin Ezequiel Guerrero Guamán**  
B.S. in Physics & Mathematics — Universidad San Francisco de Quito (USFQ)  
Course: *Statistical Mechanics* (Final Project)
