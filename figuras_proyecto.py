"""
Módulo 2: Generación de las 3 figuras finales e integración hidrostática RK4
Proyecto Final - Física Estadística
Autor: Ezequiel Guerrero

Genera:
  - figura1_ecuacion_estado.png : P(n), límites NR/UR y corrección térmica.
  - figura2_gamma_cv.png        : gamma(x_F) y C_V/(N k_B) vs T/T_F.
  - figura3_masa_radio.png      : Curva M(R) (RK4 vs DOP853 y polítropo NR) y límite M_Ch.
  - datos_masa_radio.csv        : Tabla numérica de configuraciones estelares.
"""

import csv
import time
import numpy as np
from scipy import integrate, optimize
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

# Constantes físicas fundamentales (SI, CODATA)
m_e = 9.1093837015e-31      # kg
c = 2.99792458e8            # m/s
hbar = 1.054571817e-34      # J s
k_B = 1.380649e-23          # J/K
m_u = 1.66053906660e-27     # kg
m_p = 1.67262192369e-27     # kg
G = 6.67430e-11             # m^3 kg^-1 s^-2
M_sun = 1.98847e30          # kg
R_earth = 6.371e6           # m

mu_e = 2.0                  # Composición C/O (A/Z = 2)
lambda_C = hbar / (m_e * c)
mc2 = m_e * c**2
n0 = 1.0 / (np.pi**2 * lambda_C**3)
P_scale = mc2 / (3.0 * np.pi**2 * lambda_C**3)
K_ch = m_e**4 * c**5 / (24.0 * np.pi**2 * hbar**3)
B_rho = mu_e * m_u / (3.0 * np.pi**2 * lambda_C**3)

def xF_from_n(n):
    return lambda_C * (3.0 * np.pi**2 * n)**(1.0 / 3.0)

def n_from_xF(xF):
    return (xF / lambda_C)**3 / (3.0 * np.pi**2)

def T_F_from_xF(xF):
    return mc2 * (np.sqrt(1.0 + xF**2) - 1.0) / k_B

def f_ch(x):
    return x * (2.0 * x**2 - 3.0) * np.sqrt(1.0 + x**2) + 3.0 * np.arcsinh(x)

def P0_exact(n):
    return K_ch * f_ch(xF_from_n(n))

def P0_NR(n):
    return (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) * n**(5.0 / 3.0)

def P0_UR(n):
    return (hbar * c / 4.0) * (3.0 * np.pi**2)**(1.0 / 3.0) * n**(4.0 / 3.0)

def gamma_exact(x):
    return (8.0 * x**5) / (3.0 * np.sqrt(1.0 + x**2) * f_ch(x))

def fermi_dirac(x, eta, theta):
    arg = (np.sqrt(1.0 + x**2) - 1.0 - eta) / theta
    if np.isscalar(arg):
        if arg > 700.0:
            return 0.0
        if arg < -700.0:
            return 1.0
        return 1.0 / (np.exp(arg) + 1.0)
    res = np.empty_like(arg, dtype=float)
    res[arg > 700.0] = 0.0
    res[arg < -700.0] = 1.0
    mask = (arg >= -700.0) & (arg <= 700.0)
    res[mask] = 1.0 / (np.exp(arg[mask]) + 1.0)
    return res

def _integration_bounds(eta, theta):
    x_step = np.sqrt((1.0 + eta)**2 - 1.0) if eta > 0.0 else 0.0
    eps_max = max(0.0, eta) + 45.0 * theta
    x_max = np.sqrt((1.0 + eps_max)**2 - 1.0)
    pts = []
    if x_step > 0.0:
        eps_low = max(0.0, eta - 15.0 * theta)
        eps_high = eta + 15.0 * theta
        x_low = np.sqrt((1.0 + eps_low)**2 - 1.0)
        x_high = np.sqrt((1.0 + eps_high)**2 - 1.0)
        pts = sorted(set(p for p in (x_low, x_step, x_high) if 0.0 < p < x_max))
    return x_max, x_step, pts

def n_from_eta(eta, theta):
    x_max, _, pts = _integration_bounds(eta, theta)
    val, _ = integrate.quad(
        lambda x: x**2 * fermi_dirac(x, eta, theta),
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-10, limit=200
    )
    return n0 * val

def solve_eta(n_target, T):
    theta = k_B * T / mc2
    xF = xF_from_n(n_target)
    eta_F = np.sqrt(1.0 + xF**2) - 1.0
    hi = eta_F + 2.0 * theta
    lo = eta_F - 5.0 * theta
    while n_from_eta(lo, theta) > n_target:
        lo -= max(5.0 * theta, abs(lo) + 1.0)
    while n_from_eta(hi, theta) < n_target:
        hi += max(5.0 * theta, 1.0)
    return optimize.brentq(
        lambda eta: n_from_eta(eta, theta) - n_target,
        lo, hi, xtol=1e-12, rtol=1e-12
    )

def thermo_finite_T(n_target, T):
    theta = k_B * T / mc2
    eta = solve_eta(n_target, T)
    x_max, x_step, pts = _integration_bounds(eta, theta)

    I_P, _ = integrate.quad(
        lambda x: (x**4 / np.sqrt(1.0 + x**2)) * fermi_dirac(x, eta, theta),
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-10, limit=200
    )
    P = P_scale * I_P

    if x_step > 0.0:
        xa = np.sqrt((1.0 + max(0.0, eta - 35.0 * theta))**2 - 1.0)
        xb = np.sqrt((1.0 + eta + 35.0 * theta)**2 - 1.0)
        pts_d = [x_step] if xa < x_step < xb else []
    else:
        xa, xb, pts_d = 0.0, x_max, []

    def df_deta(x):
        f = fermi_dirac(x, eta, theta)
        return f * (1.0 - f) / theta

    def df_dtheta(x):
        f = fermi_dirac(x, eta, theta)
        return (np.sqrt(1.0 + x**2) - 1.0 - eta) * f * (1.0 - f) / (theta**2)

    dn_deta, _ = integrate.quad(lambda x: x**2 * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-9, limit=200)
    dn_dtheta, _ = integrate.quad(lambda x: x**2 * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-9, limit=200)
    du_deta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-9, limit=200)
    du_dtheta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-9, limit=200)

    Cv_NkB = (n0 / n_target) * (du_dtheta - (du_deta * dn_dtheta) / dn_deta)
    xF = xF_from_n(n_target)
    Cv_somm = np.pi**2 * theta * np.sqrt(1.0 + xF**2) / (xF**2)
    return {"eta": eta, "P": P, "Cv_NkB": Cv_NkB, "Cv_somm": Cv_somm}

def solve_wd_rk4(x_c, dr=500.0, r_max=6.0e7):
    r0 = 10.0
    rho_c = B_rho * x_c**3
    M0 = (4.0 / 3.0) * np.pi * r0**3 * rho_c
    dx_c_coeff = (4.0 * np.pi * G * B_rho**2 / (24.0 * K_ch)) * x_c**2 * np.sqrt(1.0 + x_c**2)
    x0 = x_c - 0.5 * dx_c_coeff * r0**2

    def derivs(r, M, x):
        if x <= 0.0:
            return 0.0, 0.0
        dM_dr = 4.0 * np.pi * r**2 * (B_rho * x**3)
        dx_dr = -(G * M * B_rho / (8.0 * K_ch * r**2)) * np.sqrt(1.0 + x**2) / x
        return dM_dr, dx_dr

    r, M, x = r0, M0, x0
    h = min(dr, max(20.0, 2.0e4 / (1.0 + x_c)))

    while r < r_max:
        k1_M, k1_x = derivs(r, M, x)
        if x + 0.5 * h * k1_x <= 1e-6:
            frac = -x / k1_x
            return (M + frac * k1_M) / M_sun, (r + frac) / 1e3

        k2_M, k2_x = derivs(r + 0.5 * h, M + 0.5 * h * k1_M, x + 0.5 * h * k1_x)
        if x + 0.5 * h * k2_x <= 1e-6:
            frac = -x / k2_x
            return (M + frac * k2_M) / M_sun, (r + frac) / 1e3

        k3_M, k3_x = derivs(r + 0.5 * h, M + 0.5 * h * k2_M, x + 0.5 * h * k2_x)
        if x + h * k3_x <= 1e-6:
            frac = -x / k3_x
            return (M + frac * k3_M) / M_sun, (r + frac) / 1e3

        k4_M, k4_x = derivs(r + h, M + h * k3_M, x + h * k3_x)
        M_new = M + (h / 6.0) * (k1_M + 2.0 * k2_M + 2.0 * k3_M + k4_M)
        x_new = x + (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)

        if x_new <= 1e-5:
            frac = x / (x - x_new)
            return (M + frac * (M_new - M)) / M_sun, (r + frac * h) / 1e3

        r += h
        M, x = M_new, x_new

    return M / M_sun, r / 1e3

def solve_wd_dop853(x_c):
    r0 = 10.0
    rho_c = B_rho * x_c**3
    M0 = (4.0 / 3.0) * np.pi * r0**3 * rho_c
    dx_c_coeff = (4.0 * np.pi * G * B_rho**2 / (24.0 * K_ch)) * x_c**2 * np.sqrt(1.0 + x_c**2)
    x0 = x_c - 0.5 * dx_c_coeff * r0**2

    def rhs(r, y):
        M, x = y
        if x <= 0.0:
            return [0.0, 0.0]
        return [
            4.0 * np.pi * r**2 * B_rho * x**3,
            -(G * M * B_rho / (8.0 * K_ch * r**2)) * np.sqrt(1.0 + x**2) / x
        ]

    def surface(r, y):
        return y[1] - 1e-6
    surface.terminal = True
    surface.direction = -1

    sol = integrate.solve_ivp(rhs, (r0, 6.0e7), [M0, x0], method="DOP853",
                              events=surface, rtol=1e-11, atol=1e-11)
    return sol.y_events[0][0][0] / M_sun, sol.t_events[0][0] / 1e3

# Estilo gráfico uniforme
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.4,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

AZUL, ROJO, VERDE, GRIS, AMBAR = "#14325A", "#B83A2D", "#1E7B75", "#5C6670", "#C87A19"

def generar_figura_1(filename="figura1_ecuacion_estado.png"):
    print("[1/3] Generando Figura 1...")
    n_grid = np.logspace(34, 38, 120)
    P0_grid, P_NR_grid, P_UR_grid = P0_exact(n_grid), P0_NR(n_grid), P0_UR(n_grid)
    n_rel = n_from_xF(1.0)

    n_T = np.logspace(34, 38, 45)
    P_T8 = np.array([thermo_finite_T(nv, 1e8)["P"] for nv in n_T])
    dP_rel = (P_T8 - P0_exact(n_T)) / P0_exact(n_T) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.14, left=0.08, right=0.96)

    ax1.loglog(n_grid, P0_grid, color=AZUL, lw=2.2, label=r"Exacta $P_0(n)$ ($T = 0$)")
    ax1.loglog(n_T, P_T8, color=ROJO, lw=1.6, ls="-.", label="Fermi\u2013Dirac $P(n, 10^8\\,\\mathrm{K})$")
    ax1.loglog(n_grid, P_NR_grid, color=GRIS, lw=1.3, ls="--", label=r"Límite NR ($P \propto n^{5/3}$)")
    ax1.loglog(n_grid, P_UR_grid, color=VERDE, lw=1.3, ls=":", label=r"Límite UR ($P \propto n^{4/3}$)")
    ax1.axvline(n_rel, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax1.text(n_rel * 1.15, 2.2e19,
             r"$x_F = 1$" + "\n" + r"$n_{\mathrm{rel}} \approx 5.87\times 10^{35}\ \mathrm{m^{-3}}$",
             fontsize=8.0, color="#444444")
    ax1.set_xlim(1e34, 1e38)
    ax1.set_ylim(5e18, 5e25)
    ax1.set_xlabel(r"Densidad electrónica $n\ \mathrm{[m^{-3}]}$")
    ax1.set_ylabel(r"Presión $P\ \mathrm{[Pa]}$")
    ax1.set_title("(a) Ecuación de estado y límites politrópicos", color=AZUL, fontweight="bold", y=1.18)
    ax1.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    ax1_top = ax1.twiny()
    ax1_top.set_xscale("log")
    ax1_top.set_xlim(xF_from_n(1e34), xF_from_n(1e38))
    ax1_top.set_xticks([0.3, 0.5, 1.0, 2.0, 5.0])
    ax1_top.set_xticklabels(["0.3", "0.5", "1", "2", "5"])
    ax1_top.xaxis.set_minor_formatter(NullFormatter())
    ax1_top.set_xlabel(r"Parámetro de relatividad $x_F = p_F/(m_e c)$", fontsize=9, labelpad=5)

    ax2.loglog(n_grid, np.abs(P_NR_grid - P0_grid) / P0_grid * 100.0, color=GRIS, lw=1.7, ls="--",
               label=r"$|P_{\mathrm{NR}} - P_0|/P_0$ [%]")
    ax2.loglog(n_grid, np.abs(P_UR_grid - P0_grid) / P0_grid * 100.0, color=VERDE, lw=1.7, ls=":",
               label=r"$|P_{\mathrm{UR}} - P_0|/P_0$ [%]")
    ax2.loglog(n_T, dP_rel, color=ROJO, lw=1.8, ls="-.",
               label=r"Corrección térmica $\Delta P/P_0$ ($10^8\,\mathrm{K}$) [%]")
    ax2.axvline(n_rel, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax2.axhline(1.0, color="#AAAAAA", lw=0.8, ls="-", alpha=0.6)
    ax2.text(1.2e34, 1.25, "1%", fontsize=7.8, color="#666666")
    ax2.set_xlim(1e34, 1e38)
    ax2.set_ylim(1e-3, 1e3)
    ax2.set_xlabel(r"Densidad electrónica $n\ \mathrm{[m^{-3}]}$")
    ax2.set_ylabel(r"Desviación relativa [%]")
    ax2.set_title("(b) Error de aproximaciones politrópicas y efecto térmico", color=AZUL, fontweight="bold", y=1.18)
    ax2.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=8.0)

    ax2_top = ax2.twiny()
    ax2_top.set_xscale("log")
    ax2_top.set_xlim(xF_from_n(1e34), xF_from_n(1e38))
    ax2_top.set_xticks([0.3, 0.5, 1.0, 2.0, 5.0])
    ax2_top.set_xticklabels(["0.3", "0.5", "1", "2", "5"])
    ax2_top.xaxis.set_minor_formatter(NullFormatter())
    ax2_top.set_xlabel(r"Parámetro de relatividad $x_F = p_F/(m_e c)$", fontsize=9, labelpad=5)

    fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"      Guardada en {filename}")
    return fig

def generar_figura_2(filename="figura2_gamma_cv.png"):
    print("[2/3] Generando Figura 2...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.14, left=0.075, right=0.97)

    x_grid = np.logspace(-1.2, 1.3, 200)
    ax1.semilogx(x_grid, gamma_exact(x_grid), color=AZUL, lw=2.3,
                 label=r"Exacto $\gamma(x_F) = \mathrm{d}\ln P_0/\mathrm{d}\ln n$")
    ax1.axhline(5.0 / 3.0, color=GRIS, lw=1.2, ls="--", label=r"Límite NR ($\gamma = 5/3$)")
    ax1.axhline(4.0 / 3.0, color=VERDE, lw=1.2, ls=":", label=r"Umbral UR ($\gamma = 4/3$)")
    ax1.axvspan(xF_from_n(1e34), xF_from_n(1e38), color="#D8E4F0", alpha=0.45,
                label=r"Rango estudiado ($n \in [10^{34}, 10^{38}]\ \mathrm{m^{-3}}$)")
    ax1.axvline(1.0, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax1.plot(1.0, gamma_exact(1.0), "o", color=AZUL, ms=5)
    ax1.annotate(r"$\gamma(1) = 1.533$", xy=(1.0, gamma_exact(1.0)), xytext=(1.9, 1.57),
                 fontsize=8.3, color=AZUL, arrowprops=dict(arrowstyle="->", color=AZUL, lw=0.85))
    ax1.set_xlim(x_grid[0], x_grid[-1])
    ax1.set_ylim(1.30, 1.70)
    ax1.set_xlabel(r"Parámetro de relatividad $x_F = p_F/(m_e c)$")
    ax1.set_ylabel(r"Índice adiabático efectivo $\gamma$")
    ax1.set_title("(a) Transición del índice adiabático efectivo", color=AZUL, fontweight="bold", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=8.0)

    t_ratios = np.logspace(-2.5, 0.2, 42)
    casos = [
        (xF_from_n(1e34), AZUL,  r"NR ($x_F = 0.26$)"),
        (1.0,             AMBAR, r"Intermedio ($x_F = 1.00$)"),
        (xF_from_n(1e38), ROJO,  r"UR ($x_F = 5.55$)"),
    ]
    for xF_val, color, lbl in casos:
        n_val, TF_val = n_from_xF(xF_val), T_F_from_xF(xF_val)
        cv_ex, cv_so = [], []
        for tr in t_ratios:
            res = thermo_finite_T(n_val, tr * TF_val)
            cv_ex.append(res["Cv_NkB"])
            cv_so.append(res["Cv_somm"])
        ax2.loglog(t_ratios, cv_ex, color=color, lw=2.1, label=f"Fermi\u2013Dirac: {lbl}")
        ax2.loglog(t_ratios, cv_so, color=color, lw=1.2, ls="--", alpha=0.75)

    ax2.plot([], [], color="#444444", lw=1.2, ls="--", label="Expansión de Sommerfeld")
    ax2.axhline(1.5, color=GRIS, lw=1.0, ls=":", label=r"Límite clásico NR ($3/2$)")
    ax2.axhline(3.0, color=VERDE, lw=1.0, ls="-.", label=r"Límite clásico UR ($3$)")
    ax2.set_xlim(t_ratios[0], t_ratios[-1])
    ax2.set_ylim(1e-2, 6.0)
    ax2.set_xlabel(r"Temperatura reducida $T / T_F$")
    ax2.set_ylabel(r"Capacidad calorífica $C_V / (N k_B)$")
    ax2.set_title("(b) Capacidad calorífica: Fermi\u2013Dirac vs. Sommerfeld", color=AZUL, fontweight="bold", pad=10)
    ax2.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.6)

    fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"      Guardada en {filename}")
    return fig

def generar_figura_3(filename="figura3_masa_radio.png"):
    print("[3/3] Generando Figura 3 (RK4 y curva masa-radio)...")
    xc_grid = np.logspace(-0.85, 1.85, 65)
    M_rk4, R_rk4 = zip(*[solve_wd_rk4(xc) for xc in xc_grid])
    M_rk4, R_rk4 = np.array(M_rk4), np.array(R_rk4)

    # Exportar datos de la curva masa-radio a CSV
    with open("datos_masa_radio.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_c", "rho_c_kg_m-3", "M_Msun", "R_km", "R_Rearth"])
        for xc, m_v, r_v in zip(xc_grid, M_rk4, R_rk4):
            writer.writerow([xc, B_rho * xc**3, m_v, r_v, r_v / (R_earth / 1e3)])

    xi1_nr, w_nr = 3.65375374, 2.71405512
    K_NR_rho = (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) / (mu_e * m_u)**(5.0 / 3.0)
    M_nr_line = np.linspace(0.05, 1.45, 200)
    R_nr_line = xi1_nr * (5.0 * K_NR_rho / (8.0 * np.pi * G)) * (4.0 * np.pi * w_nr / (M_nr_line * M_sun))**(1.0 / 3.0) / 1e3

    omega3 = 2.01823595
    M_ch_mu = (omega3 * np.sqrt(3.0 * np.pi) / 2.0) * (hbar * c / G)**1.5 / (mu_e * m_u)**2 / M_sun
    M_ch_mp = (omega3 * np.sqrt(3.0 * np.pi) / 2.0) * (hbar * c / G)**1.5 / (mu_e * m_p)**2 / M_sun

    xc_val = np.array([0.3, 0.6, 1.0, 1.8, 3.5, 7.0, 15.0, 40.0])
    M_ref, R_ref = zip(*[solve_wd_dop853(xc) for xc in xc_val])
    M_ref, R_ref = np.array(M_ref), np.array(R_ref)

    xc_marks = [0.5, 1.0, 2.0, 5.0, 10.0]
    M_marks, R_marks = zip(*[solve_wd_rk4(xc) for xc in xc_marks])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.14, left=0.075, right=0.97)

    ax1.plot(M_rk4, R_rk4 / 1e3, color=AZUL, lw=2.3, label=r"Modelo relativista RK4 ($\mu_e = 2$)")
    ax1.plot(M_nr_line, R_nr_line / 1e3, color=GRIS, lw=1.5, ls="--",
             label=r"Polítropo NR ($n = 3/2$, $R \propto M^{-1/3}$)")
    ax1.scatter(M_ref, R_ref / 1e3, color=ROJO, s=26, zorder=5, facecolors="none", lw=1.4,
                label="Validación teórica (DOP853)")
    ax1.axvline(M_ch_mu, color=VERDE, lw=1.4, ls=":",
                label=rf"Límite de Chandrasekhar ($M_{{\mathrm{{Ch}}}} = {M_ch_mu:.3f}\,M_\odot$)")
    ax1.axhline(R_earth / 1e6, color="#AAAAAA", lw=0.85, ls="-.", alpha=0.8)
    ax1.text(0.08, R_earth / 1e6 + 0.45, r"$R_\oplus = 6.37\times 10^3\,\mathrm{km}$", fontsize=7.8, color="#555555")

    offsets = [(0.08, 1.3), (0.09, 1.2), (0.09, 1.0), (-0.32, 0.8), (-0.36, -0.8)]
    for xc_m, m_m, r_m, (dx, dy) in zip(xc_marks, M_marks, R_marks, offsets):
        ax1.plot(m_m, r_m / 1e3, "o", color=AZUL, ms=4.2, zorder=6)
        ax1.annotate(rf"$x_c={xc_m:g}$", xy=(m_m, r_m / 1e3), xytext=(m_m + dx, r_m / 1e3 + dy),
                     fontsize=7.6, color=AZUL, arrowprops=dict(arrowstyle="->", color=AZUL, lw=0.7))

    ax1.set_xlim(0.0, 1.58)
    ax1.set_ylim(0.0, 22.0)
    ax1.set_xlabel(r"Masa estelar $M / M_\odot$")
    ax1.set_ylabel(r"Radio estelar $R\ \mathrm{[10^3\ km]}$")
    ax1.set_title("(a) Relación masa\u2013radio de enanas blancas ($T = 0$)", color=AZUL, fontweight="bold", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.7)

    rho_c_grid = B_rho * xc_grid**3
    ax2.semilogx(rho_c_grid, M_rk4, color=AZUL, lw=2.3, label=r"Integración RK4 ($T = 0$, $\mu_e = 2$)")
    ax2.axhline(M_ch_mu, color=VERDE, lw=1.4, ls=":",
                label=rf"$M_{{\mathrm{{Ch}}}}(m_u) = {M_ch_mu:.3f}\,M_\odot$")
    ax2.axhline(M_ch_mp, color=ROJO, lw=1.1, ls="--", alpha=0.8,
                label=rf"$M_{{\mathrm{{Ch}}}}(m_p) = {M_ch_mp:.3f}\,M_\odot$")
    ax2.axvline(B_rho, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax2.text(B_rho * 0.65, 1.05,
             r"$x_c = 1$" + "\n" + r"$\rho_c \approx 1.95\times 10^9\ \mathrm{kg/m^3}$",
             fontsize=7.8, color="#444444", ha="right")

    ax2.set_xlim(rho_c_grid[0], rho_c_grid[-1])
    ax2.set_ylim(0.0, 1.62)
    ax2.set_xlabel(r"Densidad central $\rho_c\ \mathrm{[kg/m^3]}$")
    ax2.set_ylabel(r"Masa estelar $M / M_\odot$")
    ax2.set_title("(b) Aproximación asintótica al límite de Chandrasekhar", color=AZUL, fontweight="bold", pad=10)
    ax2.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=8.0)

    fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"      Guardada en {filename} y datos_masa_radio.csv")

    print("\n--- RESUMEN CURVA MASA-RADIO (RK4, mu_e = 2) ---")
    print(f"{'x_c':>6} | {'rho_c [kg/m^3]':>15} | {'M [M_sun]':>10} | {'R [km]':>10} | {'R/R_E':>7}")
    print("-" * 60)
    for xc in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0]:
        m_v, r_v = solve_wd_rk4(xc)
        print(f"{xc:6.2f} | {B_rho * xc**3:15.3e} | {m_v:10.4f} | {r_v:10.1f} | {r_v / 6371.0:7.3f}")
    err_max = np.max([abs(solve_wd_rk4(xc)[0] - mr) / mr for xc, mr in zip(xc_val, M_ref)]) * 100.0
    print(f"\nLímite analítico Chandrasekhar (m_u): {M_ch_mu:.4f} M_sun")
    print(f"Límite analítico Chandrasekhar (m_p): {M_ch_mp:.4f} M_sun")
    print(f"Error relativo máximo RK4 vs DOP853 : {err_max:.5f}%")
    return fig

if __name__ == "__main__":
    t0 = time.time()
    generar_figura_1()
    generar_figura_2()
    generar_figura_3()
    print(f"\nListo en {time.time() - t0:.1f} s. Cerrando las ventanas emergentes vuelve el cursor.")
    plt.show()