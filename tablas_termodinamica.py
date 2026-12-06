"""
Módulo 1: Cálculos termodinámicos y tablas del gas de Fermi relativista
Proyecto Final - Física Estadística
Autor: Ezequiel Guerrero

Calcula e imprime:
  1. Tabla termodinámica en n in [1e34, 1e38] m^-3 (T = 0 y T = 10^8 K).
  2. Chequeo de efectos térmicos y validez de Sommerfeld en n = 1e34 m^-3.
  3. Punto de transición relativista (x_F = 1) y desviaciones NR/UR.
Exporta los datos a 'datos_termodinamica.csv'.
"""

import csv
import numpy as np
from scipy import integrate, optimize

# Constantes físicas fundamentales (SI, CODATA)
m_e = 9.1093837015e-31      # kg
c = 2.99792458e8            # m/s
hbar = 1.054571817e-34      # J s
k_B = 1.380649e-23          # J/K
m_u = 1.66053906660e-27     # kg

lambda_C = hbar / (m_e * c)
mc2 = m_e * c**2
n0 = 1.0 / (np.pi**2 * lambda_C**3)
P_scale = mc2 / (3.0 * np.pi**2 * lambda_C**3)
K_ch = m_e**4 * c**5 / (24.0 * np.pi**2 * hbar**3)

def xF_from_n(n):
    return lambda_C * (3.0 * np.pi**2 * n)**(1.0 / 3.0)

def T_F(xF):
    return mc2 * (np.sqrt(1.0 + xF**2) - 1.0) / k_B

def f_ch(x):
    return x * (2.0 * x**2 - 3.0) * np.sqrt(1.0 + x**2) + 3.0 * np.arcsinh(x)

def P0_exact(n):
    return K_ch * f_ch(xF_from_n(n))

def P0_NR(n):
    return (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) * n**(5.0 / 3.0)

def P0_UR(n):
    return (hbar * c / 4.0) * (3.0 * np.pi**2)**(1.0 / 3.0) * n**(4.0 / 3.0)

def u0_exact(n):
    x = xF_from_n(n)
    g = x * (2.0 * x**2 + 1.0) * np.sqrt(1.0 + x**2) - np.arcsinh(x) - (8.0 / 3.0) * x**3
    return 3.0 * K_ch * g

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
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-11, limit=200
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
        lo, hi, xtol=1e-13, rtol=1e-13
    )

def thermo_finite_T(n_target, T):
    theta = k_B * T / mc2
    eta = solve_eta(n_target, T)
    x_max, x_step, pts = _integration_bounds(eta, theta)

    I_P, _ = integrate.quad(
        lambda x: (x**4 / np.sqrt(1.0 + x**2)) * fermi_dirac(x, eta, theta),
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-11, limit=200
    )
    P = P_scale * I_P

    I_u, _ = integrate.quad(
        lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * fermi_dirac(x, eta, theta),
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-11, limit=200
    )
    u = n0 * mc2 * I_u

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

    dn_deta, _ = integrate.quad(lambda x: x**2 * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    dn_dtheta, _ = integrate.quad(lambda x: x**2 * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    du_deta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    du_dtheta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)

    Cv_NkB = (n0 / n_target) * (du_dtheta - (du_deta * dn_dtheta) / dn_deta)
    xF = xF_from_n(n_target)
    Cv_somm = np.pi**2 * theta * np.sqrt(1.0 + xF**2) / (xF**2)
    return {"eta": eta, "P": P, "u": u, "Cv_NkB": Cv_NkB, "Cv_somm": Cv_somm}

if __name__ == "__main__":
    n_points = [1e34, 1e35, 1e36, 1e37, 1e38]
    T_ref = 1e8

    print("--- TABLA TERMODINÁMICA (T = 0 y T = 10^8 K) ---")
    header = (f"{'n (m^-3)':>10} | {'x_F':>6} | {'T_F (K)':>10} | {'T/T_F':>7} | "
              f"{'P0 (Pa)':>10} | {'dP/P0(%)':>8} | {'u0 (J/m3)':>10} | {'gamma':>6} | "
              f"{'Cv/NkB':>9} | {'Cv_Somm':>9} | {'err_S(%)':>8}")
    print(header)
    print("-" * len(header))

    rows = []
    for n_val in n_points:
        xF = xF_from_n(n_val)
        TF = T_F(xF)
        P0 = P0_exact(n_val)
        u0 = u0_exact(n_val)
        gam = gamma_exact(xF)
        res = thermo_finite_T(n_val, T_ref)
        dP_rel = (res["P"] - P0) / P0 * 100.0
        err_s = abs(res["Cv_somm"] - res["Cv_NkB"]) / res["Cv_NkB"] * 100.0
        print(f"{n_val:10.1e} | {xF:6.3f} | {TF:10.3e} | {T_ref/TF:7.4f} | "
              f"{P0:10.3e} | {dP_rel:8.4f} | {u0:10.3e} | {gam:6.4f} | "
              f"{res['Cv_NkB']:9.4e} | {res['Cv_somm']:9.4e} | {err_s:8.3f}")
        rows.append([n_val, xF, TF, T_ref / TF, P0, res["P"], dP_rel,
                     u0, res["u"], gam, res["Cv_NkB"], res["Cv_somm"], err_s])

    with open("datos_termodinamica.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n_m-3", "x_F", "T_F_K", "T_over_TF_at_1e8K", "P0_Pa",
                         "P_1e8K_Pa", "dP_over_P0_pct", "u0_J_m-3", "u_1e8K_J_m-3",
                         "gamma", "Cv_over_NkB", "Cv_Sommerfeld", "err_Sommerfeld_pct"])
        writer.writerows(rows)

    print("\n--- CHEQUEO TÉRMICO EN n = 10^34 m^-3 ---")
    for T_test in [1e6, 1e7, 5e7, 1e8]:
        res = thermo_finite_T(1e34, T_test)
        P0 = P0_exact(1e34)
        TF = T_F(xF_from_n(1e34))
        dP = (res["P"] - P0) / P0 * 100.0
        err_s = abs(res["Cv_somm"] - res["Cv_NkB"]) / res["Cv_NkB"] * 100.0
        mu_ratio = res["eta"] / (np.sqrt(1.0 + xF_from_n(1e34)**2) - 1.0)
        print(f"T = {T_test:.1e} K (T/TF = {T_test/TF:.4f}): mu/epsF = {mu_ratio:.5f}, "
              f"dP/P0 = {dP:.4f}%, Cv/NkB = {res['Cv_NkB']:.4e}, Somm = {res['Cv_somm']:.4e} (err = {err_s:.3f}%)")

    n_rel = 1.0 / (3.0 * np.pi**2 * lambda_C**3)
    print(f"\n--- TRANSICIÓN RELATIVISTA (x_F = 1) ---")
    print(f"n(x_F=1) = {n_rel:.4e} m^-3 | rho(mu_e=2) = {2*m_u*n_rel:.4e} kg/m^3 | "
          f"gamma(1) = {gamma_exact(1.0):.4f} | P0 = {P0_exact(n_rel):.4e} Pa")
    print(f"Desviación NR en n=1e34: {(1 - P0_exact(1e34)/P0_NR(1e34))*100:.2f}% | "
          f"Desviación UR en n=1e38: {(1 - P0_exact(1e38)/P0_UR(1e38))*100:.2f}%")
    print("\nDatos guardados en datos_termodinamica.csv")