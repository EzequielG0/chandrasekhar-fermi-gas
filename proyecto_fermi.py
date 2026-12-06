import numpy as np
from scipy import integrate, optimize
import matplotlib.pyplot as plt

# Constantes físicas fundamentales (CODATA SI)
m_e = 9.1093837015e-31      # kg
c = 2.99792458e8            # m/s
hbar = 1.054571817e-34      # J s
k_B = 1.380649e-23          # J/K
m_u = 1.66053906660e-27     # kg
G = 6.67430e-11             # m^3 kg^-1 s^-2
M_sun = 1.98847e30          # kg

lambda_C = hbar / (m_e * c) # longitud de onda Compton reducida (m)
mc2 = m_e * c**2            # energía en reposo del electrón (J)
n0 = 1.0 / (np.pi**2 * lambda_C**3)   # escala de densidad numérica
P_scale = mc2 / (3.0 * np.pi**2 * lambda_C**3) # escala de presión (sin el factor 1/8)
K_ch = m_e**4 * c**5 / (24.0 * np.pi**2 * hbar**3) # = P_scale / 8

print(f"lambda_C = {lambda_C:.6e} m")
print(f"m_e c^2 = {mc2:.6e} J = {mc2/1.602176634e-13:.6f} MeV")
print(f"K_ch = m_e^4 c^5 / (24 pi^2 hbar^3) = {K_ch:.6e} Pa")

# Parámetro de relatividad y cantidades a T=0
def xF_from_n(n):
    return lambda_C * (3.0 * np.pi**2 * n)**(1.0 / 3.0)

def eps_F(xF):
    return mc2 * (np.sqrt(1.0 + xF**2) - 1.0)

def T_F(xF):
    return eps_F(xF) / k_B

def f_ch(x):
    return x * (2.0 * x**2 - 3.0) * np.sqrt(1.0 + x**2) + 3.0 * np.arcsinh(x)

def P0_exact(n):
    x = xF_from_n(n)
    return K_ch * f_ch(x)

def P0_NR(n):
    # Limite no relativista: (hbar^2 / (5 m_e)) (3 pi^2)^(2/3) n^(5/3)
    return (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) * n**(5.0 / 3.0)

def P0_UR(n):
    # Limite ultrarrelativista: (hbar c / 4) (3 pi^2)^(1/3) n^(4/3)
    return (hbar * c / 4.0) * (3.0 * np.pi**2)**(1.0 / 3.0) * n**(4.0 / 3.0)

def u0_exact(n):
    x = xF_from_n(n)
    g = x * (2.0 * x**2 + 1.0) * np.sqrt(1.0 + x**2) - np.arcsinh(x) - (8.0/3.0) * x**3
    return (3.0 * K_ch) * g

def gamma_exact(x):
    return (8.0 * x**5) / (3.0 * np.sqrt(1.0 + x**2) * f_ch(x))

# Integrales de Fermi-Dirac a T > 0 (en variable adimensional x = p/(m_e c))
def fermi_dirac(x, eta, theta):
    arg = (np.sqrt(1.0 + x**2) - 1.0 - eta) / theta
    # Estabilidad numérica
    if np.isscalar(arg):
        if arg > 700:
            return 0.0
        elif arg < -700:
            return 1.0
        return 1.0 / (np.exp(arg) + 1.0)
    else:
        res = np.empty_like(arg, dtype=float)
        res[arg > 700] = 0.0
        res[arg < -700] = 1.0
        mask = (arg >= -700) & (arg <= 700)
        res[mask] = 1.0 / (np.exp(arg[mask]) + 1.0)
        return res

def n_from_eta(eta, theta):
    # Dividir intervalo alrededor del escalón de Fermi para máxima precisión
    if eta > 0:
        x_step = np.sqrt((1.0 + eta)**2 - 1.0)
    else:
        x_step = 0.0
    # Ancho característico en x donde f decae
    # sqrt(1+x^2) - 1 - eta ~ 40 theta => x_max
    eps_max = max(0.0, eta) + 45.0 * theta
    x_max = np.sqrt((1.0 + eps_max)**2 - 1.0)
    
    # Puntos de corte para quad alrededor de x_step
    pts = []
    if x_step > 0:
        eps_low = max(0.0, eta - 15.0 * theta)
        eps_high = eta + 15.0 * theta
        x_low = np.sqrt((1.0 + eps_low)**2 - 1.0)
        x_high = np.sqrt((1.0 + eps_high)**2 - 1.0)
        pts = sorted(list(set([p for p in [x_low, x_step, x_high] if 0 < p < x_max])))
    
    val, err = integrate.quad(lambda x: x**2 * fermi_dirac(x, eta, theta), 0.0, x_max,
                              points=pts, epsabs=0, epsrel=1e-11, limit=200)
    return n0 * val

def solve_eta(n_target, T):
    theta = k_B * T / mc2
    xF = xF_from_n(n_target)
    eta_F = np.sqrt(1.0 + xF**2) - 1.0
    
    # Estimación inicial: Sommerfeld para T << TF o clásico
    eta_guess = eta_F
    
    # Bracket para brentq
    # Para fermiones, mu(T) <= mu(0) = eps_F siempre (en 3D donde D'(eps)>0)
    hi = eta_F + 2.0 * theta
    lo = eta_F - 5.0 * theta
    while n_from_eta(lo, theta) > n_target:
        lo -= max(5.0 * theta, abs(lo) + 1.0)
    while n_from_eta(hi, theta) < n_target:
        hi += max(5.0 * theta, 1.0)
        
    eta_sol = optimize.brentq(lambda eta: n_from_eta(eta, theta) - n_target, lo, hi, xtol=1e-13, rtol=1e-13)
    return eta_sol

def thermo_finite_T(n_target, T):
    theta = k_B * T / mc2
    eta = solve_eta(n_target, T)
    
    x_step = np.sqrt((1.0 + eta)**2 - 1.0) if eta > 0 else 0.0
    eps_max = max(0.0, eta) + 45.0 * theta
    x_max = np.sqrt((1.0 + eps_max)**2 - 1.0)
    pts = []
    if x_step > 0:
        eps_low = max(0.0, eta - 15.0 * theta)
        eps_high = eta + 15.0 * theta
        x_low = np.sqrt((1.0 + eps_low)**2 - 1.0)
        x_high = np.sqrt((1.0 + eps_high)**2 - 1.0)
        pts = sorted(list(set([p for p in [x_low, x_step, x_high] if 0 < p < x_max])))
    
    # Presión
    I_P, _ = integrate.quad(lambda x: (x**4 / np.sqrt(1.0 + x**2)) * fermi_dirac(x, eta, theta),
                            0.0, x_max, points=pts, epsabs=0, epsrel=1e-11, limit=200)
    P = P_scale * I_P
    
    # Densidad de energía cinética
    I_u, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * fermi_dirac(x, eta, theta),
                            0.0, x_max, points=pts, epsabs=0, epsrel=1e-11, limit=200)
    u = n0 * mc2 * I_u
    
    # Capacidad calorífica exacta via derivadas analíticas de f(x)
    # df/d_eta = (1/theta) f(1-f)
    # df/d_theta = ((eps_bar - eta)/theta^2) f(1-f), con eps_bar = sqrt(1+x^2)-1
    def df_deta(x):
        f = fermi_dirac(x, eta, theta)
        return f * (1.0 - f) / theta
    
    def df_dtheta(x):
        f = fermi_dirac(x, eta, theta)
        eps_b = np.sqrt(1.0 + x**2) - 1.0
        return (eps_b - eta) * f * (1.0 - f) / (theta**2)
    
    # Para derivadas, el soporte está altamente concentrado alrededor de x_step
    if x_step > 0:
        eps_a = max(0.0, eta - 35.0 * theta)
        eps_b = eta + 35.0 * theta
        xa = np.sqrt((1.0 + eps_a)**2 - 1.0)
        xb = np.sqrt((1.0 + eps_b)**2 - 1.0)
        pts_d = [p for p in [x_step] if xa < p < xb]
    else:
        xa, xb = 0.0, x_max
        pts_d = []
        
    dn_deta, _ = integrate.quad(lambda x: x**2 * df_deta(x), xa, xb, points=pts_d, epsabs=0, epsrel=1e-10, limit=200)
    dn_dtheta, _ = integrate.quad(lambda x: x**2 * df_dtheta(x), xa, xb, points=pts_d, epsabs=0, epsrel=1e-10, limit=200)
    du_deta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_deta(x), xa, xb, points=pts_d, epsabs=0, epsrel=1e-10, limit=200)
    du_dtheta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_dtheta(x), xa, xb, points=pts_d, epsabs=0, epsrel=1e-10, limit=200)
    
    # (du/dtheta)_n = du_dtheta - (du_deta * dn_dtheta) / dn_deta
    # Cv / (N k_B) = (1 / (n k_B)) (du / dT)_n = (n0 / n) * (du_bar / dtheta)_n
    du_dtheta_n = du_dtheta - (du_deta * dn_dtheta) / dn_deta
    Cv_NkB = (n0 / n_target) * du_dtheta_n
    
    # Sommerfeld
    xF = xF_from_n(n_target)
    Cv_somm = np.pi**2 * theta * np.sqrt(1.0 + xF**2) / (xF**2)
    
    return {
        'eta': eta, 'mu_J': eta * mc2, 'P': P, 'u': u,
        'Cv_NkB': Cv_NkB, 'Cv_somm': Cv_somm
    }

# Tabla de resultados preliminares en puntos representativos del intervalo n in [1e34, 1e38] m^-3
n_points = [1e34, 1e35, 1e36, 1e37, 1e38]
T_ref = 1e8 # K (temperatura máxima del rango, donde efectos térmicos son mayores)

print("\n--- RESULTADOS PRELIMINARES (T = 0 y T = 10^8 K) ---")
header = f"{'n (m^-3)':>10} | {'x_F':>6} | {'T_F (K)':>10} | {'T/T_F':>8} | {'P0 (Pa)':>11} | {'dP/P0 (%)':>9} | {'u0 (J/m3)':>11} | {'gamma':>6} | {'Cv/NkB':>9} | {'Cv_Somm':>9} | {'err_S(%)':>8}"
print(header)
print("-" * len(header))

results_table = []
for n_val in n_points:
    xF = xF_from_n(n_val)
    TF = T_F(xF)
    P0 = P0_exact(n_val)
    u0 = u0_exact(n_val)
    gam = gamma_exact(xF)
    res_T = thermo_finite_T(n_val, T_ref)
    dP_rel = (res_T['P'] - P0) / P0 * 100.0
    err_somm = abs(res_T['Cv_somm'] - res_T['Cv_NkB']) / res_T['Cv_NkB'] * 100.0
    print(f"{n_val:10.1e} | {xF:6.3f} | {TF:10.3e} | {T_ref/TF:8.4f} | {P0:11.3e} | {dP_rel:9.4f} | {u0:11.3e} | {gam:6.4f} | {res_T['Cv_NkB']:9.4e} | {res_T['Cv_somm']:9.4e} | {err_somm:8.3f}")
    results_table.append((n_val, xF, TF, T_ref/TF, P0, res_T['P'], dP_rel, u0, res_T['u'], gam, res_T['Cv_NkB'], res_T['Cv_somm'], err_somm, res_T['eta'] / (np.sqrt(1+xF**2)-1)))

print("\n--- CHEQUEO ADICIONAL: T = 10^7 K y T = 10^6 K para n = 10^34 m^-3 ---")
for T_test in [1e6, 1e7, 5e7, 1e8]:
    res = thermo_finite_T(1e34, T_test)
    P0 = P0_exact(1e34)
    TF = T_F(xF_from_n(1e34))
    dP = (res['P'] - P0)/P0 * 100
    err_s = abs(res['Cv_somm'] - res['Cv_NkB'])/res['Cv_NkB'] * 100
    mu_ratio = res['eta'] / (np.sqrt(1 + xF_from_n(1e34)**2) - 1)
    print(f"T = {T_test:.1e} K (T/TF = {T_test/TF:.4f}): mu/epsF = {mu_ratio:.5f}, dP/P0 = {dP:.4f}%, Cv/NkB = {res['Cv_NkB']:.4e}, Somm = {res['Cv_somm']:.4e} (err = {err_s:.3f}%)")

print("\n--- TRANSICION RELATIVISTA (x_F = 1) ---")
n_rel = 1.0 / (3.0 * np.pi**2 * lambda_C**3)
print(f"n(x_F=1) = {n_rel:.4e} m^-3, rho(mu_e=2) = {2*m_u*n_rel:.4e} kg/m^3, gamma(x_F=1) = {gamma_exact(1.0):.4f}, P0 = {P0_exact(n_rel):.4e} Pa")
print(f"En n=1e34: P0/P_NR = {P0_exact(1e34)/P0_NR(1e34):.4f} (desviacion NR: {(1 - P0_exact(1e34)/P0_NR(1e34))*100:.2f}%)")
print(f"En n=1e38: P0/P_UR = {P0_exact(1e38)/P0_UR(1e38):.4f} (desviacion UR: {(1 - P0_exact(1e38)/P0_UR(1e38))*100:.2f}%)")
from matplotlib.ticker import NullFormatter

def generar_figura_preliminar(filename="figura1_eos_preliminar.png"):
    n_grid = np.logspace(34, 38, 120)
    xF_grid = xF_from_n(n_grid)
    P0_grid = P0_exact(n_grid)
    P_NR_grid = P0_NR(n_grid)
    P_UR_grid = P0_UR(n_grid)
    gamma_grid = gamma_exact(xF_grid)

    n_T = np.logspace(34, 38, 60)
    P_T8 = np.array([thermo_finite_T(nv, 1e8)["P"] for nv in n_T])
    dP_rel = (P_T8 - P0_exact(n_T)) / P0_exact(n_T) * 100.0
    n_rel = 1.0 / (3.0 * np.pi**2 * lambda_C**3)

    azul_oscuro, rojo_calido = "#14325A", "#B83A2D"
    gris_medio, verde_petroleo = "#5C6670", "#1E7B75"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.14, left=0.075, right=0.91)

    # Panel (a): Ecuación de estado P(n)
    ax1.loglog(n_grid, P0_grid, color=azul_oscuro, lw=2.2, label=r"Exacta $P_0(n)$ ($T = 0$)")
    ax1.loglog(n_T, P_T8, color=rojo_calido, lw=1.6, ls="-.", label="Fermi\u2013Dirac $P(n, 10^8\\,\\mathrm{K})$")
    ax1.loglog(n_grid, P_NR_grid, color=gris_medio, lw=1.3, ls="--", label=r"Límite NR ($P \propto n^{5/3}$)")
    ax1.loglog(n_grid, P_UR_grid, color=verde_petroleo, lw=1.3, ls=":", label=r"Límite UR ($P \propto n^{4/3}$)")
    ax1.axvline(n_rel, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax1.text(n_rel * 1.15, 2.2e19, r"$x_F = 1$" + "\n" + r"$n_{\mathrm{rel}} \approx 5.87\times 10^{35}\ \mathrm{m^{-3}}$", fontsize=8, color="#444444")
    ax1.set_xlim(1e34, 1e38)
    ax1.set_ylim(5e18, 5e25)
    ax1.set_xlabel(r"Densidad electrónica $n\ \mathrm{[m^{-3}]}$")
    ax1.set_ylabel(r"Presión $P\ \mathrm{[Pa]}$")
    ax1.set_title("(a) Ecuación de estado y límites politrópicos", color=azul_oscuro, fontweight="bold", y=1.18)
    ax1.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")
    ax1.legend(loc="upper left", fontsize=8.4)

    ax1_top = ax1.twiny()
    ax1_top.set_xscale("log")
    ax1_top.set_xlim(xF_from_n(1e34), xF_from_n(1e38))
    ax1_top.set_xticks([0.3, 0.5, 1.0, 2.0, 5.0])
    ax1_top.set_xticklabels(["0.3", "0.5", "1", "2", "5"])
    ax1_top.xaxis.set_minor_formatter(NullFormatter())
    ax1_top.set_xlabel(r"Parámetro de relatividad $x_F = p_F/(m_e c)$", fontsize=9, labelpad=5)

    # Panel (b): Índice adiabático y corrección térmica
    ax2.semilogx(n_grid, gamma_grid, color=azul_oscuro, lw=2.2, label=r"$\gamma(x_F) = \mathrm{d}\ln P_0 / \mathrm{d}\ln n$")
    ax2.axhline(5.0 / 3.0, color=gris_medio, lw=1.1, ls="--", label=r"Límite NR ($\gamma = 5/3$)")
    ax2.axhline(4.0 / 3.0, color=verde_petroleo, lw=1.1, ls=":", label=r"Umbral UR ($\gamma = 4/3$)")
    ax2.axvline(n_rel, color="#888888", lw=0.9, ls="--", alpha=0.8)
    ax2.plot(n_rel, gamma_exact(1.0), "o", color=azul_oscuro, ms=5)
    ax2.annotate(r"$\gamma(1) = 1.533$", xy=(n_rel, gamma_exact(1.0)), xytext=(n_rel * 2.0, 1.568),
                 fontsize=8.3, color=azul_oscuro, arrowprops=dict(arrowstyle="->", color=azul_oscuro, lw=0.85))
    ax2.set_xlim(1e34, 1e38)
    ax2.set_ylim(1.30, 1.70)
    ax2.set_xlabel(r"Densidad electrónica $n\ \mathrm{[m^{-3}]}$")
    ax2.set_ylabel(r"Índice adiabático efectivo $\gamma$", color=azul_oscuro)
    ax2.tick_params(axis="y", labelcolor=azul_oscuro)
    ax2.set_title("(b) Ablandamiento relativista y corrección térmica", color=azul_oscuro, fontweight="bold", y=1.18)
    ax2.grid(True, which="major", ls=":", lw=0.6, color="#CCCCCC")

    ax2_r = ax2.twinx()
    ax2_r.semilogy(n_T, dP_rel, color=rojo_calido, lw=1.6, ls="-.", label=r"$\Delta P/P_0$ a $10^8\,\mathrm{K}$ [%]")
    ax2_r.set_ylabel(r"Corrección térmica $\Delta P/P_0$ a $10^8\,\mathrm{K}$ [%]", color=rojo_calido, labelpad=6)
    ax2_r.tick_params(axis="y", labelcolor=rojo_calido)
    ax2_r.set_ylim(1e-3, 2e2)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.0)

    ax2_top = ax2.twiny()
    ax2_top.set_xscale("log")
    ax2_top.set_xlim(xF_from_n(1e34), xF_from_n(1e38))
    ax2_top.set_xticks([0.3, 0.5, 1.0, 2.0, 5.0])
    ax2_top.set_xticklabels(["0.3", "0.5", "1", "2", "5"])
    ax2_top.xaxis.set_minor_formatter(NullFormatter())
    ax2_top.set_xlabel(r"Parámetro de relatividad $x_F = p_F/(m_e c)$", fontsize=9, labelpad=5)

    plt.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"Figura guardada en {filename}")
    plt.show()

generar_figura_preliminar()