"""
Módulo 2: Generación de las 3 figuras finales e integración hidrostática RK4
Proyecto Final - Física Estadística (USFQ)
Autor: Ezequiel Guerrero

Descripción general:
    1. Calcula la ecuación de estado P(n, T), el índice adiabático gamma(x_F)
       y la capacidad calorífica C_V/(N k_B) del gas de Fermi relativista.
    2. Integra numéricamente las ecuaciones de equilibrio hidrostático newtoniano
       para enanas blancas (mu_e = 2, T = 0) usando un integrador propio RK4 y
       lo valida contra DOP853 y las soluciones exactas de Lane-Emden / Chandrasekhar.
    3. Exporta las 3 figuras en alta resolución (300 DPI), el CSV limpio y una
       copia nativa en Excel (.xlsx) con fórmulas de validación y gráfico M(R).

Salidas generadas:
  - figura1_ecuacion_estado.png : P(n), límites NR/UR y corrección térmica.
  - figura2_gamma_cv.png        : gamma(x_F) y C_V/(N k_B) vs T/T_F.
  - figura3_masa_radio.png      : Curva M(R) (RK4 vs DOP853 y polítropo NR) y límite M_Ch.
  - datos_masa_radio.csv        : Tabla numérica de configuraciones estelares (CSV).
  - datos_masa_radio.xlsx       : Copia nativa en Excel con 2 hojas, fórmulas y gráfico.
"""

import csv
import time
import numpy as np
from scipy import integrate, optimize
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.chart import ScatterChart, Reference, Series
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ==============================================================================
# 1. CONSTANTES FÍSICAS FUNDAMENTALES (SI, CODATA 2018) Y PARÁMETROS ESTELARES
# ==============================================================================
m_e = 9.1093837015e-31      # Masa en reposo del electrón [kg]
c = 2.99792458e8            # Velocidad de la luz [m/s]
hbar = 1.054571817e-34      # Constante de Planck reducida [J s]
k_B = 1.380649e-23          # Constante de Boltzmann [J/K]
m_u = 1.66053906660e-27     # Unidad de masa atómica unificada [kg]
m_p = 1.67262192369e-27     # Masa del protón [kg] (para comparar M_Ch con m_u vs m_p)
G = 6.67430e-11             # Constante de gravitación universal [m^3 kg^-1 s^-2]
M_sun = 1.98847e30          # Masa solar [kg]
R_earth = 6.371e6           # Radio terrestre medio [m]

mu_e = 2.0                  # Número de nucleones por electrón para C/O (A/Z = 2)
lambda_C = hbar / (m_e * c)                       # Longitud de onda Compton reducida [m]
mc2 = m_e * c**2                                  # Energía en reposo del electrón [J]
n0 = 1.0 / (np.pi**2 * lambda_C**3)               # Escala de densidad electrónica [m^-3]
P_scale = mc2 / (3.0 * np.pi**2 * lambda_C**3)    # Escala de presión en integrales FD [Pa]
K_ch = m_e**4 * c**5 / (24.0 * np.pi**2 * hbar**3)  # Constante de Chandrasekhar [Pa]
B_rho = mu_e * m_u / (3.0 * np.pi**2 * lambda_C**3) # Constante de densidad másica rho = B_rho * x^3 [kg/m^3]

# Separador CSV: ";" abre en columnas en Excel en español; cambiar a "," para GitHub/inglés
CSV_DELIMITER = ";"


# ==============================================================================
# 2. FUNCIONES TERMODINÁMICAS A T = 0 Y T > 0 (GAS DE FERMI RELATIVISTA)
# ==============================================================================
def xF_from_n(n):
    """Convierte densidad electrónica n [m^-3] a parámetro de relatividad x_F = p_F/(m_e c)."""
    return lambda_C * (3.0 * np.pi**2 * n)**(1.0 / 3.0)


def n_from_xF(xF):
    """Relación inversa: obtiene la densidad electrónica n [m^-3] a partir de x_F."""
    return (xF / lambda_C)**3 / (3.0 * np.pi**2)


def T_F_from_xF(xF):
    """Calcula la temperatura cinética de Fermi T_F [K] a partir de x_F."""
    return mc2 * (np.sqrt(1.0 + xF**2) - 1.0) / k_B


def f_ch(x):
    """Función analítica de Chandrasekhar f_Ch(x) para la ecuación de estado exacta a T = 0."""
    return x * (2.0 * x**2 - 3.0) * np.sqrt(1.0 + x**2) + 3.0 * np.arcsinh(x)


def P0_exact(n):
    """Presión degenerada exacta a T = 0 [Pa]."""
    return K_ch * f_ch(xF_from_n(n))


def P0_NR(n):
    """Presión en el límite politrópico no relativista (P propto n^(5/3)) [Pa]."""
    return (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) * n**(5.0 / 3.0)


def P0_UR(n):
    """Presión en el límite politrópico ultrarrelativista (P propto n^(4/3)) [Pa]."""
    return (hbar * c / 4.0) * (3.0 * np.pi**2)**(1.0 / 3.0) * n**(4.0 / 3.0)


def gamma_exact(x):
    """Índice adiabático efectivo exacto gamma(x_F) = d(ln P_0) / d(ln n) a T = 0."""
    return (8.0 * x**5) / (3.0 * np.sqrt(1.0 + x**2) * f_ch(x))


def fermi_dirac(x, eta, theta):
    """
    Distribución de Fermi-Dirac f(x; eta, theta) protegida contra overflow en exp().
    Admite tanto escalares como arreglos NumPy.
    """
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
    """
    Calcula el corte superior x_max y los puntos de partición alrededor del
    escalón de Fermi x_step = sqrt((1 + eta)^2 - 1) para cuadratura adaptativa.
    """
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
    """Integra la densidad electrónica n(eta, theta) [m^-3] mediante quad."""
    x_max, _, pts = _integration_bounds(eta, theta)
    val, _ = integrate.quad(
        lambda x: x**2 * fermi_dirac(x, eta, theta),
        0.0, x_max, points=pts, epsabs=0.0, epsrel=1e-10, limit=200
    )
    return n0 * val


def solve_eta(n_target, T):
    """Determina el potencial químico adimensional eta(n_target, T) con el método de Brent."""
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
    """
    Evalúa P(n, T), C_V/(N k_B) exacto (derivadas analíticas de f(x)) y la
    aproximación de Sommerfeld para generar las curvas de las Figuras 1 y 2.
    """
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


# ==============================================================================
# 3. EQUILIBRIO HIDROSTÁTICO NEWTONIANO: INTEGRADOR RK4 PROPIO Y VALIDACIÓN DOP853
# ==============================================================================
def solve_wd_rk4(x_c, dr=500.0, r_max=6.0e7):
    """
    Integra las ecuaciones de equilibrio hidrostático de una enana blanca (T = 0)
    usando un método propio de Runge-Kutta clásico de orden 4 (RK4):
        dM/dr = 4 pi r^2 B_rho x^3
        dx/dr = -(G M B_rho / (8 K_ch r^2)) * sqrt(1 + x^2) / x

    Parámetros:
        x_c   : parámetro de relatividad central x(0).
        dr    : paso radial máximo permitido [m].
        r_max : radio límite de seguridad para evitar bucles infinitos [m].

    Retorna:
        (M / M_sun, R [km]) en la superficie estelar donde x -> 0.
    """
    # Condiciones iniciales en r0 = 10 m mediante expansión de Taylor (evita 0/0 en r = 0)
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
    # Paso radial adaptado al tamaño estelar (entre 20 m y 500 m)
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

        # Detección de superficie (x <= 1e-5) con interpolación lineal del cruce
        if x_new <= 1e-5:
            frac = x / (x - x_new)
            return (M + frac * (M_new - M)) / M_sun, (r + frac * h) / 1e3

        r += h
        M, x = M_new, x_new

    return M / M_sun, r / 1e3


def solve_wd_dop853(x_c):
    """
    Integrador de referencia de orden 8 (Dormand-Prince DOP853 en SciPy) con
    tolerancia 1e-11 y evento terminal en x = 1e-6 para validar el método RK4.
    """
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


# ==============================================================================
# 4. EXPORTACIÓN A EXCEL (.xlsx) DE LA CURVA MASA-RADIO Y VALIDACIÓN
# ==============================================================================
def exportar_excel_masa_radio(xc_grid, M_rk4, R_rk4, xc_val, rk4_val, M_ref, R_ref,
                              M_ch_mu, M_ch_mp, filename="datos_masa_radio.xlsx"):
    """
    Genera una copia nativa en Excel (.xlsx) con valores numéricos puros,
    fórmulas dinámicas de validación y gráfico M(R) en 2 hojas:
      1. Curva_Masa_Radio     : 65 configuraciones estelares (RK4) + gráfico M(R).
      2. Resumen_y_Validacion : Configuraciones clave (hasta x_c = 100), límites
                                de Chandrasekhar y comparación RK4 vs DOP853.
    """
    if not HAS_OPENPYXL:
        print("AVISO: Instala 'openpyxl' (pip install openpyxl) para generar la copia .xlsx.")
        return

    wb = openpyxl.Workbook()

    header_fill = PatternFill(start_color="14325A", end_color="14325A", fill_type="solid")
    subhdr_fill = PatternFill(start_color="1E7B75", end_color="1E7B75", fill_type="solid")
    zebra_fill = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
    summary_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2933")
    bold_font = Font(name="Calibri", size=10, bold=True, color="14325A")
    thin_side = Side(border_style="thin", color="D3D9E2")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    # --- Hoja 1: Curva_Masa_Radio ---
    ws1 = wb.active
    ws1.title = "Curva_Masa_Radio"
    headers_1 = ["x_c", "rho_c [kg/m^3]", "M [M_sun]", "R [km]", "R/R_earth"]
    ws1.append(headers_1)
    for idx, (xc, m_v, r_v) in enumerate(zip(xc_grid, M_rk4, R_rk4), start=2):
        ws1.append([
            float(xc),
            float(B_rho * xc**3),
            float(m_v),
            float(r_v),
            f"=D{idx}/6371"  # Razón R / R_earth calculada dinámicamente
        ])

    ws1.freeze_panes = "A2"
    ws1.auto_filter.ref = f"A1:E{ws1.max_row}"
    ws1.row_dimensions[1].height = 24
    for c_idx in range(1, 6):
        cell = ws1.cell(row=1, column=c_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    formats_1 = ["0.0000", "0.000E+00", "0.00000", "#,##0.00", "0.0000"]
    for r_idx in range(2, ws1.max_row + 1):
        ws1.row_dimensions[r_idx].height = 18
        fill = zebra_fill if r_idx % 2 == 1 else None
        for c_idx in range(1, 6):
            cell = ws1.cell(row=r_idx, column=c_idx)
            cell.font = body_font
            if fill is not None:
                cell.fill = fill
            cell.border = border
            cell.alignment = Alignment(horizontal="right", vertical="center")
            cell.number_format = formats_1[c_idx - 1]

    for c_idx, width in enumerate([12, 18, 14, 14, 13], start=1):
        ws1.column_dimensions[get_column_letter(c_idx)].width = width

    # Gráfico nativo en Hoja 1: Curva Masa-Radio M(R)
    chart = ScatterChart()
    chart.title = "Relación masa–radio de enanas blancas (RK4, μ_e = 2, T = 0)"
    chart.x_axis.title = "Masa estelar M / M_sun"
    chart.y_axis.title = "Radio estelar R [km]"
    chart.legend = None
    chart.width = 16
    chart.height = 10
    xvals = Reference(ws1, min_col=3, min_row=2, max_row=len(xc_grid) + 1)
    yvals = Reference(ws1, min_col=4, min_row=1, max_row=len(xc_grid) + 1)
    serie = Series(yvals, xvals, title_from_data=True)
    serie.graphicalProperties.line.solidFill = "14325A"
    serie.marker.symbol = "none"
    chart.series.append(serie)
    ws1.add_chart(chart, "G2")

    # --- Hoja 2: Resumen_y_Validacion ---
    ws2 = wb.create_sheet("Resumen_y_Validacion")

    # Bloque A: Configuraciones de equilibrio clave (como en Tabla 2 del artículo)
    headers_2a = ["x_c", "rho_c [kg/m^3]", "M [M_sun]", "R [km]", "R/R_earth"]
    ws2.append(headers_2a)
    for c_idx in range(1, 6):
        cell = ws2.cell(row=1, column=c_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border
    ws2.row_dimensions[1].height = 24

    xc_summary = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0]
    for idx, xc in enumerate(xc_summary, start=2):
        m_v, r_v = solve_wd_rk4(xc)
        ws2.append([float(xc), float(B_rho * xc**3), float(m_v), float(r_v), f"=D{idx}/6371"])
        fill = zebra_fill if idx % 2 == 1 else None
        for c_idx in range(1, 6):
            cell = ws2.cell(row=idx, column=c_idx)
            cell.font = body_font
            if fill is not None:
                cell.fill = fill
            cell.border = border
            cell.alignment = Alignment(horizontal="right", vertical="center")
            cell.number_format = formats_1[c_idx - 1]

    # Bloque B: Validación RK4 vs DOP853 con fórmulas de error relativo porcentual
    start_val = len(xc_summary) + 4
    headers_2b = ["x_c", "M_RK4 [M_sun]", "M_DOP853 [M_sun]", "Error_M [%]",
                  "R_RK4 [km]", "R_DOP853 [km]", "Error_R [%]"]
    for c_idx, text in enumerate(headers_2b, start=1):
        cell = ws2.cell(row=start_val, column=c_idx, value=text)
        cell.font = header_font
        cell.fill = subhdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border
    ws2.row_dimensions[start_val].height = 24

    formats_2b = ["0.00", "0.0000000", "0.0000000", "0.00E+00", "#,##0.00", "#,##0.00", "0.00E+00"]
    for offset, (xc, (m_rk, r_rk), m_do, r_do) in enumerate(zip(xc_val, rk4_val, M_ref, R_ref), start=1):
        r_idx = start_val + offset
        vals = [
            float(xc), float(m_rk), float(m_do),
            f"=ABS(B{r_idx}-C{r_idx})/C{r_idx}*100",
            float(r_rk), float(r_do),
            f"=ABS(E{r_idx}-F{r_idx})/F{r_idx}*100"
        ]
        fill = zebra_fill if r_idx % 2 == 1 else None
        for c_idx, val in enumerate(vals, start=1):
            cell = ws2.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            if fill is not None:
                cell.fill = fill
            cell.border = border
            cell.alignment = Alignment(horizontal="right", vertical="center")
            cell.number_format = formats_2b[c_idx - 1]

    # Fila de resumen con máximos calculados dinámicamente y límites de Chandrasekhar
    end_val = start_val + len(xc_val)
    max_row = end_val + 1
    ws2.cell(row=max_row, column=1, value="Error máximo").font = bold_font
    ws2.cell(row=max_row, column=4, value=f"=MAX(D{start_val+1}:D{end_val})")
    ws2.cell(row=max_row, column=7, value=f"=MAX(G{start_val+1}:G{end_val})")
    for c_idx in range(1, 8):
        cell = ws2.cell(row=max_row, column=c_idx)
        cell.fill = summary_fill
        cell.border = border
        if c_idx in (4, 7):
            cell.font = bold_font
            cell.number_format = "0.00E+00"
            cell.alignment = Alignment(horizontal="right", vertical="center")

    ch_row = max_row + 2
    for offset, (label, val) in enumerate([
        ("Límite analítico Chandrasekhar (m_u) [M_sun]", M_ch_mu),
        ("Límite analítico Chandrasekhar (m_p) [M_sun]", M_ch_mp),
    ]):
        r_idx = ch_row + offset
        c1 = ws2.cell(row=r_idx, column=1, value=label)
        ws2.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=3)
        c1.font = bold_font
        c1.fill = summary_fill
        c1.border = border
        c2 = ws2.cell(row=r_idx, column=4, value=float(val))
        c2.font = bold_font
        c2.fill = summary_fill
        c2.border = border
        c2.number_format = "0.0000"
        c2.alignment = Alignment(horizontal="right", vertical="center")

    for c_idx, width in enumerate([14, 17, 17, 15, 14, 15, 14], start=1):
        ws2.column_dimensions[get_column_letter(c_idx)].width = width
    ws2.freeze_panes = "A2"

    wb.save(filename)
    print(f"      Copia en Excel guardada en {filename}")


# ==============================================================================
# 5. CONFIGURACIÓN ESTÉTICA Y GENERACIÓN DE LAS 3 FIGURAS DEL ARTÍCULO
# ==============================================================================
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
    """
    Genera la Figura 1 (dos paneles):
      (a) Ecuación de estado exacta P_0(n), isoterma a T = 10^8 K y límites NR/UR.
      (b) Error relativo porcentual de NR y UR frente a P_0 y corrección térmica a 10^8 K.
    """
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
    """
    Genera la Figura 2 (dos paneles):
      (a) Transición del índice adiabático gamma(x_F) entre 5/3 y 4/3.
      (b) Capacidad calorífica C_V/(N k_B) vs T/T_F: Fermi-Dirac exacto,
          expansión de Sommerfeld y límites clásicos de equipartición (3/2 y 3).
    """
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
    """
    Genera la Figura 3 (dos paneles), exporta 'datos_masa_radio.csv' y su copia
    'datos_masa_radio.xlsx', e imprime la validación cuantitativa RK4 vs DOP853.
    """
    print("[3/3] Generando Figura 3 (RK4 y curva masa-radio)...")
    xc_grid = np.logspace(-0.85, 1.85, 65)
    M_rk4, R_rk4 = zip(*[solve_wd_rk4(xc) for xc in xc_grid])
    M_rk4, R_rk4 = np.array(M_rk4), np.array(R_rk4)

    # Exportar la secuencia completa masa-radio a CSV con formato numérico limpio
    with open("datos_masa_radio.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=CSV_DELIMITER)
        writer.writerow(["x_c", "rho_c [kg/m^3]", "M [M_sun]", "R [km]", "R/R_earth"])
        for xc, m_v, r_v in zip(xc_grid, M_rk4, R_rk4):
            writer.writerow([
                f"{xc:.4f}",
                f"{B_rho * xc**3:.4e}",
                f"{m_v:.6f}",
                f"{r_v:.2f}",
                f"{r_v / (R_earth / 1e3):.4f}",
            ])

    # Solución politrópica analítica no relativista de Lane-Emden (n = 3/2)
    xi1_nr, w_nr = 3.65375374, 2.71405512
    K_NR_rho = (hbar**2 / (5.0 * m_e)) * (3.0 * np.pi**2)**(2.0 / 3.0) / (mu_e * m_u)**(5.0 / 3.0)
    M_nr_line = np.linspace(0.05, 1.45, 200)
    R_nr_line = xi1_nr * (5.0 * K_NR_rho / (8.0 * np.pi * G)) * (4.0 * np.pi * w_nr / (M_nr_line * M_sun))**(1.0 / 3.0) / 1e3

    # Límite analítico ultrarrelativista de Chandrasekhar (Lane-Emden n = 3)
    omega3 = 2.01823595
    M_ch_mu = (omega3 * np.sqrt(3.0 * np.pi) / 2.0) * (hbar * c / G)**1.5 / (mu_e * m_u)**2 / M_sun
    M_ch_mp = (omega3 * np.sqrt(3.0 * np.pi) / 2.0) * (hbar * c / G)**1.5 / (mu_e * m_p)**2 / M_sun

    # Puntos de validación independiente con el integrador DOP853
    xc_val = np.array([0.3, 0.6, 1.0, 1.8, 3.5, 7.0, 15.0, 40.0])
    M_ref, R_ref = zip(*[solve_wd_dop853(xc) for xc in xc_val])
    M_ref, R_ref = np.array(M_ref), np.array(R_ref)
    rk4_val = [solve_wd_rk4(xc) for xc in xc_val]

    # Exportar copia en Excel (.xlsx) con 2 hojas, fórmulas de validación y gráfico M(R)
    exportar_excel_masa_radio(xc_grid, M_rk4, R_rk4, xc_val, rk4_val, M_ref, R_ref, M_ch_mu, M_ch_mp)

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

    err_max_M = np.max([abs(m_rk - mr) / mr for (m_rk, _), mr in zip(rk4_val, M_ref)]) * 100.0
    err_max_R = np.max([abs(r_rk - rr) / rr for (_, r_rk), rr in zip(rk4_val, R_ref)]) * 100.0
    print(f"\nLímite analítico Chandrasekhar (m_u): {M_ch_mu:.4f} M_sun")
    print(f"Límite analítico Chandrasekhar (m_p): {M_ch_mp:.4f} M_sun")
    print(f"Error relativo máximo en M (RK4 vs DOP853): {err_max_M:.5e}%")
    print(f"Error relativo máximo en R (RK4 vs DOP853): {err_max_R:.5e}%")
    return fig


# ==============================================================================
# 6. PUNTO DE ENTRADA PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    t0 = time.time()
    generar_figura_1()
    generar_figura_2()
    generar_figura_3()
    print(f"\nListo en {time.time() - t0:.1f} s. Cerrando las ventanas emergentes vuelve el cursor.")
    plt.show()
