# tablas_termodinamica.py
# Calculos termodinamicos del gas de Fermi relativista (T = 0 y T > 0)
# Exporta datos_termodinamica.csv y datos_termodinamica.xlsx

import csv
import numpy as np
from scipy import integrate, optimize

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.chart import ScatterChart, Reference, Series
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# Constantes fisicas SI (CODATA 2018)
m_e = 9.1093837015e-31      # kg
c = 2.99792458e8            # m/s
hbar = 1.054571817e-34      # J s
k_B = 1.380649e-23          # J/K
m_u = 1.66053906660e-27     # kg

# Escalas naturales para adimensionalizar las integrales en x = p / (m_e c)
lambda_C = hbar / (m_e * c)
mc2 = m_e * c**2
n0 = 1.0 / (np.pi**2 * lambda_C**3)
P_scale = mc2 / (3.0 * np.pi**2 * lambda_C**3)
K_ch = m_e**4 * c**5 / (24.0 * np.pi**2 * hbar**3)

CSV_DELIMITER = ";"  # ";" para Excel en espanol (cambiar a "," si se abre en ingles/GitHub)


# --- Regimen degenerado (T = 0) ---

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


# --- Regimen a temperatura finita (T > 0) ---

def fermi_dirac(x, eta, theta):
    # Recorte en +/-700 para evitar overflow en exp()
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
    # Parte el dominio alrededor del escalon de Fermi para que quad no pierda precision cuando theta << eta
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
    # Invierte n(eta, theta) = n_target con brentq expandiendo el intervalo desde eta_F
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

    # Las derivadas de f(x) solo son apreciables cerca de x_step (factor f*(1-f))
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

    # C_V exacto a densidad constante usando derivadas analiticas (sin diferencias finitas)
    dn_deta, _ = integrate.quad(lambda x: x**2 * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    dn_dtheta, _ = integrate.quad(lambda x: x**2 * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    du_deta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_deta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)
    du_dtheta, _ = integrate.quad(lambda x: x**2 * (np.sqrt(1.0 + x**2) - 1.0) * df_dtheta(x), xa, xb, points=pts_d, epsabs=0.0, epsrel=1e-10, limit=200)

    Cv_NkB = (n0 / n_target) * (du_dtheta - (du_deta * dn_dtheta) / dn_deta)
    xF = xF_from_n(n_target)
    Cv_somm = np.pi**2 * theta * np.sqrt(1.0 + xF**2) / (xF**2)
    return {"eta": eta, "P": P, "u": u, "Cv_NkB": Cv_NkB, "Cv_somm": Cv_somm}


# --- Exportacion a Excel (.xlsx) ---

def exportar_excel_termodinamica(rows_num, chequeo_rows, transicion_info,
                                 filename="datos_termodinamica.xlsx"):
    if not HAS_OPENPYXL:
        print("Nota: instala openpyxl (pip install openpyxl) para generar la copia .xlsx.")
        return

    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="14325A", end_color="14325A", fill_type="solid")
    zebra_fill = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
    accent_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2933")
    bold_font = Font(name="Calibri", size=10, bold=True, color="14325A")
    thin_side = Side(border_style="thin", color="D3D9E2")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    def _style_sheet(ws, headers, num_formats):
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
        ws.row_dimensions[1].height = 24
        for col_idx, text in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col_idx, value=text)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border
        for r_idx in range(2, ws.max_row + 1):
            ws.row_dimensions[r_idx].height = 19
            fill = zebra_fill if r_idx % 2 == 1 else None
            for c_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.font = body_font
                if fill is not None:
                    cell.fill = fill
                cell.border = border
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if num_formats[c_idx - 1]:
                    cell.number_format = num_formats[c_idx - 1]
        for c_idx in range(1, len(headers) + 1):
            col_letter = get_column_letter(c_idx)
            max_len = max(len(str(ws.cell(row=r, column=c_idx).value or "")) for r in range(1, ws.max_row + 1))
            ws.column_dimensions[col_letter].width = max(13, min(max_len + 4, 24))

    ws1 = wb.active
    ws1.title = "Termodinamica"
    headers_1 = [
        "n [m^-3]", "x_F", "T_F [K]", "T/T_F (10^8 K)", "P_0 [Pa]",
        "P(10^8 K) [Pa]", "dP/P_0 [%]", "u_0 [J/m^3]", "u(10^8 K) [J/m^3]",
        "gamma", "C_V/(N k_B)", "C_V_Sommerfeld", "Error_Sommerfeld [%]"
    ]
    ws1.append(headers_1)
    for idx, r in enumerate(rows_num, start=2):
        ws1.append([
            float(r["n"]), float(r["xF"]), float(r["TF"]),
            f"=1E8/C{idx}",
            float(r["P0"]), float(r["P_T8"]),
            f"=(F{idx}-E{idx})/E{idx}*100",
            float(r["u0"]), float(r["u_T8"]),
            float(r["gamma"]), float(r["Cv_NkB"]), float(r["Cv_somm"]),
            f"=ABS(L{idx}-K{idx})/K{idx}*100"
        ])
    formats_1 = [
        "0.0E+00", "0.0000", "0.000E+00", "0.0000", "0.000E+00",
        "0.000E+00", "0.0000", "0.000E+00", "0.000E+00",
        "0.0000", "0.00000", "0.00000", "0.000"
    ]
    _style_sheet(ws1, headers_1, formats_1)

    chart = ScatterChart()
    chart.title = "Indice adiabatico efectivo gamma(x_F)"
    chart.x_axis.title = "Parametro de relatividad x_F"
    chart.y_axis.title = "Indice adiabatico efectivo gamma"
    chart.legend = None
    chart.width = 16
    chart.height = 9.5
    xvals = Reference(ws1, min_col=2, min_row=2, max_row=len(rows_num) + 1)
    yvals = Reference(ws1, min_col=10, min_row=1, max_row=len(rows_num) + 1)
    serie = Series(yvals, xvals, title_from_data=True)
    serie.graphicalProperties.line.solidFill = "14325A"
    serie.marker.symbol = "circle"
    serie.marker.size = 7
    chart.series.append(serie)
    ws1.add_chart(chart, "A9")

    ws2 = wb.create_sheet("Chequeo_Termico")
    headers_2 = [
        "T [K]", "T/T_F", "mu / eps_F", "P_0 [Pa]", "P(T) [Pa]",
        "dP/P_0 [%]", "C_V/(N k_B)", "C_V_Sommerfeld", "Error_Sommerfeld [%]"
    ]
    ws2.append(headers_2)
    for idx, r in enumerate(chequeo_rows, start=2):
        ws2.append([
            float(r["T"]), float(r["T_over_TF"]), float(r["mu_ratio"]),
            float(r["P0"]), float(r["P_T"]),
            f"=(E{idx}-D{idx})/D{idx}*100",
            float(r["Cv_NkB"]), float(r["Cv_somm"]),
            f"=ABS(H{idx}-G{idx})/G{idx}*100"
        ])
    formats_2 = [
        "0.0E+00", "0.0000", "0.00000", "0.000E+00", "0.000E+00",
        "0.0000", "0.00000", "0.00000", "0.000"
    ]
    _style_sheet(ws2, headers_2, formats_2)

    ws3 = wb.create_sheet("Transicion_Relativista")
    headers_3 = ["Magnitud", "Valor", "Unidad"]
    ws3.append(headers_3)
    for item in transicion_info:
        ws3.append([item["label"], float(item["value"]), item["unit"]])
    _style_sheet(ws3, headers_3, [None, "0.0000E+00", None])
    for r_idx, item in enumerate(transicion_info, start=2):
        ws3.cell(row=r_idx, column=1).alignment = Alignment(horizontal="left", vertical="center")
        ws3.cell(row=r_idx, column=1).font = bold_font
        ws3.cell(row=r_idx, column=2).number_format = item["fmt"]
        ws3.cell(row=r_idx, column=3).alignment = Alignment(horizontal="center", vertical="center")
        if r_idx == 2:
            ws3.cell(row=r_idx, column=2).fill = accent_fill
    ws3.column_dimensions["A"].width = 36
    ws3.column_dimensions["B"].width = 18
    ws3.column_dimensions["C"].width = 14

    wb.save(filename)
    print(f"Copia en Excel guardada en {filename}")


if __name__ == "__main__":
    n_points = [1e34, 1e35, 1e36, 1e37, 1e38]
    T_ref = 1e8

    print("--- TABLA TERMODINÁMICA (T = 0 y T = 10^8 K) ---")
    header = (f"{'n (m^-3)':>10} | {'x_F':>6} | {'T_F (K)':>10} | {'T/T_F':>7} | "
              f"{'P0 (Pa)':>10} | {'dP/P0(%)':>8} | {'u0 (J/m3)':>10} | {'gamma':>6} | "
              f"{'Cv/NkB':>9} | {'Cv_Somm':>9} | {'err_S(%)':>8}")
    print(header)
    print("-" * len(header))

    rows_csv = []
    rows_num = []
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

        rows_num.append({
            "n": n_val, "xF": xF, "TF": TF, "P0": P0, "P_T8": res["P"],
            "u0": u0, "u_T8": res["u"], "gamma": gam,
            "Cv_NkB": res["Cv_NkB"], "Cv_somm": res["Cv_somm"]
        })
        rows_csv.append([
            f"{n_val:.1e}", f"{xF:.4f}", f"{TF:.4e}", f"{T_ref / TF:.5f}",
            f"{P0:.4e}", f"{res['P']:.4e}", f"{dP_rel:.4f}",
            f"{u0:.4e}", f"{res['u']:.4e}", f"{gam:.5f}",
            f"{res['Cv_NkB']:.5f}", f"{res['Cv_somm']:.5f}", f"{err_s:.4f}",
        ])

    with open("datos_termodinamica.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=CSV_DELIMITER)
        writer.writerow([
            "n [m^-3]", "x_F", "T_F [K]", "T/T_F (10^8 K)", "P_0 [Pa]",
            "P(10^8 K) [Pa]", "dP/P_0 [%]", "u_0 [J/m^3]", "u(10^8 K) [J/m^3]",
            "gamma", "C_V/(N k_B)", "C_V_Sommerfeld", "Error_Sommerfeld [%]"
        ])
        writer.writerows(rows_csv)

    print("\n--- CHEQUEO TÉRMICO EN n = 10^34 m^-3 ---")
    chequeo_rows = []
    for T_test in [1e6, 1e7, 5e7, 1e8]:
        res = thermo_finite_T(1e34, T_test)
        P0 = P0_exact(1e34)
        TF = T_F(xF_from_n(1e34))
        dP = (res["P"] - P0) / P0 * 100.0
        err_s = abs(res["Cv_somm"] - res["Cv_NkB"]) / res["Cv_NkB"] * 100.0
        mu_ratio = res["eta"] / (np.sqrt(1.0 + xF_from_n(1e34)**2) - 1.0)
        print(f"T = {T_test:.1e} K (T/TF = {T_test/TF:.4f}): mu/epsF = {mu_ratio:.5f}, "
              f"dP/P0 = {dP:.4f}%, Cv/NkB = {res['Cv_NkB']:.4e}, Somm = {res['Cv_somm']:.4e} (err = {err_s:.3f}%)")
        chequeo_rows.append({
            "T": T_test, "T_over_TF": T_test / TF, "mu_ratio": mu_ratio,
            "P0": P0, "P_T": res["P"], "Cv_NkB": res["Cv_NkB"], "Cv_somm": res["Cv_somm"]
        })

    n_rel = 1.0 / (3.0 * np.pi**2 * lambda_C**3)
    rho_rel = 2.0 * m_u * n_rel
    gam_rel = gamma_exact(1.0)
    P0_rel = P0_exact(n_rel)
    dev_nr = abs(P0_NR(1e34) - P0_exact(1e34)) / P0_exact(1e34) * 100.0
    dev_ur = abs(P0_UR(1e38) - P0_exact(1e38)) / P0_exact(1e38) * 100.0

    print("\n--- TRANSICIÓN RELATIVISTA (x_F = 1) ---")
    print(f"n(x_F=1) = {n_rel:.4e} m^-3 | rho(mu_e=2) = {rho_rel:.4e} kg/m^3 | "
          f"gamma(1) = {gam_rel:.4f} | P0 = {P0_rel:.4e} Pa")
    print(f"Error relativo NR en n=1e34: {dev_nr:.2f}% | "
          f"Error relativo UR en n=1e38: {dev_ur:.2f}%")
    print("\nDatos CSV guardados en datos_termodinamica.csv")

    transicion_info = [
        {"label": "Densidad electrónica n_rel (x_F = 1)", "value": n_rel, "unit": "m^-3", "fmt": "0.000E+00"},
        {"label": "Densidad másica rho_rel (mu_e = 2)", "value": rho_rel, "unit": "kg/m^3", "fmt": "0.000E+00"},
        {"label": "Presión degenerada P_0(x_F = 1)", "value": P0_rel, "unit": "Pa", "fmt": "0.000E+00"},
        {"label": "Índice adiabático efectivo gamma(1)", "value": gam_rel, "unit": "adimensional", "fmt": "0.0000"},
        {"label": "Error relativo límite NR en n = 10^34 m^-3", "value": dev_nr, "unit": "%", "fmt": "0.00"},
        {"label": "Error relativo límite UR en n = 10^38 m^-3", "value": dev_ur, "unit": "%", "fmt": "0.00"},
    ]
    exportar_excel_termodinamica(rows_num, chequeo_rows, transicion_info)
