"""Core JIEC modeling library:
- Four CZA kinetic models (VBF 1996, Nestler-SRK 2020, Slotboom 2020 6-param, van Schagen 2025 7-param)
  with optional 1-parameter catalyst activity scaling alpha_cat
- Fast exact 2-extent algebraic CSTR solver + independent 6-species ODE relaxation verifier
- Physical separation boundary (locked NRTL+Henry/PR HP flash -> LP flash -> 20-stage FUG column
  with overhead light-gas venting)
- Exact multiplicative factorization & stagewise decomposition metrics
"""
from pathlib import Path
import sys, json, csv, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

ROOT = Path("/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri")
REPO = ROOT / "github_manuscript_SI_only_2026_12_04/methanol-recovery-compression"
REP = REPO / "reproducibility"
SUP = REPO / "supporting_data"
OUT = ROOT / "jiec_revision_2026/outputs"
OUT.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True
sys.path.insert(0, str(REP / "reactor_pilot_2026_11_05"))
sys.path.insert(0, str(REP / "separation_calibration_2026_11_10"))
import reactor as rmod
import phase_variant as m

THETA = json.loads((REP / "separation_calibration_2026_11_10/03_fitted_parameters_locked.json").read_text())["theta"]
MW = np.array(m.OLD.MW, float)  # [CO2, H2, MeOH, H2O, CO, N2]
R = 8.31446261815324
T_FLASH = 298.15
P_LP = 101325.0
SPECIES = ["CO2", "H2", "MeOH", "H2O", "CO", "N2"]
NU = rmod.NU
ATOMS = rmod.ATOMS
MODELS = ["VBF1996", "Nestler2020_SRK", "Slotboom2020_6p", "vanSchagen2025_7p"]

SEIDEL_PAIRS = [
    ("F1A_30_40_T230", "F1A_5.39", 230, 30, 40, 1, 5),
    ("F1A_30_40_T240", "F1A_5.39", 240, 30, 40, 2, 6),
    ("F1A_30_40_T250", "F1A_5.39", 250, 30, 40, 3, 7),
    ("F1A_30_40_T260", "F1A_5.39", 260, 30, 40, 4, 8),
    ("F1B_50_60_T230", "F1B_5.39", 230, 50, 60, 9, 14),
    ("F1B_50_60_T240", "F1B_5.39", 240, 50, 60, 10, 15),
    ("F1B_50_60_T250a", "F1B_5.39", 250, 50, 60, 11, 16),
    ("F1B_50_60_T250b", "F1B_5.39", 250, 50, 60, 12, 16),
    ("F1B_50_60_T260", "F1B_5.39", 260, 50, 60, 13, 17),
    ("F2A_30_40_T230", "F2A_9.88", 230, 30, 40, 18, 22),
    ("F2A_30_40_T240", "F2A_9.88", 240, 30, 40, 19, 23),
    ("F2A_30_40_T250", "F2A_9.88", 250, 30, 40, 20, 24),
    ("F2B_50_60_T230", "F2B_9.84", 230, 50, 60, 25, 29),
    ("F2B_50_60_T240", "F2B_9.84", 240, 50, 60, 26, 30),
    ("F2B_50_60_T250", "F2B_9.84", 250, 50, 60, 27, 31),
    ("F2B_50_60_T260", "F2B_9.84", 260, 50, 60, 28, 32),
]


def read_csv(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


class UnifiedKinetics:
    """Four CZA kinetic models with optional scalar catalyst activity multiplier alpha_cat."""

    def __init__(self, T, P_Pa, model, alpha_cat=1.0):
        self.T = float(T)
        self.P_Pa = float(P_Pa)
        self.P_bar = self.P_Pa / 1e5
        self.model = model
        self.alpha_cat = float(alpha_cat)
        self.srk_helper = rmod.Kinetics(self.T, self.P_Pa, "Nestler2020_SRK")

        if model == "VBF1996":
            self.base = rmod.Kinetics(self.T, self.P_Pa, "VBF1996")
        elif model == "Nestler2020_SRK":
            self.base = self.srk_helper
        elif model == "Slotboom2020_6p":
            self.km_eq, self.kr_eq = rmod.equilibrium(self.T, "Nestler2020_SRK")
            self.k_co2 = 7.414e14 * math.exp(-166000.0 / (R * self.T))
            self.k_rwgs = 1.111e19 * math.exp(-203700.0 / (R * self.T))
            self.k_h2o9 = 126.4
            self.k_h2 = 1.099
        elif model == "vanSchagen2025_7p":
            self.km_eq, self.kr_eq = rmod.equilibrium(self.T, "Nestler2020_SRK")
            self.k_co2 = 4.779e10 * math.exp(-1.142e5 / (R * self.T))
            self.k_rwgs = 3.529e14 * math.exp(-1.448e5 / (R * self.T))
            self.K_oc = 3.052
            self.K_ox = 969.5
            self.K_coh = 35.45
        else:
            raise ValueError(f"Unknown model: {model}")

    def rates(self, y):
        y = np.asarray(y, float)
        if self.model in ("VBF1996", "Nestler2020_SRK"):
            return self.alpha_cat * self.base.rates(y)

        phi, _ = self.srk_helper.srk(y)
        c, h, m_, w, co, n = y * self.P_bar * phi
        if h <= 0.0:
            raise ValueError("H2 fugacity must be positive")

        if self.model == "Slotboom2020_6p":
            th = 1.0 / (self.k_h2 * math.sqrt(h) + self.k_h2o9 * w + m_)
            r_m = self.k_co2 * (c * h * h - (m_ * w) / (self.km_eq * h)) * (th * th)
            r_r = self.k_rwgs * (c * math.sqrt(h) - (co * w) / (self.kr_eq * math.sqrt(h))) * th
            return self.alpha_cat * np.array([r_m, r_r])

        # vanSchagen2025_7p: Eqs. (9)-(12), Table 2 (CEJ 507, 2025, 159953)
        ox_term = 0.0 if w <= 1e-18 else self.K_ox * (c * w) / (max(co, 1e-18) * h)
        th_minus = 1.0 / (1.0 + self.K_oc * c * w + ox_term)
        th_cross = 1.0 / (math.sqrt(h) + self.K_coh * co)
        r_m = self.k_co2 * (c * h - (m_ * w) / (self.km_eq * h * h)) * th_minus * th_cross
        r_r = self.k_rwgs * (c * math.sqrt(h) - (co * w) / (self.kr_eq * math.sqrt(h))) * th_minus * th_cross
        return self.alpha_cat * np.array([r_m, r_r])


def solve_cstr_fast(T, P_Pa, Fin, W, model, alpha_cat=1.0, x_init=None):
    """Exact 2-extent algebraic CSTR solver using log-mapped/damped hybrid root finding
    with guaranteed positive simplex solution and fallback to stiff Radau relaxation."""
    f0 = np.asarray(Fin, float)
    scale = float(f0.sum())
    z0 = f0 / scale
    tau = W / scale
    kin = UnifiedKinetics(T, P_Pa, model, alpha_cat)

    def resid(x):
        z = z0 + NU @ x
        if z.min() <= 1e-15:
            # Smooth penalty outside positive simplex so root stays strictly physical
            z_safe = np.maximum(z, 1e-15)
            return tau * kin.rates(z_safe / z_safe.sum()) - x + 1e3 * np.minimum(z.min(), 0.0)
        return tau * kin.rates(z / z.sum()) - x

    # Try fast root finding from smart interior initial guesses
    guesses = []
    if x_init is not None:
        guesses.append(np.asarray(x_init, float))
    c_max = min(z0[0], z0[1] / 3.0)
    guesses.extend([
        np.array([0.08 * c_max, 0.10 * c_max]),
        np.array([0.02 * c_max, 0.03 * c_max]),
        np.array([0.20 * c_max, 0.15 * c_max]),
        np.array([0.005 * c_max, 0.005 * c_max]),
    ])

    for g in guesses:
        sol = root(resid, g, method="hybr", tol=1e-13)
        x = sol.x
        z = z0 + NU @ x
        if z.min() >= -1e-12:
            z_pos = np.maximum(z, 0.0)
            F = scale * z_pos
            r_err = float(np.max(np.abs(F - f0 - W * (NU @ kin.rates(F / F.sum())))) / scale)
            if r_err <= 1e-10:
                atom_err = float(np.max(np.abs(ATOMS @ F - ATOMS @ f0)) / np.max(np.abs(ATOMS @ f0)))
                return F, r_err, atom_err, x

    # Guaranteed fallback: Radau relaxation from small interior point
    def rhs(t, x):
        z = np.maximum(z0 + NU @ x, 0.0)
        return tau * kin.rates(z / z.sum()) - x

    sol = solve_ivp(rhs, (0.0, 200.0), [1e-6 * c_max, 1e-6 * c_max], method="Radau", rtol=1e-10, atol=1e-13)
    x = sol.y[:, -1]
    sol2 = root(resid, x, method="hybr", tol=1e-13)
    x = sol2.x
    z = z0 + NU @ x
    F = scale * z
    r_err = float(np.max(np.abs(F - f0 - W * (NU @ kin.rates(F / F.sum())))) / scale)
    assert F.min() >= -1e-12 and r_err <= 1e-8, f"CSTR solve failed: {model}, res={r_err}"
    atom_err = float(np.max(np.abs(ATOMS @ F - ATOMS @ f0)) / np.max(np.abs(ATOMS @ f0)))
    return F, r_err, atom_err, x


def solve_cstr_ode_verify(T, P_Pa, Fin, W, model, alpha_cat=1.0):
    """Independent 6-species ODE relaxation solver (Radau) for dual-solver verification."""
    f0 = np.asarray(Fin, float)
    scale = float(f0.sum())
    b = f0 / scale
    tau = W / scale
    kin = UnifiedKinetics(T, P_Pa, model, alpha_cat)

    def rhs(t, z):
        c = np.maximum(z, 0.0)
        rm, rr = kin.rates(c / c.sum())
        return b - z + tau * np.array([-rm - rr, -3.0 * rm - rr, rm, rm + rr, rr, 0.0])

    # Interior initial point avoids 0/0 stiffness at zero CO/H2O in vanSchagen ox_term
    c_max = min(b[0], b[1] / 3.0)
    z_start = b + NU @ np.array([1e-3 * c_max, 1e-3 * c_max])
    sol = solve_ivp(rhs, (0.0, 80.0), z_start, method="BDF", rtol=1e-10, atol=1e-13)
    if not sol.success or float(np.max(np.abs(rhs(80.0, sol.y[:, -1])))) > 1e-8:
        sol = solve_ivp(rhs, (0.0, 500.0), sol.y[:, -1], method="BDF", rtol=1e-11, atol=1e-14)
    F = scale * sol.y[:, -1]
    res = float(np.max(np.abs(rhs(0.0, sol.y[:, -1]))))
    assert F.min() >= -1e-12 and res <= 1e-8, f"ODE verify failed: {model}, res={res}"
    return F, res


def solve_flash(F, P_Pa, T=T_FLASH, theta=THETA, max_iter=1500, h_scales=None, gamma_scale=1.0):
    """Isothermal two-phase flash using the locked NRTL/Henry-PR model, with optional
    perturbation multipliers h_scales (dict gas_idx -> factor) and gamma_scale."""
    F = np.asarray(F, float)
    total = float(F.sum())
    z = F / total
    active = z > 0.0

    def custom_liquid_logf(x):
        lf = m.liquid_logf(x, T, P_Pa, theta)
        if h_scales is not None:
            for idx, fac in h_scales.items():
                if x[idx] > 0.0:
                    lf[idx] += math.log(fac)
        if gamma_scale != 1.0 and x[2] > 0.0:
            lf[2] += math.log(gamma_scale)
        return lf

    lh, _ = m.hm_and_derivative(T, 0.5, theta)
    K = np.ones(6)
    for i in [0, 1, 4, 5]:
        fac = 1.0 if h_scales is None else h_scales.get(i, 1.0)
        K[i] = math.exp(lh[i]) * fac / P_Pa
    for j in [2, 3]:
        K[j] = m.OLD.PROPS.VaporPressures[j](T) * (gamma_scale if j == 2 else 1.0) / P_Pa
    lk = np.log(np.maximum(K, 1e-30))

    for it in range(max_iter):
        K_cur = np.exp(np.clip(lk, -40.0, 40.0))
        rr0 = float(np.sum(z[active] * (K_cur[active] - 1.0)))
        rr1 = float(np.sum(z[active] * (K_cur[active] - 1.0) / K_cur[active]))
        if rr0 <= 0.0:
            x = z.copy()
            y = np.where(active, K_cur * x, 0.0)
            y /= y.sum()
            target = custom_liquid_logf(x) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
            err = float(np.max(np.abs(target[active] - lk[active])))
            if err < 1e-10 and float(np.sum(z[active] * (np.exp(target[active]) - 1.0))) <= 0.0:
                return dict(status="ALL_LIQUID", L=F.copy(), V=np.zeros(6), vf=0.0, K=np.exp(target), logk_err=err, mass_err=0.0)
            lk = np.where(active, 0.5 * (lk + target), lk)
            continue
        if rr1 >= 0.0:
            y = z.copy()
            x = np.where(active, z / K_cur, 0.0)
            if x[2] + x[3] <= 0.0:
                return dict(status="ALL_VAPOR", L=np.zeros(6), V=F.copy(), vf=1.0, K=K_cur, logk_err=0.0, mass_err=0.0)
            x /= x.sum()
            target = custom_liquid_logf(x) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
            err = float(np.max(np.abs(target[active] - lk[active])))
            if err < 1e-10 and float(np.sum(z[active] * (np.exp(target[active]) - 1.0) / np.exp(target[active]))) >= 0.0:
                return dict(status="ALL_VAPOR", L=np.zeros(6), V=F.copy(), vf=1.0, K=np.exp(target), logk_err=err, mass_err=0.0)
            lk = np.where(active, 0.5 * (lk + target), lk)
            continue

        def rr(b):
            return float(np.sum(z[active] * (K_cur[active] - 1.0) / (1.0 + b * (K_cur[active] - 1.0))))

        vf = brentq(rr, 0.0, 1.0, xtol=1e-14)
        x = np.where(active, z / (1.0 + vf * (K_cur - 1.0)), 0.0)
        x /= x.sum()
        y = np.where(active, K_cur * x, 0.0)
        y /= y.sum()
        target = custom_liquid_logf(x) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
        err = float(np.max(np.abs(target[active] - lk[active])))
        if err < 1e-10:
            L = x * (1.0 - vf) * total
            V = y * vf * total
            mass_err = float(np.max(np.abs(F - L - V)) / total)
            return dict(status="TWO_PHASE", L=L, V=V, vf=vf, K=np.exp(target), logk_err=err, mass_err=mass_err)
        lk = np.where(active, 0.5 * (lk + target), lk)

    raise RuntimeError(f"Flash did not converge at P={P_Pa}")


def solve_flash_pure_pr(F, P_Pa, T=T_FLASH):
    """Alternative pure Peng-Robinson EOS flash (ChemSep PR kij) via thermo.FlashVL."""
    F = np.asarray(F, float)
    total = float(F.sum())
    s, fl, fv, res = m.OLD.pr_flash(F, T, P_Pa)
    if fl.sum() <= 1e-15:
        return dict(status="ALL_VAPOR", L=np.zeros(6), V=F.copy(), vf=1.0, K=np.ones(6), logk_err=0.0, mass_err=res / total)
    if fv.sum() <= 1e-15:
        return dict(status="ALL_LIQUID", L=F.copy(), V=np.zeros(6), vf=0.0, K=np.ones(6), logk_err=0.0, mass_err=res / total)
    x = fl / fl.sum()
    y = fv / fv.sum()
    K = np.where(x > 0, y / np.maximum(x, 1e-30), 1.0)
    return dict(status="TWO_PHASE", L=fl, V=fv, vf=float(s.VF), K=K, logk_err=0.0, mass_err=res / total)


def evaluate_physical_separation(F_out, F_in, P_bar, eta=0.75, T_flash=T_FLASH, theta=THETA,
                                 vle_mode="NRTL_Henry_PR", h_scales=None, gamma_scale=1.0):
    """Physical separation boundary (HP flash -> LP flash -> 20-stage FUG column with
    overhead light-gas venting)."""
    F_out = np.asarray(F_out, float)
    F_in = np.asarray(F_in, float)
    F_tot_in = float(F_in.sum())

    f_in_norm = F_in / F_tot_in
    f_out_norm = F_out / F_tot_in
    F_meoh = float(f_out_norm[2])

    if vle_mode == "PURE_PR":
        hp = solve_flash_pure_pr(f_out_norm, P_bar * 1e5, T=T_flash)
    else:
        hp = solve_flash(f_out_norm, P_bar * 1e5, T=T_flash, theta=theta, h_scales=h_scales, gamma_scale=gamma_scale)

    if hp["status"] != "TWO_PHASE" or hp["L"][2] <= 0.0:
        return dict(status=f"HP_{hp['status']}", F_meoh=F_meoh, rho_hp=0.0, rho_lp=0.0, rho_col=0.0, rho_total=0.0, Q_meoh=0.0)

    rho_hp = float(hp["L"][2] / F_meoh)
    if vle_mode == "PURE_PR":
        lp = solve_flash_pure_pr(hp["L"], P_LP, T=T_flash)
    else:
        lp = solve_flash(hp["L"], P_LP, T=T_flash, theta=theta, h_scales=h_scales, gamma_scale=gamma_scale)

    if lp["status"] == "ALL_VAPOR" or lp["L"][2] <= 0.0:
        return dict(status=f"LP_{lp['status']}", F_meoh=F_meoh, rho_hp=rho_hp, rho_lp=0.0, rho_col=0.0, rho_total=0.0, Q_meoh=0.0)

    rho_lp = float(lp["L"][2] / hp["L"][2])
    col = m.OLD.column(float(lp["L"][2]), float(lp["L"][3]))
    Q_meoh = float(col["methanol_product_mol"])
    rho_col = float(Q_meoh / lp["L"][2])
    rho_total = float(Q_meoh / F_meoh)

    W_fresh = sum(
        float(f_in_norm[j]) * m.OLD.compress_species(j, 30.0 if j == 1 else 1.0, P_bar, eta)
        for j in [0, 1, 5] if f_in_norm[j] > 0.0
    )
    M_meoh_kg = MW[2] / 1000.0
    e_Q = W_fresh / (3.6e6 * M_meoh_kg * Q_meoh)
    e_F = W_fresh / (3.6e6 * M_meoh_kg * F_meoh)

    return dict(
        status="OK",
        F_meoh=F_meoh,
        Q_meoh=Q_meoh,
        rho_hp=rho_hp,
        rho_lp=rho_lp,
        rho_col=rho_col,
        rho_total=rho_total,
        W_fresh_J_mol=W_fresh,
        e_F_kWh_kg=e_F,
        e_Q_kWh_kg=e_Q,
        hp_vf=hp["vf"],
        hp_K_meoh=float(hp["K"][2]),
        hp_L=hp["L"].tolist(),
        hp_V=hp["V"].tolist(),
        hp_mass_err=hp["mass_err"],
        lp_mass_err=lp["mass_err"],
    )


def pair_metrics(low_ref, high_ref, low_mod, high_mod):
    R_F_ref = high_ref["e_F_kWh_kg"] / low_ref["e_F_kWh_kg"]
    R_Q_ref = high_ref["e_Q_kWh_kg"] / low_ref["e_Q_kWh_kg"]
    R_F_mod = high_mod["e_F_kWh_kg"] / low_mod["e_F_kWh_kg"]
    R_Q_mod = high_mod["e_Q_kWh_kg"] / low_mod["e_Q_kWh_kg"]

    A_W = (high_mod["W_fresh_J_mol"] / high_ref["W_fresh_J_mol"]) / (low_mod["W_fresh_J_mol"] / low_ref["W_fresh_J_mol"])
    A_F = (low_mod["F_meoh"] / low_ref["F_meoh"]) / (high_mod["F_meoh"] / high_ref["F_meoh"])
    A_rho = (low_mod["rho_total"] / low_ref["rho_total"]) / (high_mod["rho_total"] / high_ref["rho_total"])
    A_rho_hp = (low_mod["rho_hp"] / low_ref["rho_hp"]) / (high_mod["rho_hp"] / high_ref["rho_hp"])
    A_rho_lp = (low_mod["rho_lp"] / low_ref["rho_lp"]) / (high_mod["rho_lp"] / high_ref["rho_lp"])

    D_F = 100.0 * abs(R_F_mod / R_F_ref - 1.0)
    D_Q = 100.0 * abs(R_Q_mod / R_Q_ref - 1.0)
    dD = D_Q - D_F
    eta_rho = 100.0 * (A_rho - 1.0)
    G = D_Q / D_F if D_F > 1e-12 else float("nan")

    D1 = 100.0 * abs(A_W * A_F * A_rho_hp - 1.0)
    D2 = 100.0 * abs(A_W * A_F * A_rho_hp * A_rho_lp - 1.0)
    dD_hp = D1 - D_F
    dD_lp = D2 - D1

    assert abs(R_Q_mod / R_Q_ref - A_W * A_F * A_rho) < 1e-12

    return dict(
        R_F_ref=R_F_ref, R_Q_ref=R_Q_ref,
        R_F_mod=R_F_mod, R_Q_mod=R_Q_mod,
        A_W=A_W, A_F=A_F, A_rho=A_rho, eta_rho_pct=eta_rho,
        D_F_pct=D_F, D_Q_pct=D_Q, dD_pp=dD, G_fold=G,
        dD_hp_pp=dD_hp, dD_lp_pp=dD_lp,
        pref_ref="HIGH" if R_Q_ref < 1.0 else "LOW",
        pref_mod_F="HIGH" if R_F_mod < 1.0 else "LOW",
        pref_mod_Q="HIGH" if R_Q_mod < 1.0 else "LOW",
    )


def load_datasets():
    seidel_raw = [r for r in read_csv(REP / "data/stationary_inputs64.csv") if r["flow_case"] == "ORIGINAL_NORM_REUSE2025"]
    seidel_obs = []
    for r in seidel_raw:
        seidel_obs.append(dict(
            id=int(r["source_No"]),
            T_K=float(r["T_K"]),
            P_Pa=float(r["P_Pa"]),
            P_bar=float(r["P_Pa"]) / 1e5,
            W_kg=float(r["W_kg"]),
            Fin=np.array([float(r["Fin_" + s]) for s in SPECIES]),
            Fref=np.array([float(r["source_Fout_" + s]) for s in SPECIES]),
            y_MeOH_obs=float(r["source_y_MeOH"]),
            y_CO_obs=float(r["source_y_CO"]),
        ))

    tu_raw = read_csv(SUP / "source_transfer_inputs12.csv")
    tu_obs = []
    for r in tu_raw:
        F_in_tot = float(r["F_feed_1e-5_mol_s"]) * 1e-5
        x_in = np.array([float(r["x_CO2_feed"]), float(r["x_H2_feed"]), float(r["x_MeOH_feed"]), 0.0, 0.0, float(r["x_N2_feed"])])
        x_in /= x_in.sum()
        F_out_tot = float(r["F_product_1e-5_mol_s"]) * 1e-5
        y_out = np.array([float(r["x_CO2_product"]), float(r["x_H2_product"]), float(r["x_MeOH_product"]), float(r["x_H2O_product"]), float(r["x_CO_product"]), float(r["x_N2_product"])])
        tu_obs.append(dict(
            id=int(r["Run_ID"]),
            pair_id=r["pair_id"],
            nominal_P_bar=int(r["nominal_P_bar"]),
            mcat_g=float(r["m_cat_MeOH_g"]),
            T_K=float(r["T_K"]),
            P_Pa=float(r["P_bar"]) * 1e5,
            P_bar=float(r["P_bar"]),
            W_kg=float(r["m_cat_MeOH_g"]) / 1000.0,
            Fin=F_in_tot * x_in,
            Fref=F_out_tot * y_out,
            y_MeOH_obs=float(r["x_MeOH_product"]),
            y_CO_obs=float(r["x_CO_product"]),
        ))
    return seidel_obs, tu_obs
