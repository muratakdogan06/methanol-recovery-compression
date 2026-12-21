"""Step 2 & Step 3: Physical separation boundary (stabilizer/column overhead vent of light gases,
no column-bypass / artificial fixed-N2 contact) applied to:
  (A) All 15 matched pressure pairs in Seidel (30/40 bar & 50/60 bar across two feed families)
  (B) All 6 nominal 30/40 bar pairs in TU Berlin (Javed 2026)

Uses the exact locked NRTL+Henry/PR phase model (theta) and CSTR predictions from the
verified baseline archive, plus fresh flash solves with strict tolerances.
"""
from pathlib import Path
import sys, json, csv, math
import numpy as np
from scipy.optimize import brentq

ROOT = Path("/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri")
REPO = ROOT / "github_manuscript_SI_only_2026_12_04/methanol-recovery-compression"
REP = REPO / "reproducibility"
SUP = REPO / "supporting_data"
OUT = ROOT / "jiec_revision_2026/outputs"
OUT.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True
sys.path.insert(0, str(REP / "separation_calibration_2026_11_10"))
import phase_variant as m

THETA = json.loads((REP / "separation_calibration_2026_11_10/03_fitted_parameters_locked.json").read_text())["theta"]
MW = np.array(m.OLD.MW, float)  # [CO2, H2, MeOH, H2O, CO, N2]
T_FLASH = 298.15
P_LP = 101325.0
SPECIES = ["CO2", "H2", "MeOH", "H2O", "CO", "N2"]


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


def solve_flash(F, P_Pa, T=T_FLASH, theta=THETA, max_iter=1500):
    """Robust isothermal two-phase flash using the locked NRTL/Henry-PR model.
    Returns dict with status ('TWO_PHASE' or 'ALL_VAPOR' or 'ALL_LIQUID'), L, V, vf, residuals.
    """
    F = np.asarray(F, float)
    total = float(F.sum())
    z = F / total
    active = z > 0.0

    # Initial K estimates: Raoult for solvents, Henry/P for gases
    lh, _ = m.hm_and_derivative(T, 0.5, theta)
    K = np.ones(6)
    for i in [0, 1, 4, 5]:
        K[i] = math.exp(lh[i]) / P_Pa
    for j in [2, 3]:
        K[j] = m.OLD.PROPS.VaporPressures[j](T) / P_Pa
    lk = np.log(np.maximum(K, 1e-30))

    # First check if all-vapor (dew-point check) or two-phase
    for it in range(max_iter):
        K_cur = np.exp(np.clip(lk, -40.0, 40.0))
        rr0 = float(np.sum(z[active] * (K_cur[active] - 1.0)))
        rr1 = float(np.sum(z[active] * (K_cur[active] - 1.0) / K_cur[active]))
        if rr0 <= 0.0:
            # All liquid candidate
            x = z.copy()
            y = K_cur * x
            y = np.where(active, y, 0.0)
            y /= y.sum()
            target = m.liquid_logf(x, T, P_Pa, theta) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
            err = float(np.max(np.abs(target[active] - lk[active])))
            if err < 1e-10:
                K_fin = np.exp(target)
                if float(np.sum(z[active] * (K_fin[active] - 1.0))) <= 0.0:
                    return dict(status="ALL_LIQUID", L=F.copy(), V=np.zeros(6), vf=0.0, logk_err=err, mass_err=0.0)
            lk = np.where(active, 0.5 * (lk + target), lk)
            continue
        if rr1 >= 0.0:
            # All vapor candidate: check liquid phase stability at z/K
            y = z.copy()
            x = np.where(active, z / K_cur, 0.0)
            if x[2] + x[3] <= 0.0:
                return dict(status="ALL_VAPOR", L=np.zeros(6), V=F.copy(), vf=1.0, logk_err=0.0, mass_err=0.0)
            x /= x.sum()
            target = m.liquid_logf(x, T, P_Pa, theta) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
            err = float(np.max(np.abs(target[active] - lk[active])))
            if err < 1e-10:
                K_fin = np.exp(target)
                if float(np.sum(z[active] * (K_fin[active] - 1.0) / K_fin[active])) >= 0.0:
                    return dict(status="ALL_VAPOR", L=np.zeros(6), V=F.copy(), vf=1.0, logk_err=err, mass_err=0.0)
            lk = np.where(active, 0.5 * (lk + target), lk)
            continue

        # Two-phase bracket exists
        def rr(b):
            return float(np.sum(z[active] * (K_cur[active] - 1.0) / (1.0 + b * (K_cur[active] - 1.0))))

        vf = brentq(rr, 0.0, 1.0, xtol=1e-14)
        x = np.where(active, z / (1.0 + vf * (K_cur - 1.0)), 0.0)
        x /= x.sum()
        y = np.where(active, K_cur * x, 0.0)
        y /= y.sum()
        target = m.liquid_logf(x, T, P_Pa, theta) - np.log(np.where(active, x, 1.0)) - math.log(P_Pa) - m.gas_logphi(y, T, P_Pa)
        err = float(np.max(np.abs(target[active] - lk[active])))
        if err < 1e-10:
            L = x * (1.0 - vf) * total
            V = y * vf * total
            mass_err = float(np.max(np.abs(F - L - V)) / total)
            return dict(status="TWO_PHASE", L=L, V=V, vf=vf, logk_err=err, mass_err=mass_err)
        lk = np.where(active, 0.5 * (lk + target), lk)

    raise RuntimeError(f"Flash did not converge at P={P_Pa}")


def evaluate_physical_separation(F_out, F_in, P_bar, eta=0.75, T_flash=T_FLASH, theta=THETA):
    """Physical separation boundary:
    1. High-pressure flash at T_flash and P_bar*1e5 Pa
    2. Low-pressure flash at T_flash and 101325 Pa
    3. 20-stage binary MeOH/H2O column (99% MeOH recovery, 99.95 wt% MeOH purity);
       residual light gases (CO2, H2, CO, N2) in LP liquid are vented overhead in the
       stabilizer/column condenser rather than bypassed into the liquid product.
    Work = 3-stage intercooled fresh-feed compression (H2 from 30 bar, CO2/N2 from 1 bar; 0 if P<=Pin).
    """
    F_out = np.asarray(F_out, float)
    F_in = np.asarray(F_in, float)
    F_tot_in = float(F_in.sum())

    # Normalize to per mole fresh feed
    f_in_norm = F_in / F_tot_in
    f_out_norm = F_out / F_tot_in
    F_meoh = float(f_out_norm[2])

    hp = solve_flash(f_out_norm, P_bar * 1e5, T=T_flash, theta=theta)
    if hp["status"] != "TWO_PHASE" or hp["L"][2] <= 0.0:
        return dict(status=f"HP_{hp['status']}", F_meoh=F_meoh, rho_hp=0.0, rho_lp=0.0, rho_col=0.0, rho_total=0.0, Q_meoh=0.0)

    rho_hp = float(hp["L"][2] / F_meoh)
    lp = solve_flash(hp["L"], P_LP, T=T_flash, theta=theta)
    if lp["status"] == "ALL_VAPOR" or lp["L"][2] <= 0.0:
        return dict(status=f"LP_{lp['status']}", F_meoh=F_meoh, rho_hp=rho_hp, rho_lp=0.0, rho_col=0.0, rho_total=0.0, Q_meoh=0.0)

    rho_lp = float(lp["L"][2] / hp["L"][2])
    col = m.OLD.column(float(lp["L"][2]), float(lp["L"][3]))
    Q_meoh = float(col["methanol_product_mol"])
    rho_col = float(Q_meoh / lp["L"][2])
    rho_total = float(Q_meoh / F_meoh)

    # Light-gas vent fraction from LP liquid (quantified explicitly for transparency)
    nc_lp_mol = float(lp["L"][0] + lp["L"][1] + lp["L"][4] + lp["L"][5])
    nc_lp_mass_pct = float(100.0 * (lp["L"][0]*MW[0] + lp["L"][1]*MW[1] + lp["L"][4]*MW[4] + lp["L"][5]*MW[5]) / (lp["L"] @ MW))

    # Fresh-feed compression work (J per mol fresh feed)
    W_fresh = sum(
        float(f_in_norm[j]) * m.OLD.compress_species(j, 30.0 if j == 1 else 1.0, P_bar, eta)
        for j in [0, 1, 5] if f_in_norm[j] > 0.0
    )
    M_meoh_kg = MW[2] / 1000.0
    e_Q = W_fresh / (3.6e6 * M_meoh_kg * Q_meoh)
    e_F = W_fresh / (3.6e6 * M_meoh_kg * F_meoh)
    q_reb_kWh_kg = float(col["Qreboiler_J"]) / (3.6e6 * M_meoh_kg * Q_meoh)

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
        q_reb_kWh_kg=q_reb_kWh_kg,
        lp_nc_mass_pct=nc_lp_mass_pct,
        hp_mass_err=hp["mass_err"],
        lp_mass_err=lp["mass_err"],
        hp_logk_err=hp["logk_err"],
        lp_logk_err=lp["logk_err"],
        hp_vf=hp["vf"],
        hp_L_meoh_mol=float(hp["L"][2]),
        hp_V_meoh_mol=float(hp["V"][2]),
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

    # Stagewise increments
    D0 = D_F
    D1 = 100.0 * abs(A_W * A_F * A_rho_hp - 1.0)
    D2 = 100.0 * abs(A_W * A_F * A_rho_hp * A_rho_lp - 1.0)
    dD_hp = D1 - D0
    dD_lp = D2 - D1

    fact_err = abs(R_Q_mod / R_Q_ref - A_W * A_F * A_rho)
    assert fact_err < 1e-12, f"Factorization identity violated: {fact_err}"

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


# ==============================================================================
# PART A: SEIDEL (ALL 32 OBSERVATIONS -> ALL MATCHED PRESSURE PAIRS)
# ==============================================================================
seidel_pairs = [
    # Family 1A: 240 mL/min, H2/CO2 = 5.3932, 30 vs 40 bar (original 4 pairs)
    ("F1A_30_40_T230", "F1A_5.39", 230, 30, 40, 1, 5),
    ("F1A_30_40_T240", "F1A_5.39", 240, 30, 40, 2, 6),
    ("F1A_30_40_T250", "F1A_5.39", 250, 30, 40, 3, 7),
    ("F1A_30_40_T260", "F1A_5.39", 260, 30, 40, 4, 8),
    # Family 1B: 240 mL/min, H2/CO2 = 5.3940, 50 vs 60 bar (industrial pressure!)
    ("F1B_50_60_T230", "F1B_5.39", 230, 50, 60, 9, 14),
    ("F1B_50_60_T240", "F1B_5.39", 240, 50, 60, 10, 15),
    ("F1B_50_60_T250a", "F1B_5.39", 250, 50, 60, 11, 16),
    ("F1B_50_60_T250b", "F1B_5.39", 250, 50, 60, 12, 16),
    ("F1B_50_60_T260", "F1B_5.39", 260, 50, 60, 13, 17),
    # Family 2A: 246 mL/min, H2/CO2 = 9.8827, 30 vs 40 bar (H2-rich feed)
    ("F2A_30_40_T230", "F2A_9.88", 230, 30, 40, 18, 22),
    ("F2A_30_40_T240", "F2A_9.88", 240, 30, 40, 19, 23),
    ("F2A_30_40_T250", "F2A_9.88", 250, 30, 40, 20, 24),
    # Family 2B: 246 mL/min, H2/CO2 = 9.8406, 50 vs 60 bar (H2-rich, industrial pressure!)
    ("F2B_50_60_T230", "F2B_9.84", 230, 50, 60, 25, 29),
    ("F2B_50_60_T240", "F2B_9.84", 240, 50, 60, 26, 30),
    ("F2B_50_60_T250", "F2B_9.84", 250, 50, 60, 27, 31),
    ("F2B_50_60_T260", "F2B_9.84", 260, 50, 60, 28, 32),
]

if __name__ == "__main__":
  inp_rows = [r for r in read_csv(REP / "data/stationary_inputs64.csv") if r["flow_case"] == "ORIGINAL_NORM_REUSE2025"]
  pred_rows = [r for r in read_csv(REP / "data/stationary_predictions128.csv") if r["flow_case"] == "ORIGINAL_NORM_REUSE2025"]
  inp_by_no = {int(r["source_No"]): r for r in inp_rows}
  pred_by_key = {(int(r["source_No"]), r["model"]): r for r in pred_rows}
  pass

seidel_state_rows = []
seidel_pair_rows = []

for pid, fam, T_C, P_lo, P_hi, no_lo, no_hi in seidel_pairs:
    evals = {}
    for label, no, P_bar in [("lo", no_lo, P_lo), ("hi", no_hi, P_hi)]:
        r = inp_by_no[no]
        Fin = np.array([float(r["Fin_" + s]) for s in SPECIES])
        Fref = np.array([float(r["source_Fout_" + s]) for s in SPECIES])
        evals[(label, "REF")] = evaluate_physical_separation(Fref, Fin, P_bar)
        seidel_state_rows.append(dict(dataset="Seidel", pair_id=pid, family=fam, T_C=T_C, P_bar=P_bar, source_No=no, branch="REF", **evals[(label, "REF")]))
        for mod in ["VBF1996", "Nestler2020_SRK"]:
            pr = pred_by_key[(no, mod)]
            Fmod = np.array([float(pr["pred_F_" + s]) for s in SPECIES])
            evals[(label, mod)] = evaluate_physical_separation(Fmod, Fin, P_bar)
            seidel_state_rows.append(dict(dataset="Seidel", pair_id=pid, family=fam, T_C=T_C, P_bar=P_bar, source_No=no, branch=mod, **evals[(label, mod)]))

    for mod in ["VBF1996", "Nestler2020_SRK"]:
        # Paired MeOH MAE
        y_lo_ref = float(inp_by_no[no_lo]["source_y_MeOH"])
        y_hi_ref = float(inp_by_no[no_hi]["source_y_MeOH"])
        pr_lo = pred_by_key[(no_lo, mod)]
        pr_hi = pred_by_key[(no_hi, mod)]
        F_lo_m = np.array([float(pr_lo["pred_F_" + s]) for s in SPECIES])
        F_hi_m = np.array([float(pr_hi["pred_F_" + s]) for s in SPECIES])
        mae_meoh = 50.0 * (abs(F_lo_m[2]/F_lo_m.sum() - y_lo_ref) + abs(F_hi_m[2]/F_hi_m.sum() - y_hi_ref))

        lo_r, hi_r = evals[("lo", "REF")], evals[("hi", "REF")]
        lo_m, hi_m = evals[("lo", mod)], evals[("hi", mod)]
        if all(x["status"] == "OK" for x in [lo_r, hi_r, lo_m, hi_m]):
            pm = pair_metrics(lo_r, hi_r, lo_m, hi_m)
            seidel_pair_rows.append(dict(
                dataset="Seidel", pair_id=pid, family=fam, T_C=T_C, P_pair=f"{P_lo}/{P_hi}",
                model=mod, status="OK", MeOH_MAE_pp=mae_meoh,
                rho_hp_ref_lo=lo_r["rho_hp"], rho_hp_ref_hi=hi_r["rho_hp"],
                rho_hp_mod_lo=lo_m["rho_hp"], rho_hp_mod_hi=hi_m["rho_hp"],
                e_Q_ref_lo=lo_r["e_Q_kWh_kg"], e_Q_ref_hi=hi_r["e_Q_kWh_kg"],
                **pm
            ))
        else:
            seidel_pair_rows.append(dict(
                dataset="Seidel", pair_id=pid, family=fam, T_C=T_C, P_pair=f"{P_lo}/{P_hi}",
                model=mod, status=f"FAIL({lo_r['status']},{hi_r['status']},{lo_m['status']},{hi_m['status']})",
                MeOH_MAE_pp=mae_meoh
            ))

# ==============================================================================
# PART B: TU BERLIN (JAVED 2026) — ALL 6 NOMINAL 30/40 BAR PAIRS (12 OBSERVATIONS)
# ==============================================================================
tu_in = read_csv(SUP / "source_transfer_inputs12.csv")
tu_pred = [r for r in read_csv(SUP / "source_transfer_predictions48.csv") if r["pressure_scenario"] == "reported_total_as_absolute"]
tu_pred_by_key = {(int(r["Run_ID"]), r["model"]): r for r in tu_pred}

tu_pairs_map = {}
for r in tu_in:
    tu_pairs_map.setdefault(r["pair_id"], {})[int(r["nominal_P_bar"])] = r

tu_state_rows = []
tu_pair_rows = []

for pid, pdict in tu_pairs_map.items():
    r_lo = pdict[30]
    r_hi = pdict[40]
    T_nom = int(pid.split("_T")[1])
    mcat = float(r_lo["m_cat_MeOH_g"])
    evals = {}
    for label, r in [("lo", r_lo), ("hi", r_hi)]:
        F_in_tot = float(r["F_feed_1e-5_mol_s"]) * 1e-5
        x_in = np.array([float(r["x_CO2_feed"]), float(r["x_H2_feed"]), float(r["x_MeOH_feed"]), 0.0, 0.0, float(r["x_N2_feed"])])
        x_in /= x_in.sum()
        Fin = F_in_tot * x_in

        F_out_tot = float(r["F_product_1e-5_mol_s"]) * 1e-5
        y_out = np.array([float(r["x_CO2_product"]), float(r["x_H2_product"]), float(r["x_MeOH_product"]), float(r["x_H2O_product"]), float(r["x_CO_product"]), float(r["x_N2_product"])])
        Fref = F_out_tot * y_out
        P_bar = float(r["P_bar"])
        run_id = int(r["Run_ID"])

        evals[(label, "REF")] = evaluate_physical_separation(Fref, Fin, P_bar)
        tu_state_rows.append(dict(dataset="TUBerlin", pair_id=pid, mcat_g=mcat, T_C=T_nom, P_bar=P_bar, Run_ID=run_id, branch="REF", **evals[(label, "REF")]))

        for mod in ["VBF1996", "Nestler2020_SRK"]:
            pr = tu_pred_by_key[(run_id, mod)]
            Fmod = np.array([float(pr["pred_F_" + s]) for s in SPECIES])
            evals[(label, mod)] = evaluate_physical_separation(Fmod, Fin, P_bar)
            tu_state_rows.append(dict(dataset="TUBerlin", pair_id=pid, mcat_g=mcat, T_C=T_nom, P_bar=P_bar, Run_ID=run_id, branch=mod, **evals[(label, mod)]))

    for mod in ["VBF1996", "Nestler2020_SRK"]:
        y_lo_ref = float(r_lo["x_MeOH_product"])
        y_hi_ref = float(r_hi["x_MeOH_product"])
        pr_lo = tu_pred_by_key[(int(r_lo["Run_ID"]), mod)]
        pr_hi = tu_pred_by_key[(int(r_hi["Run_ID"]), mod)]
        F_lo_m = np.array([float(pr_lo["pred_F_" + s]) for s in SPECIES])
        F_hi_m = np.array([float(pr_hi["pred_F_" + s]) for s in SPECIES])
        mae_meoh = 50.0 * (abs(F_lo_m[2]/F_lo_m.sum() - y_lo_ref) + abs(F_hi_m[2]/F_hi_m.sum() - y_hi_ref))

        lo_r, hi_r = evals[("lo", "REF")], evals[("hi", "REF")]
        lo_m, hi_m = evals[("lo", mod)], evals[("hi", mod)]
        if all(x["status"] == "OK" for x in [lo_r, hi_r, lo_m, hi_m]):
            pm = pair_metrics(lo_r, hi_r, lo_m, hi_m)
            tu_pair_rows.append(dict(
                dataset="TUBerlin", pair_id=pid, mcat_g=mcat, T_C=T_nom, P_pair="30/40",
                model=mod, status="OK", MeOH_MAE_pp=mae_meoh,
                rho_hp_ref_lo=lo_r["rho_hp"], rho_hp_ref_hi=hi_r["rho_hp"],
                rho_hp_mod_lo=lo_m["rho_hp"], rho_hp_mod_hi=hi_m["rho_hp"],
                e_Q_ref_lo=lo_r["e_Q_kWh_kg"], e_Q_ref_hi=hi_r["e_Q_kWh_kg"],
                **pm
            ))
        else:
            tu_pair_rows.append(dict(
                dataset="TUBerlin", pair_id=pid, mcat_g=mcat, T_C=T_nom, P_pair="30/40",
                model=mod, status=f"FAIL({lo_r['status']},{hi_r['status']},{lo_m['status']},{hi_m['status']})",
                MeOH_MAE_pp=mae_meoh
            ))

write_csv(OUT / "step2_3_seidel_states.csv", seidel_state_rows)
write_csv(OUT / "step2_3_seidel_pairs.csv", seidel_pair_rows)
write_csv(OUT / "step2_3_tu_berlin_states.csv", tu_state_rows)
write_csv(OUT / "step2_3_tu_berlin_pairs.csv", tu_pair_rows)

print("=== SEIDEL MATCHED PAIRS (PHYSICAL SEPARATION BOUNDARY) ===")
for r in seidel_pair_rows:
    if r["status"] == "OK":
        print(f"{r['pair_id']:16s} | {r['model']:15s} | MAE={r['MeOH_MAE_pp']:.4f} | DF={r['D_F_pct']:6.2f}% | DQ={r['D_Q_pct']:6.2f}% | dD={r['dD_pp']:+6.2f}pp | eta_rho={r['eta_rho_pct']:+6.2f}% | R_ref={r['R_Q_ref']:.4f} R_mod={r['R_Q_mod']:.4f} ({r['pref_ref']}/{r['pref_mod_F']}->{r['pref_mod_Q']})")
    else:
        print(f"{r['pair_id']:16s} | {r['model']:15s} | {r['status']}")

print("\n=== TU BERLIN SOURCE-TRANSFER PAIRS (PHYSICAL SEPARATION BOUNDARY) ===")
for r in tu_pair_rows:
    if r["status"] == "OK":
        print(f"{r['pair_id']:12s} | {r['model']:15s} | MAE={r['MeOH_MAE_pp']:.4f} | DF={r['D_F_pct']:6.2f}% | DQ={r['D_Q_pct']:6.2f}% | dD={r['dD_pp']:+6.2f}pp | eta_rho={r['eta_rho_pct']:+6.2f}% | R_ref={r['R_Q_ref']:.4f} R_mod={r['R_Q_mod']:.4f} ({r['pref_ref']}/{r['pref_mod_F']}->{r['pref_mod_Q']})")
    else:
        print(f"{r['pair_id']:12s} | {r['model']:15s} | {r['status']}")
