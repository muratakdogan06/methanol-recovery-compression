"""Step 5:
(A) Analytical first-order HP-flash dew-point elasticity & two-term log-linear decomposition
    of A_rho:
      ln(A_rho) ≈ eps_hi * ln(A_F) + (eps_lo - eps_hi) * ln(b_F,lo)
    verified against exact finite-difference elasticities and full nonlinear flash A_rho.
(B) Comprehensive VLE perturbation matrix addressing Table S4's 35.1% ternary H2 MARD:
    - Baseline locked NRTL+Henry/PR
    - H_H2 * 0.50 and H_H2 * 1.50 (±50% H2 solubility perturbation)
    - H_CO2 * 0.85 and H_CO2 * 1.15 (±15% CO2 solubility perturbation)
    - gamma_MeOH * 0.90 and gamma_MeOH * 1.10 (±10% MeOH activity perturbation)
    - Pure Peng-Robinson EOS (ChemSep PR kij, no NRTL/Henry)
"""
import sys, json, math
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026/src")
import jiec_core as jc

seidel_obs, tu_obs = jc.load_datasets()
seidel_by_no = {o["id"]: o for o in seidel_obs}

# Load Step 4 predictions & alphas
pred_rows = jc.read_csv(jc.OUT / "step4_reactor_predictions.csv")
pred_map = {}
for r in pred_rows:
    F = np.array([float(r["pred_F_" + s]) for s in jc.SPECIES])
    pred_map[(r["dataset"], r["mode"], r["model"], int(r["obs_id"]))] = F


def compute_flash_elasticity(F_out, F_in, P_bar):
    """Compute exact numerical elasticity d(ln rho_HP)/d(ln F_MeOH) holding other flows
    fixed (and also coupled stoichiometric perturbation d_xi_M), plus exact analytical
    dew-point leverage formula."""
    F_out = np.asarray(F_out, float)
    F_in = np.asarray(F_in, float)
    f_out = F_out / F_in.sum()

    base = jc.solve_flash(f_out, P_bar * 1e5)
    rho0 = float(base["L"][2] / f_out[2])
    vf0 = float(base["vf"])
    K_M = float(base["K"][2])
    y_M = float(base["V"][2] / base["V"].sum())

    # Numerical central difference along methanol-synthesis reaction extent (stoichiometric: -CO2, -3H2, +MeOH, +H2O)
    eps = 1e-4
    dm = eps * f_out[2]
    nu_m = np.array([-1.0, -3.0, 1.0, 1.0, 0.0, 0.0])
    fp = f_out + dm * nu_m
    fm = f_out - dm * nu_m
    hp_p = jc.solve_flash(fp, P_bar * 1e5)
    hp_m = jc.solve_flash(fm, P_bar * 1e5)
    rho_p = float(hp_p["L"][2] / fp[2])
    rho_m = float(hp_m["L"][2] / fm[2])
    eps_stoich = (math.log(rho_p) - math.log(rho_m)) / (math.log(fp[2]) - math.log(fm[2]))

    # Pure MeOH-only perturbation (fixed other molar flows)
    fp2 = f_out.copy(); fp2[2] += dm
    fm2 = f_out.copy(); fm2[2] -= dm
    hp_p2 = jc.solve_flash(fp2, P_bar * 1e5)
    hp_m2 = jc.solve_flash(fm2, P_bar * 1e5)
    eps_meoh_only = (math.log(hp_p2["L"][2] / fp2[2]) - math.log(hp_m2["L"][2] / fm2[2])) / (math.log(fp2[2]) - math.log(fm2[2]))

    # Exact identity: rho = 1 - (V_MeOH / f_MeOH), so d(ln rho)/d(ln f_MeOH) = ((1-rho)/rho)*(1 - d(ln V_MeOH)/d(ln f_MeOH))
    dlnVM_dlnFM = (math.log(hp_p["V"][2]) - math.log(hp_m["V"][2])) / (math.log(fp[2]) - math.log(fm[2]))
    eps_exact_identity = ((1.0 - rho0) / rho0) * (1.0 - dlnVM_dlnFM)
    # Ideal dew-point upper bound (constant V_MeOH): (1 - rho) / rho
    dew_bound = (1.0 - rho0) / rho0

    return dict(
        rho_hp=rho0,
        vf=vf0,
        K_meoh=K_M,
        y_meoh_vap=y_M,
        eps_stoich=eps_stoich,
        eps_meoh_only=eps_meoh_only,
        eps_exact_identity=eps_exact_identity,
        dlnVM_dlnFM=dlnVM_dlnFM,
        dew_leverage_factor=dew_bound,
        identity_rel_err_pct=100.0 * abs(eps_stoich - eps_exact_identity) / max(abs(eps_stoich), 1e-12),
    )


# ==============================================================================
# PART A: ANALYTICAL ELASTICITY & TWO-TERM A_RHO DECOMPOSITION ON SEIDEL F1A & F1B
# ==============================================================================
elast_rows = []
for pid, fam, T_C, P_lo, P_hi, no_lo, no_hi in jc.SEIDEL_PAIRS:
    if fam not in ("F1A_5.39", "F1B_5.39") or pid == "F1B_50_60_T250b":
        continue
    o_lo, o_hi = seidel_by_no[no_lo], seidel_by_no[no_hi]
    el_lo = compute_flash_elasticity(o_lo["Fref"], o_lo["Fin"], o_lo["P_bar"])
    el_hi = compute_flash_elasticity(o_hi["Fref"], o_hi["Fin"], o_hi["P_bar"])

    lo_r = jc.evaluate_physical_separation(o_lo["Fref"], o_lo["Fin"], o_lo["P_bar"])
    hi_r = jc.evaluate_physical_separation(o_hi["Fref"], o_hi["Fin"], o_hi["P_bar"])

    for mode in ["fixed", "alpha_scaled"]:
        for mod in jc.MODELS:
            F_lo = pred_map[("Seidel", mode, mod, no_lo)]
            F_hi = pred_map[("Seidel", mode, mod, no_hi)]
            lo_m = jc.evaluate_physical_separation(F_lo, o_lo["Fin"], o_lo["P_bar"])
            hi_m = jc.evaluate_physical_separation(F_hi, o_hi["Fin"], o_hi["P_bar"])
            pm = jc.pair_metrics(lo_r, hi_r, lo_m, hi_m)

            b_F_lo = lo_m["F_meoh"] / lo_r["F_meoh"]
            b_F_hi = hi_m["F_meoh"] / hi_r["F_meoh"]
            ln_A_F = math.log(pm["A_F"])
            ln_A_rho_exact = math.log(pm["A_rho"])

            # Midpoint elasticity (between ref and model) for high-accuracy 2-term decomposition
            el_lo_m = compute_flash_elasticity(F_lo, o_lo["Fin"], o_lo["P_bar"])
            el_hi_m = compute_flash_elasticity(F_hi, o_hi["Fin"], o_hi["P_bar"])
            eps_lo_mid = 0.5 * (el_lo["eps_stoich"] + el_lo_m["eps_stoich"])
            eps_hi_mid = 0.5 * (el_hi["eps_stoich"] + el_hi_m["eps_stoich"])

            # Two-term decomposition: ln(A_rho) ≈ eps_hi * ln(A_F) + (eps_lo - eps_hi) * ln(b_F,lo)
            term_slope = eps_hi_mid * ln_A_F
            term_level_asym = (eps_lo_mid - eps_hi_mid) * math.log(b_F_lo)
            ln_A_rho_pred = term_slope + term_level_asym

            elast_rows.append(dict(
                pair_id=pid, family=fam, T_C=T_C, P_pair=f"{P_lo}/{P_hi}",
                mode=mode, model=mod,
                rho_hp_lo=el_lo["rho_hp"], rho_hp_hi=el_hi["rho_hp"],
                eps_lo_ref=el_lo["eps_stoich"], eps_hi_ref=el_hi["eps_stoich"],
                dew_lev_lo=el_lo["dew_leverage_factor"], dew_lev_hi=el_hi["dew_leverage_factor"],
                id_err_lo_pct=el_lo["identity_rel_err_pct"], id_err_hi_pct=el_hi["identity_rel_err_pct"],
                b_F_lo=b_F_lo, b_F_hi=b_F_hi,
                eta_rho_exact_pct=pm["eta_rho_pct"],
                eta_rho_decomp_pct=100.0 * (math.exp(ln_A_rho_pred) - 1.0),
                slope_term_pct=100.0 * term_slope,
                level_asym_term_pct=100.0 * term_level_asym,
                decomp_abs_err_pp=abs(pm["eta_rho_pct"] - 100.0 * (math.exp(ln_A_rho_pred) - 1.0)),
            ))

jc.write_csv(jc.OUT / "step5_elasticity_decomposition.csv", elast_rows)

# ==============================================================================
# PART B: VLE PERTURBATION MATRIX ON SEIDEL F1A (30/40 bar) & F1B (50/60 bar)
# ==============================================================================
vle_scenarios = [
    ("Baseline_NRTL_Henry_PR", "NRTL_Henry_PR", None, 1.0),
    ("H_H2_minus50pct", "NRTL_Henry_PR", {1: 0.50}, 1.0),
    ("H_H2_plus50pct", "NRTL_Henry_PR", {1: 1.50}, 1.0),
    ("H_CO2_minus15pct", "NRTL_Henry_PR", {0: 0.85}, 1.0),
    ("H_CO2_plus15pct", "NRTL_Henry_PR", {0: 1.15}, 1.0),
    ("gamma_MeOH_minus10pct", "NRTL_Henry_PR", None, 0.90),
    ("gamma_MeOH_plus10pct", "NRTL_Henry_PR", None, 1.10),
    ("Pure_PengRobinson_EOS", "PURE_PR", None, 1.0),
]

vle_rows = []
for sc_name, vle_mode, h_scales, g_scale in vle_scenarios:
    for pid, fam, T_C, P_lo, P_hi, no_lo, no_hi in jc.SEIDEL_PAIRS:
        if fam not in ("F1A_5.39", "F1B_5.39") or pid == "F1B_50_60_T250b":
            continue
        o_lo, o_hi = seidel_by_no[no_lo], seidel_by_no[no_hi]
        lo_r = jc.evaluate_physical_separation(o_lo["Fref"], o_lo["Fin"], o_lo["P_bar"], vle_mode=vle_mode, h_scales=h_scales, gamma_scale=g_scale)
        hi_r = jc.evaluate_physical_separation(o_hi["Fref"], o_hi["Fin"], o_hi["P_bar"], vle_mode=vle_mode, h_scales=h_scales, gamma_scale=g_scale)
        for mode in ["fixed", "alpha_scaled"]:
            for mod in jc.MODELS:
                F_lo = pred_map[("Seidel", mode, mod, no_lo)]
                F_hi = pred_map[("Seidel", mode, mod, no_hi)]
                lo_m = jc.evaluate_physical_separation(F_lo, o_lo["Fin"], o_lo["P_bar"], vle_mode=vle_mode, h_scales=h_scales, gamma_scale=g_scale)
                hi_m = jc.evaluate_physical_separation(F_hi, o_hi["Fin"], o_hi["P_bar"], vle_mode=vle_mode, h_scales=h_scales, gamma_scale=g_scale)
                pm = jc.pair_metrics(lo_r, hi_r, lo_m, hi_m)
                vle_rows.append(dict(
                    vle_scenario=sc_name, pair_id=pid, family=fam, T_C=T_C, P_pair=f"{P_lo}/{P_hi}",
                    mode=mode, model=mod,
                    rho_hp_ref_lo=lo_r["rho_hp"], rho_hp_ref_hi=hi_r["rho_hp"],
                    D_F_pct=pm["D_F_pct"], D_Q_pct=pm["D_Q_pct"], dD_pp=pm["dD_pp"],
                    eta_rho_pct=pm["eta_rho_pct"],
                    R_Q_ref=pm["R_Q_ref"], R_Q_mod=pm["R_Q_mod"],
                    pref_ref=pm["pref_ref"], pref_mod_F=pm["pref_mod_F"], pref_mod_Q=pm["pref_mod_Q"],
                ))

jc.write_csv(jc.OUT / "step5_vle_perturbation.csv", vle_rows)

print("=== ANALYTICAL ELASTICITY IDENTITY & TWO-TERM DECOMPOSITION (F1A 30/40 bar, FIXED) ===")
for r in elast_rows:
    if r["family"] == "F1A_5.39" and r["mode"] == "fixed":
        print(f"{r['T_C']}C | {r['model']:18s} | eps30={r['eps_lo_ref']:.3f} eps40={r['eps_hi_ref']:.3f} | exact={r['eta_rho_exact_pct']:+5.2f}% vs 2-term={r['eta_rho_decomp_pct']:+5.2f}% (slope={r['slope_term_pct']:+5.2f}%, level_asym={r['level_asym_term_pct']:+5.2f}%)")

print("\n=== VLE PERTURBATION ROBUSTNESS AT 230 C & 240 C (F1A 30/40 bar, FIXED, VBF vs Nestler) ===")
for sc_name, _, _, _ in vle_scenarios:
    sub = [r for r in vle_rows if r["vle_scenario"] == sc_name and r["family"] == "F1A_5.39" and r["mode"] == "fixed"]
    v230 = next(r for r in sub if r["T_C"] == 230 and r["model"] == "VBF1996")
    n230 = next(r for r in sub if r["T_C"] == 230 and r["model"] == "Nestler2020_SRK")
    v240 = next(r for r in sub if r["T_C"] == 240 and r["model"] == "VBF1996")
    print(f"{sc_name:24s} | 230C VBF dD={v230['dD_pp']:+5.2f}pp (DQ={v230['D_Q_pct']:5.2f}%) | 230C Nest dD={n230['dD_pp']:+5.2f}pp (DQ={n230['D_Q_pct']:4.2f}%) | 240C VBF R={v240['R_Q_mod']:.4f} ({v240['pref_mod_F']}->{v240['pref_mod_Q']})")
