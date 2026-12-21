"""Step 6: Industrial closed recycle-loop scalability analysis.
Extends the verified CSTR + HP-flash + LP-flash + FUG column flowsheet into a closed
steady-state synthesis loop (tear-stream Wegstein/damped fixed-point convergence) with:
  - Fresh makeup: 0.2475 CO2, 0.7425 H2, 0.0100 N2 (stoichiometric 3:1 H2/CO2 + 1% trace inert)
  - Purge fractions: beta in {0.02, 0.05, 0.10}
  - Loop pressure drop: dP_loop = 3.0 bar (single-stage recycle recompression, eta = 0.75)
  - Fresh feed compression: H2 from 30 bar, CO2/N2 from 1 bar (3-stage intercooled, eta = 0.75)
  - Pressure pairs: 30/40 bar and industrial 50/70 bar at T = 230, 240, 250, 260 C
  - All 4 kinetic models (fixed & Seidel alpha_cat-scaled)
"""
import sys, json, math
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026/src")
import jiec_core as jc


def compress_single_stage(F_vec, P_in_bar, P_out_bar, eta=0.75, T0=298.15):
    """Single-stage isentropic compression work (J) for recycle gas mixture across dP_loop."""
    if P_out_bar <= P_in_bar:
        return 0.0
    total_J = 0.0
    for i in range(6):
        if F_vec[i] <= 0.0:
            continue
        cp = jc.m.OLD.PROPS.HeatCapacityGases[i]
        dS = jc.R * math.log(P_out_bar / P_in_bar)
        from scipy.optimize import brentq
        ts = brentq(lambda t: cp.T_dependent_property_integral_over_T(T0, t) - dS, T0, 1200.0)
        total_J += float(F_vec[i]) * cp.T_dependent_property_integral(T0, ts) / eta
    return total_J


def solve_recycle_loop(T_K, P_bar, model, alpha_cat=1.0, beta=0.05, W_per_fresh=22.1338,
                       dP_loop=3.0, eta=0.75, tol=1e-10):
    """Solve closed recycle loop per 1 mol/s fresh makeup gas using exact algebraic
    tear-stream root finding (scipy.optimize.root) initialized from analytical inert
    balance + warm-start fixed-point steps."""
    from scipy.optimize import root

    F_fresh = np.array([0.2475, 0.7425, 0.0, 0.0, 0.0, 0.0100], float)
    # Analytical steady-state N2 recycle guess + modest CO2/H2 recycle warm start
    rec_guess_scale = min((1.0 - beta) / max(beta, 0.01), 15.0)
    F_rec = np.array([
        0.2475 * min(rec_guess_scale, 4.0),
        0.7425 * min(rec_guess_scale, 4.0),
        0.01,
        0.002,
        0.05,
        0.0100 * (1.0 - beta) / beta,
    ], float)
    x_cache = [None]

    def step_map(f_rec):
        f_rec_pos = np.maximum(f_rec, 0.0)
        F_in = F_fresh + f_rec_pos
        F_out, r_err, a_err, x_sol = jc.solve_cstr_fast(T_K, P_bar * 1e5, F_in, W_per_fresh, model, alpha_cat, x_init=x_cache[0])
        x_cache[0] = x_sol
        hp = jc.solve_flash(F_out, P_bar * 1e5)
        return F_in, F_out, hp

    # 12 warm-start iterations
    for _ in range(12):
        _, _, hp = step_map(F_rec)
        if hp["status"] != "TWO_PHASE" or hp["L"][2] <= 0.0:
            return dict(status=f"HP_{hp['status']}", iters=0)
        F_rec = (1.0 - beta) * hp["V"]

    def loop_resid(f_rec):
        f_rec_pos = np.maximum(f_rec, 0.0)
        _, _, hp = step_map(f_rec_pos)
        if hp["status"] != "TWO_PHASE":
            return f_rec - (1.0 - beta) * hp["V"]
        return f_rec - (1.0 - beta) * hp["V"]

    sol = root(loop_resid, F_rec, method="hybr", tol=1e-12)
    F_rec = np.maximum(sol.x, 0.0)
    F_in, F_out, hp = step_map(F_rec)
    if hp["status"] != "TWO_PHASE" or hp["L"][2] <= 0.0:
        return dict(status=f"HP_{hp['status']}", iters=sol.nfev)
    diff = float(np.max(np.abs(F_rec - (1.0 - beta) * hp["V"])) / max(1.0, F_rec.sum()))
    if diff > 1e-7:
        # Fallback: direct Wegstein / accelerated fixed point up to 2500 iters
        for it in range(2500):
            _, _, hp = step_map(F_rec)
            F_rec_new = (1.0 - beta) * hp["V"]
            diff = float(np.max(np.abs(F_rec_new - F_rec)) / max(1.0, F_rec_new.sum()))
            F_rec = F_rec_new
            if diff < tol:
                break
        F_in, F_out, hp = step_map(F_rec)
    assert diff <= 1e-7, f"Recycle loop residual too high ({diff:.2e}): {model}, T={T_K}, P={P_bar}, beta={beta}"

    lp = jc.solve_flash(hp["L"], jc.P_LP)
    col = jc.m.OLD.column(float(lp["L"][2]), float(lp["L"][3]))

    Q_meoh = float(col["methanol_product_mol"])
    net_meoh_formed = float(F_out[2] - F_in[2])
    purge_meoh = float(beta * hp["V"][2])
    rho_loop = Q_meoh / net_meoh_formed
    rho_hp_pass = float(hp["L"][2] / F_out[2])
    recycle_ratio = float(F_rec.sum() / F_fresh.sum())
    carbon_yield = float(Q_meoh / F_fresh[0])

    W_fresh = sum(
        float(F_fresh[j]) * jc.m.OLD.compress_species(j, 30.0 if j == 1 else 1.0, P_bar, eta)
        for j in [0, 1, 5] if F_fresh[j] > 0.0
    )
    W_rec = compress_single_stage(F_rec, P_bar - dP_loop, P_bar, eta)
    W_tot = W_fresh + W_rec
    M_kg = jc.MW[2] / 1000.0
    e_Q = W_tot / (3.6e6 * M_kg * Q_meoh)
    e_F = W_tot / (3.6e6 * M_kg * net_meoh_formed)
    e_fresh_only = W_fresh / (3.6e6 * M_kg * Q_meoh)
    e_rec_only = W_rec / (3.6e6 * M_kg * Q_meoh)

    c_in = F_fresh[0]
    c_purge = beta * (hp["V"][0] + hp["V"][2] + hp["V"][4])
    c_lp_v = lp["V"][0] + lp["V"][2] + lp["V"][4]
    c_lp_nc = lp["L"][0] + lp["L"][4]
    c_col_loss = lp["L"][2] - Q_meoh
    c_err = abs(c_in - (c_purge + c_lp_v + c_lp_nc + c_col_loss + Q_meoh)) / c_in

    return dict(
        status="OK",
        iters=int(sol.nfev),
        loop_diff=diff,
        carbon_closure_err=c_err,
        recycle_ratio=recycle_ratio,
        carbon_yield_pct=100.0 * carbon_yield,
        y_MeOH_in_pct=100.0 * float(F_in[2] / F_in.sum()),
        y_MeOH_out_pct=100.0 * float(F_out[2] / F_out.sum()),
        y_N2_in_pct=100.0 * float(F_in[5] / F_in.sum()),
        net_MeOH_formed=net_meoh_formed,
        Q_MeOH=Q_meoh,
        purge_MeOH_frac_pct=100.0 * purge_meoh / net_meoh_formed,
        rho_hp_pass=rho_hp_pass,
        rho_loop=rho_loop,
        W_fresh_J=W_fresh,
        W_rec_J=W_rec,
        W_tot_J=W_tot,
        e_Q_kWh_kg=e_Q,
        e_F_kWh_kg=e_F,
        e_fresh_kWh_kg=e_fresh_only,
        e_rec_kWh_kg=e_rec_only,
    )


qa = json.loads((jc.OUT / "step4_qa_summary.json").read_text())
seidel_alphas = qa["alphas"]["Seidel"]

loop_rows = []
pair_rows = []

for beta in [0.02, 0.05, 0.10]:
    for mode in ["fixed", "alpha_scaled"]:
        for mod in jc.MODELS:
            a_cat = 1.0 if mode == "fixed" else seidel_alphas[mod]
            for T_C in [230, 240, 250, 260]:
                res_by_P = {}
                for P_bar in [30.0, 40.0, 50.0, 70.0]:
                    res = solve_recycle_loop(T_C + 273.15, P_bar, mod, a_cat, beta=beta)
                    res_by_P[P_bar] = res
                    loop_rows.append(dict(
                        beta_purge=beta, mode=mode, model=mod, alpha_cat=a_cat,
                        T_C=T_C, P_bar=P_bar, **res
                    ))

                # Paired pressure comparisons: 30/40 bar and industrial 50/70 bar
                for P_lo, P_hi in [(30.0, 40.0), (50.0, 70.0)]:
                    lo, hi = res_by_P[P_lo], res_by_P[P_hi]
                    if lo["status"] == "OK" and hi["status"] == "OK":
                        R_F = hi["e_F_kWh_kg"] / lo["e_F_kWh_kg"]
                        R_Q = hi["e_Q_kWh_kg"] / lo["e_Q_kWh_kg"]
                        pair_rows.append(dict(
                            beta_purge=beta, mode=mode, model=mod, alpha_cat=a_cat,
                            T_C=T_C, P_pair=f"{int(P_lo)}/{int(P_hi)}",
                            e_Q_lo=lo["e_Q_kWh_kg"], e_Q_hi=hi["e_Q_kWh_kg"],
                            rec_ratio_lo=lo["recycle_ratio"], rec_ratio_hi=hi["recycle_ratio"],
                            C_yield_lo_pct=lo["carbon_yield_pct"], C_yield_hi_pct=hi["carbon_yield_pct"],
                            rho_loop_lo=lo["rho_loop"], rho_loop_hi=hi["rho_loop"],
                            R_F=R_F, R_Q=R_Q,
                            pref_F="HIGH" if R_F < 1.0 else "LOW",
                            pref_Q="HIGH" if R_Q < 1.0 else "LOW",
                        ))

# Also compute inter-model discrepancy relative to vanSchagen2025_7p (modern reference) and Slotboom2020_6p
for r in pair_rows:
    ref = next(
        x for x in pair_rows
        if x["beta_purge"] == r["beta_purge"] and x["mode"] == r["mode"]
        and x["T_C"] == r["T_C"] and x["P_pair"] == r["P_pair"]
        and x["model"] == "Slotboom2020_6p"
    )
    r["D_F_vs_Slotboom_pct"] = 100.0 * abs(r["R_F"] / ref["R_F"] - 1.0)
    r["D_Q_vs_Slotboom_pct"] = 100.0 * abs(r["R_Q"] / ref["R_Q"] - 1.0)
    r["dD_vs_Slotboom_pp"] = r["D_Q_vs_Slotboom_pct"] - r["D_F_vs_Slotboom_pct"]

jc.write_csv(jc.OUT / "step6_recycle_states.csv", loop_rows)
jc.write_csv(jc.OUT / "step6_recycle_pairs.csv", pair_rows)

print("=== INDUSTRIAL RECYCLE LOOP (50/70 bar, beta=0.05, FIXED & ALPHA_SCALED) ===")
for r in pair_rows:
    if r["P_pair"] == "50/70" and r["beta_purge"] == 0.05 and r["T_C"] in (230, 240, 250):
        print(f"{r['T_C']}C | {r['mode']:12s} | {r['model']:18s} | e50={r['e_Q_lo']:.3f} e70={r['e_Q_hi']:.3f} kWh/kg | Y_C={r['C_yield_lo_pct']:4.1f}%/{r['C_yield_hi_pct']:4.1f}% | R_Q={r['R_Q']:.4f} ({r['pref_F']}->{r['pref_Q']}) | D_Q_vs_Slot={r['D_Q_vs_Slotboom_pct']:5.2f}% (dD={r['dD_vs_Slotboom_pp']:+5.2f}pp)")

print("\n=== RECYCLE LOOP (30/40 bar, beta=0.05 vs 0.10, T=230 & 240 C, FIXED) ===")
for r in pair_rows:
    if r["P_pair"] == "30/40" and r["beta_purge"] in (0.05, 0.10) and r["mode"] == "fixed" and r["T_C"] in (230, 240):
        print(f"b={r['beta_purge']:.2f} | {r['T_C']}C | {r['model']:18s} | e30={r['e_Q_lo']:.3f} e40={r['e_Q_hi']:.3f} kWh/kg | rho_loop={r['rho_loop_lo']:.3f}/{r['rho_loop_hi']:.3f} | R_Q={r['R_Q']:.4f} ({r['pref_F']}->{r['pref_Q']}) | D_Q_vs_Slot={r['D_Q_vs_Slotboom_pct']:5.2f}% (dD={r['dD_vs_Slotboom_pp']:+5.2f}pp)")
