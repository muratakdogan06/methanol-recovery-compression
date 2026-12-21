"""Step 6b: Isothermal 1D Plug-Flow Reactor (PFR) closed recycle-loop cross-check
at industrial 50/70 bar (beta = 0.05 purge, dP_loop = 3.0 bar, W/F_fresh = 22.1338 kg s/mol)
across all 4 kinetic models (fixed & Seidel alpha_cat-scaled) at 230, 240, 250, 260 C.
Uses fast Wegstein tear-stream acceleration initialized from the converged CSTR loop state
so ODE tolerances never interfere with finite-difference Jacobians.
"""
import sys, json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026/src")
import jiec_core as jc


def compress_single_stage(F_vec, P_in_bar, P_out_bar, eta=0.75, T0=298.15):
    if P_out_bar <= P_in_bar:
        return 0.0
    total_J = 0.0
    for i in range(6):
        if F_vec[i] <= 0.0:
            continue
        cp = jc.m.OLD.PROPS.HeatCapacityGases[i]
        dS = jc.R * math.log(P_out_bar / P_in_bar)
        ts = brentq(lambda t: cp.T_dependent_property_integral_over_T(T0, t) - dS, T0, 1200.0)
        total_J += float(F_vec[i]) * cp.T_dependent_property_integral(T0, ts) / eta
    return total_J


def solve_pfr(T_K, P_Pa, Fin, W_kg, model, alpha_cat=1.0, rtol=1e-8, atol=1e-11):
    """Isothermal isobaric 1D PFR: d(xi)/d(tau_var) = r(y), integrated over [0, W/F_tot]."""
    f0 = np.asarray(Fin, float)
    scale = float(f0.sum())
    z0 = f0 / scale
    tau = W_kg / scale
    kin = jc.UnifiedKinetics(T_K, P_Pa, model, alpha_cat)

    def rhs(t, x):
        z = np.maximum(z0 + jc.NU @ x, 1e-16)
        return kin.rates(z / z.sum())

    sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0], method="RK45", rtol=rtol, atol=atol)
    if not sol.success:
        sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0], method="LSODA", rtol=rtol, atol=atol)
    assert sol.success, f"PFR failed: {model}, {sol.message}"
    z = np.maximum(z0 + jc.NU @ sol.y[:, -1], 0.0)
    F = scale * z
    atom_err = float(np.max(np.abs(jc.ATOMS @ F - jc.ATOMS @ f0)) / np.max(np.abs(jc.ATOMS @ f0)))
    return F, atom_err


def solve_pfr_recycle_loop(T_K, P_bar, model, alpha_cat=1.0, beta=0.05, W_per_fresh=22.1338,
                           dP_loop=3.0, eta=0.75, max_iter=350, tol=1e-7):
    F_fresh = np.array([0.2475, 0.7425, 0.0, 0.0, 0.0, 0.0100], float)
    # Exact analytical N2 inert balance + realistic CO2/H2/CO recycle start
    x_k = np.array([0.85, 2.55, 0.015, 0.002, 0.08, 0.0100 * (1.0 - beta) / beta], float)

    def g_map(f_rec):
        f_pos = np.maximum(f_rec, 0.0)
        F_in = F_fresh + f_pos
        F_out, _ = solve_pfr(T_K, P_bar * 1e5, F_in, W_per_fresh, model, alpha_cat)
        hp = jc.solve_flash(F_out, P_bar * 1e5)
        return F_in, F_out, hp, (1.0 - beta) * hp["V"]

    # Bounded Wegstein acceleration
    _, _, _, g_prev = g_map(x_k)
    x_prev = x_k.copy()
    x_k = g_prev.copy()

    diff = 1.0
    for it in range(max_iter):
        F_in, F_out, hp, g_cur = g_map(x_k)
        diff = float(np.max(np.abs(g_cur - x_k)) / max(1.0, g_cur.sum()))
        if diff < tol:
            # Final high-precision PFR polish
            F_in = F_fresh + g_cur
            F_out, a_err = solve_pfr(T_K, P_bar * 1e5, F_in, W_per_fresh, model, alpha_cat, rtol=1e-10, atol=1e-13)
            hp = jc.solve_flash(F_out, P_bar * 1e5)
            F_rec = (1.0 - beta) * hp["V"]
            diff = float(np.max(np.abs(F_rec - g_cur)) / max(1.0, F_rec.sum()))
            break

        # Componentwise bounded Wegstein update
        dx = x_k - x_prev
        dg = g_cur - g_prev
        x_next = np.empty(6)
        for j in range(6):
            if abs(dx[j]) > 1e-14:
                s = dg[j] / dx[j]
                q = 1.0 / (1.0 - s) if abs(1.0 - s) > 1e-6 else 1.0
                q = float(np.clip(q, 0.3, 2.5))
            else:
                q = 1.0
            x_next[j] = max(1e-12 if j == 4 else 0.0, (1.0 - q) * x_k[j] + q * g_cur[j])
        x_prev, g_prev = x_k, g_cur
        x_k = x_next
    else:
        raise RuntimeError(f"PFR recycle did not converge (diff={diff:.2e}): {model}, T={T_K}, P={P_bar}")

    lp = jc.solve_flash(hp["L"], jc.P_LP)
    col = jc.m.OLD.column(float(lp["L"][2]), float(lp["L"][3]))
    Q_meoh = float(col["methanol_product_mol"])
    net_meoh_formed = float(F_out[2] - F_in[2])
    rho_loop = Q_meoh / net_meoh_formed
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

    c_in = F_fresh[0]
    c_purge = beta * (hp["V"][0] + hp["V"][2] + hp["V"][4])
    c_lp_v = lp["V"][0] + lp["V"][2] + lp["V"][4]
    c_lp_nc = lp["L"][0] + lp["L"][4]
    c_col_loss = lp["L"][2] - Q_meoh
    c_err = abs(c_in - (c_purge + c_lp_v + c_lp_nc + c_col_loss + Q_meoh)) / c_in

    return dict(
        status="OK",
        iters=it + 1,
        loop_diff=diff,
        carbon_closure_err=c_err,
        recycle_ratio=recycle_ratio,
        carbon_yield_pct=100.0 * carbon_yield,
        y_CO_in_pct=100.0 * float(F_in[4] / F_in.sum()),
        rho_loop=rho_loop,
        e_Q_kWh_kg=e_Q,
        e_F_kWh_kg=e_F,
    )


qa = json.loads((jc.OUT / "step4_qa_summary.json").read_text())
seidel_alphas = qa["alphas"]["Seidel"]

st_rows = []
pr_rows = []
for mode in ["fixed", "alpha_scaled"]:
    for mod in jc.MODELS:
        a_cat = 1.0 if mode == "fixed" else seidel_alphas[mod]
        for T_C in [230, 240, 250, 260]:
            r50 = solve_pfr_recycle_loop(T_C + 273.15, 50.0, mod, a_cat, beta=0.05)
            r70 = solve_pfr_recycle_loop(T_C + 273.15, 70.0, mod, a_cat, beta=0.05)
            st_rows.append(dict(reactor="PFR", beta_purge=0.05, mode=mode, model=mod, T_C=T_C, P_bar=50, **r50))
            st_rows.append(dict(reactor="PFR", beta_purge=0.05, mode=mode, model=mod, T_C=T_C, P_bar=70, **r70))
            R_F = r70["e_F_kWh_kg"] / r50["e_F_kWh_kg"]
            R_Q = r70["e_Q_kWh_kg"] / r50["e_Q_kWh_kg"]
            pr_rows.append(dict(
                reactor="PFR", beta_purge=0.05, mode=mode, model=mod, T_C=T_C, P_pair="50/70",
                e_Q_50=r50["e_Q_kWh_kg"], e_Q_70=r70["e_Q_kWh_kg"],
                C_yield_50_pct=r50["carbon_yield_pct"], C_yield_70_pct=r70["carbon_yield_pct"],
                y_CO_in_50_pct=r50["y_CO_in_pct"],
                R_F=R_F, R_Q=R_Q,
                pref_Q="70 bar" if R_Q < 1.0 else "50 bar",
            ))
        print(f"Done PFR {mode:12s} | {mod}", flush=True)

for r in pr_rows:
    ref = next(x for x in pr_rows if x["mode"] == r["mode"] and x["T_C"] == r["T_C"] and x["model"] == "Slotboom2020_6p")
    r["D_F_vs_Slotboom_pct"] = 100.0 * abs(r["R_F"] / ref["R_F"] - 1.0)
    r["D_Q_vs_Slotboom_pct"] = 100.0 * abs(r["R_Q"] / ref["R_Q"] - 1.0)
    r["dD_vs_Slotboom_pp"] = r["D_Q_vs_Slotboom_pct"] - r["D_F_vs_Slotboom_pct"]

jc.write_csv(jc.OUT / "step6b_pfr_recycle_states.csv", st_rows)
jc.write_csv(jc.OUT / "step6b_pfr_recycle_pairs.csv", pr_rows)

print("\n=== PFR CLOSED RECYCLE LOOP CROSS-CHECK (50/70 bar, beta=5%) ===")
print("Max carbon closure err:", max(r["carbon_closure_err"] for r in st_rows))
for r in pr_rows:
    if r["T_C"] in (230, 240, 250):
        print(f"{r['T_C']}C | {r['mode']:12s} | {r['model']:18s} | e50={r['e_Q_50']:.3f} e70={r['e_Q_70']:.3f} | Y_C={r['C_yield_50_pct']:4.1f}%/{r['C_yield_70_pct']:4.1f}% | yCO_in={r['y_CO_in_50_pct']:4.2f}% | R_Q={r['R_Q']:.4f} ({r['pref_Q']}) | D_Q={r['D_Q_vs_Slotboom_pct']:5.2f}% (dD={r['dD_vs_Slotboom_pp']:+5.2f}pp)")
