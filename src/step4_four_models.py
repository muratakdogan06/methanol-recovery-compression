"""Step 4: Fast, exact 4-model benchmark (VBF 1996, Nestler-SRK 2020, Slotboom 2020 6-param,
van Schagen 2025 7-param) in Fixed and 1-parameter activity-scaled (alpha_cat) modes,
with full dual-solver verification (algebraic 2-extent root + independent 6-species ODE).
"""
from pathlib import Path
import sys, json, math
import numpy as np
from scipy.optimize import minimize_scalar

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026/src")
import jiec_core as jc

seidel_obs, tu_obs = jc.load_datasets()
seidel_by_no = {o["id"]: o for o in seidel_obs}


def fit_activity_factor(obs_list, model):
    def obj(log_a):
        a = math.exp(log_a)
        sq = []
        for o in obs_list:
            F, _, _, _ = jc.solve_cstr_fast(o["T_K"], o["P_Pa"], o["Fin"], o["W_kg"], model, alpha_cat=a)
            sq.append((F[2] / F.sum() - o["y_MeOH_obs"]) ** 2)
        return float(np.mean(sq))

    res = minimize_scalar(obj, bounds=(math.log(0.1), math.log(15.0)), method="bounded", options={"xatol": 1e-4})
    return float(math.exp(res.x))


alphas = {"Seidel": {}, "TUBerlin": {}}
for mod in jc.MODELS:
    alphas["Seidel"][mod] = fit_activity_factor(seidel_obs, mod)
    alphas["TUBerlin"][mod] = fit_activity_factor(tu_obs, mod)
    print(f"alpha_cat | {mod:18s} | Seidel={alphas['Seidel'][mod]:.4f} | TUBerlin={alphas['TUBerlin'][mod]:.4f}", flush=True)

reactor_rows = []
summary_rows = []
pred_cache = {}
max_dual_diff = 0.0
max_atom_err = 0.0

for ds_name, obs_list in [("Seidel", seidel_obs), ("TUBerlin", tu_obs)]:
    for mode in ["fixed", "alpha_scaled"]:
        for mod in jc.MODELS:
            a_cat = 1.0 if mode == "fixed" else alphas[ds_name][mod]
            em, eco = [], []
            for o in obs_list:
                F1, res1, aerr, _ = jc.solve_cstr_fast(o["T_K"], o["P_Pa"], o["Fin"], o["W_kg"], mod, a_cat)
                F2, res2 = jc.solve_cstr_ode_verify(o["T_K"], o["P_Pa"], o["Fin"], o["W_kg"], mod, a_cat)
                ddiff = float(np.max(np.abs(F1 - F2)))
                assert ddiff < 1e-10, f"Dual mismatch {ds_name}/{mode}/{mod}/{o['id']}: {ddiff}"
                max_dual_diff = max(max_dual_diff, ddiff)
                max_atom_err = max(max_atom_err, aerr)
                pred_cache[(ds_name, mode, mod, o["id"])] = F1

                y1 = F1 / F1.sum()
                err_m = 100.0 * (y1[2] - o["y_MeOH_obs"])
                err_co = 100.0 * (y1[4] - o["y_CO_obs"])
                em.append(err_m)
                eco.append(err_co)
                reactor_rows.append(dict(
                    dataset=ds_name, mode=mode, model=mod, alpha_cat=a_cat,
                    obs_id=o["id"], T_C=o["T_K"] - 273.15, P_bar=o["P_bar"],
                    y_MeOH_obs_pct=100 * o["y_MeOH_obs"], y_MeOH_pred_pct=100 * y1[2], err_MeOH_pp=err_m,
                    y_CO_obs_pct=100 * o["y_CO_obs"], y_CO_pred_pct=100 * y1[4], err_CO_pp=err_co,
                    dual_diff_mol_s=ddiff, steady_res=res1, atom_err=aerr,
                    **{f"pred_F_{s}": float(F1[i]) for i, s in enumerate(jc.SPECIES)}
                ))
            summary_rows.append(dict(
                dataset=ds_name, n=len(obs_list), mode=mode, model=mod, alpha_cat=a_cat,
                MeOH_MAE_pp=float(np.mean(np.abs(em))), MeOH_bias_pp=float(np.mean(em)),
                MeOH_pos=int(sum(x > 0 for x in em)), MeOH_neg=int(sum(x < 0 for x in em)),
                CO_MAE_pp=float(np.mean(np.abs(eco))), CO_bias_pp=float(np.mean(eco)),
            ))

# Reference separation cache
ref_sep = {}
for ds_name, obs_list in [("Seidel", seidel_obs), ("TUBerlin", tu_obs)]:
    for o in obs_list:
        ref_sep[(ds_name, o["id"])] = jc.evaluate_physical_separation(o["Fref"], o["Fin"], o["P_bar"])

pair_rows = []
for pid, fam, T_C, P_lo, P_hi, no_lo, no_hi in jc.SEIDEL_PAIRS:
    o_lo, o_hi = seidel_by_no[no_lo], seidel_by_no[no_hi]
    lo_r, hi_r = ref_sep[("Seidel", no_lo)], ref_sep[("Seidel", no_hi)]
    for mode in ["fixed", "alpha_scaled"]:
        for mod in jc.MODELS:
            F_lo = pred_cache[("Seidel", mode, mod, no_lo)]
            F_hi = pred_cache[("Seidel", mode, mod, no_hi)]
            lo_m = jc.evaluate_physical_separation(F_lo, o_lo["Fin"], o_lo["P_bar"])
            hi_m = jc.evaluate_physical_separation(F_hi, o_hi["Fin"], o_hi["P_bar"])
            mae_m = 50.0 * (abs(F_lo[2] / F_lo.sum() - o_lo["y_MeOH_obs"]) + abs(F_hi[2] / F_hi.sum() - o_hi["y_MeOH_obs"]))
            pm = jc.pair_metrics(lo_r, hi_r, lo_m, hi_m)
            pair_rows.append(dict(
                dataset="Seidel", pair_id=pid, family=fam, T_C=T_C, P_pair=f"{P_lo}/{P_hi}",
                mode=mode, model=mod, alpha_cat=1.0 if mode == "fixed" else alphas["Seidel"][mod],
                MeOH_MAE_pp=mae_m,
                rho_hp_ref_lo=lo_r["rho_hp"], rho_hp_ref_hi=hi_r["rho_hp"],
                rho_hp_mod_lo=lo_m["rho_hp"], rho_hp_mod_hi=hi_m["rho_hp"],
                e_Q_ref_lo=lo_r["e_Q_kWh_kg"], e_Q_ref_hi=hi_r["e_Q_kWh_kg"],
                e_Q_mod_lo=lo_m["e_Q_kWh_kg"], e_Q_mod_hi=hi_m["e_Q_kWh_kg"],
                **pm
            ))

tu_pairs_map = {}
for o in tu_obs:
    tu_pairs_map.setdefault(o["pair_id"], {})[o["nominal_P_bar"]] = o

for pid, pdict in tu_pairs_map.items():
    o_lo, o_hi = pdict[30], pdict[40]
    lo_r, hi_r = ref_sep[("TUBerlin", o_lo["id"])], ref_sep[("TUBerlin", o_hi["id"])]
    T_nom = int(pid.split("_T")[1])
    for mode in ["fixed", "alpha_scaled"]:
        for mod in jc.MODELS:
            F_lo = pred_cache[("TUBerlin", mode, mod, o_lo["id"])]
            F_hi = pred_cache[("TUBerlin", mode, mod, o_hi["id"])]
            lo_m = jc.evaluate_physical_separation(F_lo, o_lo["Fin"], o_lo["P_bar"])
            hi_m = jc.evaluate_physical_separation(F_hi, o_hi["Fin"], o_hi["P_bar"])
            mae_m = 50.0 * (abs(F_lo[2] / F_lo.sum() - o_lo["y_MeOH_obs"]) + abs(F_hi[2] / F_hi.sum() - o_hi["y_MeOH_obs"]))
            if lo_m["status"] == "OK" and hi_m["status"] == "OK":
                pm = jc.pair_metrics(lo_r, hi_r, lo_m, hi_m)
                pair_rows.append(dict(
                    dataset="TUBerlin", pair_id=pid, family=f"mcat_{o_lo['mcat_g']}g", T_C=T_nom, P_pair="30/40",
                    mode=mode, model=mod, alpha_cat=1.0 if mode == "fixed" else alphas["TUBerlin"][mod],
                    MeOH_MAE_pp=mae_m,
                    rho_hp_ref_lo=lo_r["rho_hp"], rho_hp_ref_hi=hi_r["rho_hp"],
                    rho_hp_mod_lo=lo_m["rho_hp"], rho_hp_mod_hi=hi_m["rho_hp"],
                    e_Q_ref_lo=lo_r["e_Q_kWh_kg"], e_Q_ref_hi=hi_r["e_Q_kWh_kg"],
                    e_Q_mod_lo=lo_m["e_Q_kWh_kg"], e_Q_mod_hi=hi_m["e_Q_kWh_kg"],
                    **pm
                ))

jc.write_csv(jc.OUT / "step4_reactor_predictions.csv", reactor_rows)
jc.write_csv(jc.OUT / "step4_reactor_summary.csv", summary_rows)
jc.write_csv(jc.OUT / "step4_paired_metrics_4models.csv", pair_rows)
(jc.OUT / "step4_qa_summary.json").write_text(json.dumps(dict(
    max_dual_solver_diff_mol_s=max_dual_diff,
    max_atom_relative_error=max_atom_err,
    alphas=alphas,
    n_reactor_rows=len(reactor_rows),
    n_pair_rows=len(pair_rows),
), indent=2) + "\n")

print(f"\nQA PASS: max_dual_diff={max_dual_diff:.3e} mol/s, max_atom_err={max_atom_err:.3e}")
print("\n=== REACTOR OUTLET ACCURACY SUMMARY ===")
for r in summary_rows:
    print(f"{r['dataset']:8s} | {r['mode']:12s} | {r['model']:18s} | a={r['alpha_cat']:.3f} | MeOH MAE={r['MeOH_MAE_pp']:.4f} (bias={r['MeOH_bias_pp']:+.4f}) | CO MAE={r['CO_MAE_pp']:.4f}")

print("\n=== SEIDEL F1A (30/40 bar) 4-MODEL COMPARISON ===")
for r in pair_rows:
    if r["dataset"] == "Seidel" and r["family"] == "F1A_5.39":
        print(f"{r['T_C']}C | {r['mode']:12s} | {r['model']:18s} | MAE={r['MeOH_MAE_pp']:.4f} | DF={r['D_F_pct']:6.2f}% | DQ={r['D_Q_pct']:6.2f}% | dD={r['dD_pp']:+6.2f}pp | R_mod={r['R_Q_mod']:.4f} ({r['pref_ref']}/{r['pref_mod_F']}->{r['pref_mod_Q']})")

print("\n=== SEIDEL F1B (50/60 bar) 4-MODEL COMPARISON (230 & 240 C) ===")
for r in pair_rows:
    if r["dataset"] == "Seidel" and r["family"] == "F1B_5.39" and r["T_C"] in (230, 240):
        print(f"{r['T_C']}C | {r['mode']:12s} | {r['model']:18s} | MAE={r['MeOH_MAE_pp']:.4f} | DF={r['D_F_pct']:6.2f}% | DQ={r['D_Q_pct']:6.2f}% | dD={r['dD_pp']:+6.2f}pp | R_mod={r['R_Q_mod']:.4f} ({r['pref_ref']}/{r['pref_mod_F']}->{r['pref_mod_Q']})")

print("\n=== TU BERLIN (0.2g) 4-MODEL COMPARISON ===")
for r in pair_rows:
    if r["dataset"] == "TUBerlin" and r["family"] == "mcat_0.2g":
        print(f"{r['T_C']}C | {r['mode']:12s} | {r['model']:18s} | MAE={r['MeOH_MAE_pp']:.4f} | DF={r['D_F_pct']:6.2f}% | DQ={r['D_Q_pct']:6.2f}% | dD={r['dD_pp']:+6.2f}pp | R_mod={r['R_Q_mod']:.4f} ({r['pref_ref']}/{r['pref_mod_F']}->{r['pref_mod_Q']})")
