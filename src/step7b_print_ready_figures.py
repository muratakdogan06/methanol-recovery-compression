"""Step 7b: Generate print-ready Elsevier JIEC figures (Fig1-Fig5, FigS1-FigS3)
in BOTH 600 dpi PNG and 600 dpi LZW-compressed TIFF formats without modifying originals.

Design standards:
- Panel tags ONLY "(A)", "(B)", "(C)", "(D)" (bold, top-left above each panel) with ZERO extra panel title text.
- ALL legends placed strictly OUTSIDE the data axes (zero overlap with data points, lines, bars, or error bars).
- True print-scale figure widths & high-contrast typography so every axis label, tick, and legend entry
  remains crisp and legible when printed at Elsevier 2-column width (190 mm).
- Clean model labels matching revised Tables 2-7: VBF, Nestler-SRK, Slotboom (6p), van Schagen (7p).
"""
from pathlib import Path
import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_jiec_cache"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026")
OUT = ROOT / "outputs"
DEST = ROOT / "submission_package" / "Figures_Print_Ready"
PNG_DIR = DEST / "PNG_600dpi"
TIFF_DIR = DEST / "TIFF_600dpi"
PNG_DIR.mkdir(parents=True, exist_ok=True)
TIFF_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.linewidth": 1.1,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLORS = {
    "VBF1996": "#C0392B",
    "Nestler2020_SRK": "#1F77B4",
    "Slotboom2020_6p": "#2CA02C",
    "vanSchagen2025_7p": "#8E44AD",
    "REF": "#1E1E1E",
}
LABELS = {
    "VBF1996": "VBF",
    "Nestler2020_SRK": "Nestler-SRK",
    "Slotboom2020_6p": "Slotboom (6p)",
    "vanSchagen2025_7p": "van Schagen (7p)",
    "REF": "Exp. reference",
}
MARKERS = {
    "VBF1996": "o",
    "Nestler2020_SRK": "s",
    "Slotboom2020_6p": "^",
    "vanSchagen2025_7p": "D",
    "REF": "X",
}
MODELS = ["VBF1996", "Nestler2020_SRK", "Slotboom2020_6p", "vanSchagen2025_7p"]


def save_both(fig, stem):
    fig.savefig(PNG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(TIFF_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def style_ax(ax, panel_tag, right_spine=False):
    ax.set_title(panel_tag, loc="left", fontsize=12.0, fontweight="bold", pad=6)
    ax.spines["top"].set_visible(False)
    if not right_spine:
        ax.spines["right"].set_visible(False)


# Load locked CSV outputs
df_rx = pd.read_csv(OUT / "step4_reactor_predictions.csv")
df_p4 = pd.read_csv(OUT / "step4_paired_metrics_4models.csv")
df_el = pd.read_csv(OUT / "step5_elasticity_decomposition.csv")
df_vle = pd.read_csv(OUT / "step5_vle_perturbation.csv")
df_rec_pr = pd.read_csv(OUT / "step6_recycle_pairs.csv")

f1a_fixed = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F1A_5.39") & (df_p4["mode"] == "fixed")]
f1b_fixed = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F1B_5.39") &
                  (df_p4["pair_id"] != "F1B_50_60_T250b") & (df_p4["mode"] == "fixed")]
f1a_a = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F1A_5.39") & (df_p4["mode"] == "alpha_scaled")]
f1b_a = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F1B_5.39") &
              (df_p4["pair_id"] != "F1B_50_60_T250b") & (df_p4["mode"] == "alpha_scaled")]

# ==============================================================================
# FIGURE 1: Signed MeOH Outlet Residuals vs. Reactor Pressure (A, B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
offsets = {"VBF1996": -1.35, "Nestler2020_SRK": -0.45, "Slotboom2020_6p": 0.45, "vanSchagen2025_7p": 1.35}
for idx, (mode, tag) in enumerate([("fixed", "(A)"), ("alpha_scaled", "(B)")]):
    ax = axes[idx]
    sub = df_rx[(df_rx["dataset"] == "Seidel") & (df_rx["mode"] == mode)]
    ax.axhline(0.0, color="#444444", lw=1.1, ls="--", zorder=1)
    for mod in MODELS:
        sm = sub[sub["model"] == mod]
        ax.scatter(sm["P_bar"] + offsets[mod], sm["err_MeOH_pp"], color=COLORS[mod],
                   marker=MARKERS[mod], s=26, alpha=0.35, edgecolors="none", zorder=2)
        grp = sm.groupby("P_bar")["err_MeOH_pp"].mean().reset_index()
        ax.plot(grp["P_bar"] + offsets[mod], grp["err_MeOH_pp"], color=COLORS[mod],
                marker=MARKERS[mod], lw=2.2, ms=6.8, label=LABELS[mod], zorder=4)
    style_ax(ax, tag)
    ax.set_xlabel("Reactor pressure (bar)")
    ax.set_xticks([30, 40, 50, 60])
    ax.set_xlim(26.5, 63.5)
    ax.set_ylim(-0.58, 0.96)
    ax.grid(True)

axes[0].set_ylabel("Signed MeOH mole-fraction residual (pp)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=4, frameon=False,
           columnspacing=1.5, handletextpad=0.5)
fig.tight_layout(rect=[0, 0, 1, 0.91])
save_both(fig, "Fig1_outlet_error_vs_pressure")

# ==============================================================================
# FIGURE 2: Once-Through Compression Work (A) & HP-Flash Recovery/Elasticity (B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3))

# Panel A
ax = axes[0]
ref_sub = f1a_fixed[f1a_fixed["model"] == "VBF1996"].sort_values("T_C")
ax.plot(ref_sub["T_C"], ref_sub["e_Q_ref_lo"], color=COLORS["REF"], marker="X", lw=2.2, ls="-", ms=6.8)
ax.plot(ref_sub["T_C"], ref_sub["e_Q_ref_hi"], color=COLORS["REF"], marker="X", lw=2.0, ls="--", ms=6.2, mfc="white")
for mod in MODELS:
    sm = f1a_fixed[f1a_fixed["model"] == mod].sort_values("T_C")
    ax.plot(sm["T_C"], sm["e_Q_mod_lo"], color=COLORS[mod], marker=MARKERS[mod], lw=1.9, ls="-", ms=6.0)
    ax.plot(sm["T_C"], sm["e_Q_mod_hi"], color=COLORS[mod], marker=MARKERS[mod], lw=1.7, ls="--", ms=5.5, mfc="white")
style_ax(ax, "(A)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel("Specific compression work\n(kWh kg$^{-1}$ MeOH)", multialignment="center")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(2.05, 4.85)
ax.grid(True)

# Clean external legend above Panel A (models + solid/dashed key)
h_a = [Line2D([0], [0], color=COLORS["REF"], marker="X", lw=2.1, ms=6.2, label="Exp. ref.")] + \
      [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=1.9, ms=5.8, label=LABELS[m]) for m in MODELS] + \
      [Line2D([0], [0], color="#444444", lw=1.9, ls="-", label="Solid: 30 bar"),
       Line2D([0], [0], color="#444444", lw=1.8, ls="--", label="Dashed: 40 bar")]
ax.legend(handles=h_a, loc="lower center", bbox_to_anchor=(0.48, 1.13),
          ncol=3, fontsize=8.0, frameon=False,
          columnspacing=0.9, handletextpad=0.45, handlelength=1.8)

# Panel B
ax = axes[1]
el_f1a = df_el[(df_el["family"] == "F1A_5.39") & (df_el["mode"] == "fixed") & (df_el["model"] == "VBF1996")].sort_values("T_C")
el_f1b = df_el[(df_el["family"] == "F1B_5.39") & (df_el["mode"] == "fixed") & (df_el["model"] == "VBF1996")].sort_values("T_C")

l1, = ax.plot(el_f1a["T_C"], 100 * el_f1a["rho_hp_lo"], color="#D35400", marker="o", lw=2.1, ms=6.2, label="30 bar")
l2, = ax.plot(el_f1a["T_C"], 100 * el_f1a["rho_hp_hi"], color="#E67E22", marker="s", lw=2.1, ls="--", ms=5.8, label="40 bar")
l3, = ax.plot(el_f1b["T_C"], 100 * el_f1b["rho_hp_lo"], color="#1F77B4", marker="^", lw=2.1, ms=6.4, label="50 bar")
l4, = ax.plot(el_f1b["T_C"], 100 * el_f1b["rho_hp_hi"], color="#154360", marker="D", lw=2.1, ls="--", ms=5.8, label="60 bar")
style_ax(ax, "(B)", right_spine=True)
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel("HP-flash methanol recovery\n" + r"$\rho_{\mathrm{HP}}$ (%)", multialignment="center")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(71.5, 95.5)
ax.grid(True)

ax2 = ax.twinx()
ax2.plot(el_f1a["T_C"], el_f1a["eps_lo_ref"], color="#D35400", lw=1.5, ls=":", marker="o", ms=4.2, alpha=0.85)
ax2.plot(el_f1b["T_C"], el_f1b["eps_hi_ref"], color="#154360", lw=1.5, ls=":", marker="D", ms=4.2, alpha=0.85)
ax2.set_ylabel("Dew-point elasticity\n" + r"$\varepsilon_{\rho,z_M}$ (dotted)", color="#444444", multialignment="center")
ax2.tick_params(axis="y", colors="#444444")
ax2.set_ylim(0.0, 0.28)
ax2.spines["top"].set_visible(False)

h_b = [l1, l2, l3, l4,
       Line2D([0], [0], color="#444444", lw=1.5, ls=":", label=r"Dotted: $\varepsilon_{\rho,z_M}$ (30 & 60 bar)")]
ax.legend(handles=h_b, loc="lower center", bbox_to_anchor=(0.50, 1.13),
          ncol=3, fontsize=8.0, frameon=False,
          columnspacing=0.9, handletextpad=0.45, handlelength=1.8)

fig.tight_layout(rect=[0, 0, 1, 0.82])
save_both(fig, "Fig2_work_and_HP_flash_recovery")

# ==============================================================================
# FIGURE 3: 4-Panel Model Benchmark (A, B, C, D) — Single Shared External Legend
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6))

# Panel A: Paired MeOH MAE
ax = axes[0, 0]
for mod in MODELS:
    sm = f1a_fixed[f1a_fixed["model"] == mod].sort_values("T_C")
    ax.plot(sm["T_C"], sm["MeOH_MAE_pp"], color=COLORS[mod], marker=MARKERS[mod], lw=2.2, ms=6.8)
style_ax(ax, "(A)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel("Paired MeOH MAE (pp)")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(0.0, 0.72)
ax.grid(True)

# Panel B: Final-product ratio discrepancy D_Q (with 8-VLE error bars)
ax = axes[0, 1]
vle_f1a = df_vle[(df_vle["family"] == "F1A_5.39") & (df_vle["mode"] == "fixed")]
for mod in MODELS:
    sm = f1a_fixed[f1a_fixed["model"] == mod].sort_values("T_C")
    vmin = [vle_f1a[(vle_f1a["T_C"] == t) & (vle_f1a["model"] == mod)]["D_Q_pct"].min() for t in sm["T_C"]]
    vmax = [vle_f1a[(vle_f1a["T_C"] == t) & (vle_f1a["model"] == mod)]["D_Q_pct"].max() for t in sm["T_C"]]
    yerr = [sm["D_Q_pct"].values - np.array(vmin), np.array(vmax) - sm["D_Q_pct"].values]
    ax.errorbar(sm["T_C"], sm["D_Q_pct"], yerr=yerr, color=COLORS[mod], marker=MARKERS[mod],
                lw=2.2, ms=6.8, capsize=3.8, elinewidth=1.4)
style_ax(ax, "(B)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel(r"Final-product discrepancy $D_Q$ (%)")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(0.0, 30.5)
ax.grid(True)

# Panel C: Operating ratio R_Q at 50/60 bar (F1B, Fixed)
ax = axes[1, 0]
ax.axhline(1.0, color="#555555", lw=1.2, ls=":")
ref_b = f1b_fixed[f1b_fixed["model"] == "VBF1996"].sort_values("T_C")
ax.plot(ref_b["T_C"], ref_b["R_Q_ref"], color=COLORS["REF"], marker="X", lw=2.3, ms=7.2)
for mod in MODELS:
    sm = f1b_fixed[f1b_fixed["model"] == mod].sort_values("T_C")
    ax.plot(sm["T_C"], sm["R_Q_mod"], color=COLORS[mod], marker=MARKERS[mod], lw=2.1, ms=6.5)
ax.text(259.6, 1.132, r"Favors 50 bar ($R_Q > 1$)", ha="right", va="top", fontsize=8.5, color="#444444")
ax.text(230.6, 0.855, r"Favors 60 bar ($R_Q < 1$)", ha="left", va="bottom", fontsize=8.5, color="#444444")
style_ax(ax, "(C)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel(r"Operating compression ratio $R_Q$ ($e_{60}/e_{50}$)")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(0.84, 1.15)
ax.grid(True)

# Panel D: Global Decoupling Scatter (MAE vs D_Q)
ax = axes[1, 1]
seid_clean = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["pair_id"] != "F1B_50_60_T250b")]
for mod in MODELS:
    sf = seid_clean[(seid_clean["model"] == mod) & (seid_clean["mode"] == "fixed")]
    sa = seid_clean[(seid_clean["model"] == mod) & (seid_clean["mode"] == "alpha_scaled")]
    ax.scatter(sf["MeOH_MAE_pp"], sf["D_Q_pct"], color=COLORS[mod], marker=MARKERS[mod], s=44, alpha=0.88)
    ax.scatter(sa["MeOH_MAE_pp"], sa["D_Q_pct"], facecolors="none", edgecolors=COLORS[mod],
               marker=MARKERS[mod], s=50, lw=1.5)
style_ax(ax, "(D)")
ax.set_xlabel("Paired-state MeOH MAE (pp)")
ax.set_ylabel(r"Final-product discrepancy $D_Q$ (%)")
ax.set_xlim(-0.03, 0.72)
ax.set_ylim(-1.0, 29.5)
ax.grid(True)

# Shared external legend cleanly above the 2x2 grid
h3 = [Line2D([0], [0], color=COLORS["REF"], marker="X", lw=2.2, ms=6.8, label="Exp. reference")] + \
     [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=2.1, ms=6.4, label=LABELS[m]) for m in MODELS] + \
     [Line2D([0], [0], color="none", marker="o", mfc="#444444", mec="#444444", ms=6.2, label="Filled (D): fixed"),
      Line2D([0], [0], color="none", marker="o", mfc="white", mec="#444444", mew=1.5, ms=6.2, label=r"Open (D): $\alpha_{\mathrm{cat}}$-scaled")]
fig.legend(handles=h3, loc="upper center", bbox_to_anchor=(0.52, 1.015),
           ncol=4, fontsize=8.8, frameon=False,
           columnspacing=1.3, handletextpad=0.5)
fig.tight_layout(rect=[0, 0, 1, 0.915])
save_both(fig, "Fig3_four_panel_model_comparison")

# ==============================================================================
# FIGURE 4: Recovery Amplification Mechanism (3-Panel: A, B, C)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.4))
x = np.arange(len(MODELS))
short_mods = ["VBF", "Nestler-\nSRK", "Slotboom\n(6p)", "van\nSchagen"]

# Panel A
ax = axes[0]
w = 0.20
d30_f = [f1a_fixed[(f1a_fixed["T_C"] == 230) & (f1a_fixed["model"] == m)]["dD_pp"].values[0] for m in MODELS]
d50_f = [f1b_fixed[(f1b_fixed["T_C"] == 230) & (f1b_fixed["model"] == m)]["dD_pp"].values[0] for m in MODELS]
d30_a = [f1a_a[(f1a_a["T_C"] == 230) & (f1a_a["model"] == m)]["dD_pp"].values[0] for m in MODELS]
d50_a = [f1b_a[(f1b_a["T_C"] == 230) & (f1b_a["model"] == m)]["dD_pp"].values[0] for m in MODELS]

ax.bar(x - 1.5*w, d30_f, w, color="#C0392B", label="30/40 bar (fixed)")
ax.bar(x - 0.5*w, d30_a, w, color="#F2C6C2", edgecolor="#C0392B", lw=0.9, hatch="//", label=r"30/40 bar ($\alpha_{\mathrm{cat}}$)")
ax.bar(x + 0.5*w, d50_f, w, color="#1F77B4", label="50/60 bar (fixed)")
ax.bar(x + 1.5*w, d50_a, w, color="#C2DFF2", edgecolor="#1F77B4", lw=0.9, hatch="//", label=r"50/60 bar ($\alpha_{\mathrm{cat}}$)")
ax.axhline(0.0, color="#444444", lw=0.9)
ax.set_xticks(x); ax.set_xticklabels(short_mods, fontsize=8.8)
ax.set_ylabel(r"Recovery increment $\Delta D$ (pp)")
ax.set_ylim(-0.6, 6.7)
ax.grid(True, axis="y")
style_ax(ax, "(A)")
ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.14), ncol=2, fontsize=8.0,
          frameon=False, columnspacing=0.8, handletextpad=0.4)

# Panel B
ax = axes[1]
el230 = df_el[(df_el["family"] == "F1A_5.39") & (df_el["T_C"] == 230) & (df_el["mode"] == "fixed")]
slope_t = [el230[el230["model"] == m]["slope_term_pct"].values[0] for m in MODELS]
level_t = [el230[el230["model"] == m]["level_asym_term_pct"].values[0] for m in MODELS]
exact_t = [el230[el230["model"] == m]["eta_rho_exact_pct"].values[0] for m in MODELS]

ax.bar(x, slope_t, 0.50, color="#2E86C1", label=r"Slope: $\varepsilon_{40}\ln A_F$")
ax.bar(x, level_t, 0.50, bottom=slope_t, color="#F39C12", label=r"Offset: $(\varepsilon_{30}-\varepsilon_{40})\ln b_{F,30}$")
ax.scatter(x, exact_t, color="#111111", marker="D", s=52, zorder=5, label=r"Exact $\eta_\rho$")
ax.set_xticks(x); ax.set_xticklabels(short_mods, fontsize=8.8)
ax.set_ylabel(r"Recovery-bias deviation $\eta_\rho$ (%)")
ax.set_ylim(0.0, 5.6)
ax.grid(True, axis="y")
style_ax(ax, "(B)")
ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.14), ncol=2, fontsize=7.8,
          frameon=False, columnspacing=0.7, handletextpad=0.4)

# Panel C: All 4 models across 8 VLE scenarios
ax = axes[2]
sc_order = [
    ("Baseline_NRTL_Henry_PR", "Baseline"),
    ("H_H2_minus50pct", r"$H_{\mathrm{H}_2} \times 0.5$"),
    ("H_H2_plus50pct", r"$H_{\mathrm{H}_2} \times 1.5$"),
    ("H_CO2_minus15pct", r"$H_{\mathrm{CO}_2} \times 0.85$"),
    ("H_CO2_plus15pct", r"$H_{\mathrm{CO}_2} \times 1.15$"),
    ("gamma_MeOH_minus10pct", r"$\gamma_{\mathrm{MeOH}} \times 0.9$"),
    ("gamma_MeOH_plus10pct", r"$\gamma_{\mathrm{MeOH}} \times 1.1$"),
    ("Pure_PengRobinson_EOS", "Pure PR EOS"),
]
y_pos = np.arange(len(sc_order))
vle230 = df_vle[(df_vle["family"] == "F1A_5.39") & (df_vle["T_C"] == 230) & (df_vle["mode"] == "fixed")]
for mod in MODELS:
    vals = [vle230[(vle230["vle_scenario"] == sc) & (vle230["model"] == mod)]["dD_pp"].values[0] for sc, _ in sc_order]
    ax.plot(vals, y_pos, color=COLORS[mod], marker=MARKERS[mod], lw=2.0, ms=6.0, label=LABELS[mod])
ax.set_yticks(y_pos)
ax.set_yticklabels([lbl for _, lbl in sc_order], fontsize=8.8)
ax.set_ylim(7.6, -0.6)
ax.set_xlim(1.2, 7.0)
ax.set_xlabel(r"Recovery increment $\Delta D$ at 230 °C (pp)")
ax.grid(True, axis="x")
style_ax(ax, "(C)")
ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.14), ncol=2, fontsize=8.0,
          frameon=False, columnspacing=0.8, handletextpad=0.4)

fig.tight_layout(rect=[0, 0, 1, 0.81])
save_both(fig, "Fig4_recovery_amplification_mechanism")

# ==============================================================================
# FIGURE 5: Closed Industrial Recycle-Loop Analysis (3-Panel: A, B, C)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.5))
rec50_f = df_rec_pr[(df_rec_pr["P_pair"] == "50/70") & (df_rec_pr["beta_purge"] == 0.05) & (df_rec_pr["mode"] == "fixed")]
rec50_a = df_rec_pr[(df_rec_pr["P_pair"] == "50/70") & (df_rec_pr["beta_purge"] == 0.05) & (df_rec_pr["mode"] == "alpha_scaled")]

# Panel A
ax = axes[0]
ax.axhspan(0.25, 0.65, color="#2ECC71", alpha=0.11, zorder=0)
for mod in MODELS:
    sm = rec50_f[rec50_f["model"] == mod].sort_values("T_C")
    ax.plot(sm["T_C"], sm["e_Q_lo"], color=COLORS[mod], marker=MARKERS[mod], lw=2.1, ls="-", ms=6.2)
    ax.plot(sm["T_C"], sm["e_Q_hi"], color=COLORS[mod], marker=MARKERS[mod], lw=1.8, ls="--", ms=5.6, mfc="white")
style_ax(ax, "(A)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel("Total compression work\n(kWh kg$^{-1}$ MeOH)", multialignment="center")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(0.24, 0.88)
ax.grid(True)

h5a = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=2.0, ms=5.8, label=LABELS[m]) for m in MODELS] + \
      [Line2D([0], [0], color="#444444", lw=1.9, ls="-", label="Solid: 50 bar"),
       Line2D([0], [0], color="#444444", lw=1.8, ls="--", label="Dashed: 70 bar")]
ax.legend(handles=h5a, loc="lower center", bbox_to_anchor=(0.50, 1.14), ncol=2, fontsize=7.8,
          frameon=False, columnspacing=0.8, handletextpad=0.4)

# Panel B
ax = axes[1]
ax.axhline(1.0, color="#555555", lw=1.2, ls=":")
for mod in MODELS:
    sm_f = rec50_f[rec50_f["model"] == mod].sort_values("T_C")
    sm_a = rec50_a[rec50_a["model"] == mod].sort_values("T_C")
    ax.plot(sm_f["T_C"], sm_f["R_Q"], color=COLORS[mod], marker=MARKERS[mod], lw=2.1, ls="-", ms=6.2)
    ax.plot(sm_a["T_C"], sm_a["R_Q"], color=COLORS[mod], marker=MARKERS[mod], lw=1.6, ls="--", ms=5.4, mfc="white")
ax.text(259.5, 1.148, "Favors 50 bar", ha="right", va="top", fontsize=8.5, color="#444444")
ax.text(259.5, 0.855, "Favors 70 bar", ha="right", va="bottom", fontsize=8.5, color="#444444")
style_ax(ax, "(B)")
ax.set_xlabel("Reactor temperature (°C)")
ax.set_ylabel("Recycle-loop ratio\n" + r"$R_Q$ ($e_{70}/e_{50}$)", multialignment="center")
ax.set_xticks([230, 240, 250, 260])
ax.set_ylim(0.84, 1.16)
ax.grid(True)

h5b = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=2.0, ms=5.8, label=LABELS[m]) for m in MODELS] + \
      [Line2D([0], [0], color="#444444", lw=2.0, ls="-", label="Solid: fixed"),
       Line2D([0], [0], color="#444444", lw=1.6, ls="--", label=r"Dashed: $\alpha_{\mathrm{cat}}$")]
ax.legend(handles=h5b, loc="lower center", bbox_to_anchor=(0.50, 1.14), ncol=2, fontsize=7.8,
          frameon=False, columnspacing=0.8, handletextpad=0.4)

# Panel C
ax = axes[2]
betas_pct = [2, 5, 10]
l_dq = []
for ppair, ls, mk_lbl in [("30/40", "-", "30/40 bar"), ("50/70", "--", "50/70 bar")]:
    sub_b = df_rec_pr[(df_rec_pr["P_pair"] == ppair) & (df_rec_pr["T_C"] == 230) &
                      (df_rec_pr["mode"] == "fixed") & (df_rec_pr["model"] == "VBF1996")].sort_values("beta_purge")
    ln, = ax.plot(100 * sub_b["beta_purge"], sub_b["D_Q_vs_Slotboom_pct"], color="#C0392B", ls=ls,
                  marker="o", lw=2.2, ms=6.4, label=f"$D_Q$ ({mk_lbl})")
    l_dq.append(ln)
style_ax(ax, "(C)", right_spine=True)
ax.set_xlabel(r"Loop purge fraction $\beta$ (%)")
ax.set_ylabel("VBF vs. Slotboom\n" + r"total $D_Q$ (%)", color="#C0392B", multialignment="center")
ax.tick_params(axis="y", colors="#C0392B")
ax.set_xticks(betas_pct)
ax.set_ylim(0, 25.5)
ax.grid(True)

ax2 = ax.twinx()
l_dd = []
for ppair, ls, mk_lbl in [("30/40", "-", "30/40 bar"), ("50/70", "--", "50/70 bar")]:
    sub_b = df_rec_pr[(df_rec_pr["P_pair"] == ppair) & (df_rec_pr["T_C"] == 230) &
                      (df_rec_pr["mode"] == "fixed") & (df_rec_pr["model"] == "VBF1996")].sort_values("beta_purge")
    ln, = ax2.plot(100 * sub_b["beta_purge"], sub_b["dD_vs_Slotboom_pp"], color="#1F77B4", ls=ls,
                   marker="s", lw=2.0, ms=6.0, label=f"$\\Delta D$ ({mk_lbl})")
    l_dd.append(ln)
ax2.set_ylabel("Recovery increment\n" + r"$\Delta D$ (pp)", color="#1F77B4", multialignment="center")
ax2.tick_params(axis="y", colors="#1F77B4")
ax2.set_ylim(0, 1.05)
ax2.spines["top"].set_visible(False)

ax.legend(handles=l_dq + l_dd, loc="lower center", bbox_to_anchor=(0.50, 1.14), ncol=2, fontsize=7.8,
          frameon=False, columnspacing=0.8, handletextpad=0.4, handlelength=2.3)

fig.tight_layout(rect=[0, 0, 1, 0.78])
save_both(fig, "Fig5_industrial_recycle_scaleup")

# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Stagewise Decomposition (A, B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
x = np.arange(4)
temps = [230, 240, 250, 260]
w = 0.20
for idx, (col_name, tag) in enumerate([("dD_hp_pp", "(A)"), ("dD_lp_pp", "(B)")]):
    ax = axes[idx]
    for i, mod in enumerate(MODELS):
        sm = f1a_fixed[f1a_fixed["model"] == mod].sort_values("T_C")
        ax.bar(x + (i - 1.5) * w, sm[col_name].values, w, color=COLORS[mod], label=LABELS[mod])
    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([f"{t} °C" for t in temps])
    ax.set_ylabel("Signed recovery increment (pp)")
    style_ax(ax, tag)
    ax.grid(True, axis="y")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=4, frameon=False, columnspacing=1.5)
fig.tight_layout(rect=[0, 0, 1, 0.90])
save_both(fig, "FigS1_stagewise_decomposition")

# ==============================================================================
# SUPPLEMENTARY FIGURE S2: Independent Validation Dataset (Javed et al.) (A, B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True)
tu_02 = df_p4[(df_p4["dataset"] == "TUBerlin") & (df_p4["family"] == "mcat_0.2g")]
for idx, (mode, tag) in enumerate([("fixed", "(A)"), ("alpha_scaled", "(B)")]):
    ax = axes[idx]
    sm_all = tu_02[tu_02["mode"] == mode]
    x = np.arange(3)
    w = 0.20
    for i, mod in enumerate(MODELS):
        sm = sm_all[sm_all["model"] == mod].sort_values("T_C")
        ax.bar(x + (i - 1.5) * w, sm["D_F_pct"].values, w, color=COLORS[mod], alpha=0.40)
        ax.bar(x + (i - 1.5) * w, sm["dD_pp"].values, w, bottom=sm["D_F_pct"].values,
               color=COLORS[mod], edgecolor="#222222", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(["230 °C", "240 °C", "250 °C"])
    ax.set_ylim(0, 24.5)
    style_ax(ax, tag)
    ax.grid(True, axis="y")

axes[0].set_ylabel(r"Discrepancy $D_F$ (light) + $\Delta D$ (solid) (%)")
hs2 = [Patch(facecolor=COLORS[m], edgecolor="#222222", lw=0.6, label=LABELS[m]) for m in MODELS]
fig.legend(handles=hs2, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=4, frameon=False, columnspacing=1.5)
fig.tight_layout(rect=[0, 0, 1, 0.90])
save_both(fig, "FigS2_independent_validation")

# ==============================================================================
# SUPPLEMENTARY FIGURE S3: Second Feed Family (H2-rich F2A & F2B) (A, B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
f2a_f = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F2A_9.88") & (df_p4["mode"] == "fixed")]
f2b_f = df_p4[(df_p4["dataset"] == "Seidel") & (df_p4["family"] == "F2B_9.84") & (df_p4["mode"] == "fixed")]
for idx, (sub, tag, ticks) in enumerate([(f2a_f, "(A)", [230, 240, 250]), (f2b_f, "(B)", [230, 240, 250, 260])]):
    ax = axes[idx]
    for mod in MODELS:
        sm = sub[sub["model"] == mod].sort_values("T_C")
        ax.plot(sm["T_C"], sm["D_Q_pct"], color=COLORS[mod], marker=MARKERS[mod], lw=2.2, ms=6.6, label=LABELS[mod])
    style_ax(ax, tag)
    ax.set_xlabel("Reactor temperature (°C)")
    ax.set_xticks(ticks)
    ax.grid(True)

axes[0].set_ylabel(r"Final-product discrepancy $D_Q$ (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.03),
           ncol=4, frameon=False, columnspacing=1.5)
fig.tight_layout(rect=[0, 0, 1, 0.90])
save_both(fig, "FigS3_H2rich_feed_family")

print("DONE! PNG files:", len(list(PNG_DIR.glob("*.png"))), "| TIFF files:", len(list(TIFF_DIR.glob("*.tiff"))))
for p in sorted(PNG_DIR.glob("*.png")):
    tp = TIFF_DIR / f"{p.stem}.tiff"
    print(f"  {p.stem:36s} PNG={p.stat().st_size//1024:4d} KB | TIFF={tp.stat().st_size//1024:4d} KB")
