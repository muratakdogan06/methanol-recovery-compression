"""Step 7c: Generate updated JIEC Graphical Abstract (PNG + LZW-TIFF):
- Updates HP-flash dominance badge to '>99.8% of ΔD' and LP+Col. to '<0.2%' per quantitative audit
- Removes subtitle text under Panels 2 and 3 ('Seidel 30/40 bar, 230 °C' and '50 vs. 70 bar (α-scaled, 230 °C)')
- Reclaims vertical space symmetrically so Panels 2 and 3 sit balanced below the top banners
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path("/Users/muratakdogan/Documents/ChatGPT/MeCAT makale önerileri/jiec_revision_2026")
OUT = ROOT / "outputs"
PKG = ROOT / "submission_package"

df_p4 = pd.read_csv(OUT / "step4_paired_metrics_4models.csv")
df_rec_pr = pd.read_csv(OUT / "step6_recycle_pairs.csv")
df_pfr_ga = pd.read_csv(OUT / "step6b_pfr_recycle_pairs.csv")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#94A3B8",
})

fig = plt.figure(figsize=(13.2, 5.2), facecolor="white")

bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
bg_ax.set_xlim(0, 1)
bg_ax.set_ylim(0, 1)
bg_ax.axis("off")

panels = [
    (0.012, 0.035, 0.340, 0.925, "#1B365D", "1. Process & Flash Boundary"),
    (0.372, 0.035, 0.328, 0.925, "#B83B2A", "2. Outlet MAE ≠ Compression Error"),
    (0.720, 0.035, 0.268, 0.925, "#1E7E4E", "3. Recycle Pressure Decision"),
]
for px, py, pw, ph, accent, title in panels:
    card = mpatches.FancyBboxPatch(
        (px, py), pw, ph, boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#FAFBFD", edgecolor="#D6DEE8", linewidth=1.1, zorder=1
    )
    bg_ax.add_patch(card)
    bar = mpatches.FancyBboxPatch(
        (px + 0.004, py + ph - 0.068), pw - 0.008, 0.064,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=accent, edgecolor="none", zorder=2
    )
    bg_ax.add_patch(bar)
    bg_ax.text(px + pw / 2, py + ph - 0.036, title,
               ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=3)

# Inter-panel flow chevrons
for cx in [0.362, 0.710]:
    bg_ax.annotate("", xy=(cx + 0.009, 0.50), xytext=(cx - 0.009, 0.50),
                   arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.42",
                                   lw=2.2, color="#4A5568"), zorder=4)

# ------------------------------------------------------------------------------
# ZONE 1 (LEFT): Vector PFD Schematic + Factorization Pill
# ------------------------------------------------------------------------------
ax_pfd = fig.add_axes([0.018, 0.05, 0.328, 0.82], zorder=5)
ax_pfd.set_xlim(0, 10.0)
ax_pfd.set_ylim(0, 7.6)
ax_pfd.axis("off")

# Feed arrow
ax_pfd.annotate("", xy=(1.42, 4.1), xytext=(0.08, 4.1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.3", lw=2.0, color="#2C3E50"))
ax_pfd.text(0.66, 4.70, "CO₂ + 3H₂", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2C3E50")

# Compressor
comp = mpatches.Polygon([[1.42, 3.55], [2.48, 3.78], [2.48, 4.42], [1.42, 4.65]],
                        closed=True, facecolor="#E2E8F0", edgecolor="#475569", linewidth=1.8, zorder=3)
ax_pfd.add_patch(comp)
ax_pfd.text(1.95, 4.10, "Comp.", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B", zorder=4)
ax_pfd.text(1.95, 3.18, "30–70 bar", ha="center", va="top", fontsize=7.4, color="#475569")

# Arrow Comp -> Reactor
ax_pfd.annotate("", xy=(3.15, 4.1), xytext=(2.51, 4.1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", lw=1.8, color="#475569"))

# CZA Reactor
rx = mpatches.FancyBboxPatch((3.20, 3.15), 1.30, 1.90, boxstyle="round,pad=0.05,rounding_size=0.35",
                             facecolor="#FDE8E4", edgecolor="#C0392B", linewidth=2.0, zorder=3)
ax_pfd.add_patch(rx)
bed = mpatches.Rectangle((3.26, 3.36), 1.18, 1.48, facecolor="#F8D2CC", edgecolor="#D98880",
                         linewidth=0.5, hatch="///", alpha=0.55, zorder=3.4)
ax_pfd.add_patch(bed)
ax_pfd.text(3.85, 4.10, "CZA\nReactor", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#7B241C",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F3", edgecolor="none", alpha=0.92), zorder=4.5)
ax_pfd.text(3.85, 2.86, "4 Models", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#C0392B")

# Arrow Reactor -> HP Flash
ax_pfd.annotate("", xy=(5.25, 4.1), xytext=(4.58, 4.1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", lw=1.8, color="#475569"))

# HP Flash Drum
hp_liq = mpatches.FancyBboxPatch((5.33, 3.10), 1.34, 0.85, boxstyle="round,pad=0.02,rounding_size=0.25",
                                 facecolor="#BEE3F8", edgecolor="none", zorder=3.2)
ax_pfd.add_patch(hp_liq)
hp = mpatches.FancyBboxPatch((5.30, 3.05), 1.40, 2.10, boxstyle="round,pad=0.04,rounding_size=0.40",
                             facecolor="none", edgecolor="#1565C0", linewidth=2.6, zorder=4)
ax_pfd.add_patch(hp)
ax_pfd.plot([5.32, 6.68], [3.95, 3.95], color="#1565C0", lw=1.2, ls="--", zorder=4)
ax_pfd.text(6.00, 4.50, "HP\nFlash", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0D47A1", zorder=5)

# Updated badge: >99.8% of ΔD (verified by quantitative audit)
badge = mpatches.FancyBboxPatch((4.95, 1.98), 2.15, 0.58, boxstyle="round,pad=0.04,rounding_size=0.16",
                                facecolor="#1565C0", edgecolor="none", zorder=5)
ax_pfd.add_patch(badge)
ax_pfd.text(6.02, 2.27, ">99.8% of ΔD", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)
ax_pfd.annotate("", xy=(6.00, 3.00), xytext=(6.00, 2.60),
                arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.22", lw=1.6, color="#1565C0"), zorder=5)

# Recycle loop overhead
ax_pfd.plot([6.00, 6.00, 1.95, 1.95], [5.20, 6.55, 6.55, 4.72], color="#1E8449", lw=2.0, zorder=2)
ax_pfd.annotate("", xy=(1.95, 4.65), xytext=(1.95, 5.05),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.28", lw=2.0, color="#1E8449"), zorder=4)
ax_pfd.text(3.85, 6.72, "Gas Recycle Loop", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E8449")

# Purge branch
ax_pfd.annotate("", xy=(7.35, 7.25), xytext=(6.00, 6.55),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.26", lw=1.7, color="#1E8449", ls="--"), zorder=4)
ax_pfd.text(7.50, 7.18, "Purge (5%)", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1E8449")

# Bottoms -> LP Flash + Column (<0.2%)
ax_pfd.annotate("", xy=(7.42, 3.55), xytext=(6.74, 3.55),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.24", lw=1.6, color="#64748B"))
lp = mpatches.FancyBboxPatch((7.46, 3.15), 1.24, 1.85, boxstyle="round,pad=0.04,rounding_size=0.22",
                             facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.4, zorder=3)
ax_pfd.add_patch(lp)
for ty in [3.55, 3.95, 4.35]:
    ax_pfd.plot([7.60, 8.56], [ty, ty], color="#CBD5E1", lw=1.0, zorder=3.5)
ax_pfd.text(8.08, 4.08, "LP +\nCol.", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#475569", zorder=4)
ax_pfd.text(8.08, 2.86, "<0.2%", ha="center", va="top", fontsize=7.4, color="#64748B")

# MeOH Product arrow
ax_pfd.annotate("", xy=(9.85, 4.08), xytext=(8.76, 4.08),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.30", lw=2.2, color="#1E8449"))
ax_pfd.text(9.35, 4.46, "CH₃OH", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E8449")

# Factorization formula pill
eq_box = mpatches.FancyBboxPatch((0.35, 0.25), 9.30, 1.32, boxstyle="round,pad=0.04,rounding_size=0.20",
                                 facecolor="white", edgecolor="#CBD5E1", linewidth=1.3, zorder=3)
ax_pfd.add_patch(eq_box)
ax_pfd.text(3.75, 1.07, r"$R_{\mathrm{model}} / R_{\mathrm{ref}} =$",
            ha="right", va="center", fontsize=10.5, fontweight="bold", color="#1E293B", zorder=4)
ax_pfd.text(4.60, 1.07, r"$A_W$", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#475569", zorder=4)
ax_pfd.text(5.40, 1.07, "·", ha="center", va="center", fontsize=13, fontweight="bold", color="#64748B", zorder=4)
ax_pfd.text(6.20, 1.07, r"$A_F$", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#C0392B", zorder=4)
ax_pfd.text(7.00, 1.07, "·", ha="center", va="center", fontsize=13, fontweight="bold", color="#64748B", zorder=4)
ax_pfd.text(7.85, 1.07, r"$A_\rho$", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1565C0", zorder=4)

ax_pfd.text(4.60, 0.50, "Work", ha="center", va="center", fontsize=7.6, color="#475569", zorder=4)
ax_pfd.text(6.20, 0.50, "Reactor", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#C0392B", zorder=4)
ax_pfd.text(7.85, 0.50, "HP Flash", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1565C0", zorder=4)

# ------------------------------------------------------------------------------
# ZONE 2 (CENTER): MeOH MAE vs. Stacked Compression D_Q (subtitle removed!)
# ------------------------------------------------------------------------------
sub_ga = df_p4[(df_p4["family"] == "F1A_5.39") & (df_p4["T_C"].round() == 230)]
rows_ga = [
    ("fixed", "VBF1996", "VBF"),
    ("fixed", "Slotboom2020_6p", "Slotboom"),
    ("fixed", "vanSchagen2025_7p", "van Schagen"),
    ("fixed", "Nestler2020_SRK", "Nestler"),
    ("alpha_scaled", "Nestler2020_SRK", "Nestler + α"),
]
labels_ga, mae_ga, df_ga, dd_ga, dq_ga = [], [], [], [], []
for mode_k, mod_k, lbl in rows_ga:
    r = sub_ga[(sub_ga["mode"] == mode_k) & (sub_ga["model"] == mod_k)].iloc[0]
    labels_ga.append(lbl)
    mae_ga.append(float(r["MeOH_MAE_pp"]))
    df_ga.append(float(r["D_F_pct"]))
    dd_ga.append(float(r["dD_pp"]))
    dq_ga.append(float(r["D_Q_pct"]))

y_pos = np.arange(len(labels_ga))[::-1]

ax_mae = fig.add_axes([0.448, 0.225, 0.088, 0.625], zorder=5)
ax_dq  = fig.add_axes([0.556, 0.225, 0.132, 0.625], zorder=5)

for ax_sub in (ax_mae, ax_dq):
    ax_sub.set_facecolor("none")
    ax_sub.spines["top"].set_visible(False)
    ax_sub.spines["right"].set_visible(False)
    ax_sub.spines["left"].set_color("#94A3B8")
    ax_sub.spines["bottom"].set_color("#94A3B8")
    ax_sub.tick_params(axis="x", labelsize=7.5, colors="#475569")

bar_colors_mae = ["#5B8FA8", "#2A9D8F", "#5B8FA8", "#5B8FA8", "#1E8449"]
ax_mae.barh(y_pos, mae_ga, height=0.56, color=bar_colors_mae, edgecolor="white", lw=0.8)
ax_mae.set_yticks(y_pos)
ax_mae.set_yticklabels(labels_ga, fontsize=8.3, fontweight="bold", color="#1E293B")
ax_mae.set_xlim(0, 0.92)
ax_mae.set_xticks([0, 0.3, 0.6])
ax_mae.set_xlabel("MeOH MAE (pp)", fontsize=8.0, fontweight="bold", color="#334155")
ax_mae.grid(axis="x", ls=":", alpha=0.45, color="#94A3B8")
for y, v in zip(y_pos, mae_ga):
    ax_mae.text(v + 0.025, y, f"{v:.2f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B")

ax_dq.barh(y_pos, df_ga, height=0.56, color="#D9534F", edgecolor="white", lw=0.7, label="Reactor ($D_F$)")
ax_dq.barh(y_pos, dd_ga, left=df_ga, height=0.56, color="#1565C0", edgecolor="white", lw=0.7, label="HP Flash (+ΔD)")
ax_dq.set_yticks(y_pos)
ax_dq.set_yticklabels([])
ax_dq.set_xlim(0, 35.5)
ax_dq.set_xticks([0, 10, 20, 30])
ax_dq.set_xlabel("Compression Error $D_Q$ (%)", fontsize=8.0, fontweight="bold", color="#334155")
ax_dq.grid(axis="x", ls=":", alpha=0.45, color="#94A3B8")
for y, dq_v, lbl in zip(y_pos, dq_ga, labels_ga):
    txt_col = "#B83B2A" if lbl in ("VBF", "Nestler + α") else "#1E293B"
    suffix = " ↑" if lbl == "Nestler + α" else ""
    ax_dq.text(dq_v + 0.7, y, f"{dq_v:.1f}%{suffix}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=txt_col)

ax_dq.legend(loc="upper center", bbox_to_anchor=(0.08, -0.18), ncol=2, frameon=False, fontsize=7.8,
             handlelength=1.1, columnspacing=1.1)

# ------------------------------------------------------------------------------
# ZONE 3 (RIGHT): Closed Recycle Loop 50 vs. 70 bar Split (subtitle removed!)
# ------------------------------------------------------------------------------
ax_rec = fig.add_axes([0.798, 0.225, 0.178, 0.625], zorder=5)
ax_rec.set_facecolor("none")
ax_rec.spines["top"].set_visible(False)
ax_rec.spines["right"].set_visible(False)
ax_rec.spines["left"].set_color("#94A3B8")
ax_rec.spines["bottom"].set_color("#94A3B8")

ax_rec.axvspan(0.81, 1.00, color="#E8F8F0", alpha=0.85, zorder=0)
ax_rec.axvspan(1.00, 1.19, color="#FDECEC", alpha=0.85, zorder=0)
ax_rec.axvline(1.00, color="#1E293B", lw=1.4, ls="--", zorder=2)

rec_models = [
    ("VBF1996", "VBF"),
    ("Slotboom2020_6p", "Slotboom"),
    ("vanSchagen2025_7p", "van Schagen"),
    ("Nestler2020_SRK", "Nestler"),
]
cstr_230 = df_rec_pr[(df_rec_pr["P_pair"] == "50/70") & (df_rec_pr["beta_purge"] == 0.05) &
                     (df_rec_pr["mode"] == "alpha_scaled") & (df_rec_pr["T_C"] == 230)]
pfr_230  = df_pfr_ga[(df_pfr_ga["mode"] == "alpha_scaled") & (df_pfr_ga["T_C"] == 230)]

y_rec = np.arange(len(rec_models))[::-1]
for yi, (mk, lbl) in zip(y_rec, rec_models):
    rq_c = float(cstr_230[cstr_230["model"] == mk]["R_Q"].iloc[0])
    rq_p = float(pfr_230[pfr_230["model"] == mk]["R_Q"].iloc[0])
    col_c = "#C0392B" if rq_c > 1.0 else "#1E8449"
    col_p = "#C0392B" if rq_p > 1.0 else "#1E8449"
    ax_rec.plot([1.0, rq_c], [yi + 0.13, yi + 0.13], color=col_c, lw=1.8, alpha=0.8, zorder=3)
    ax_rec.plot([1.0, rq_p], [yi - 0.13, yi - 0.13], color=col_p, lw=1.8, alpha=0.8, zorder=3)
    ax_rec.scatter([rq_c], [yi + 0.13], s=44, marker="o", color=col_c, edgecolor="white", lw=0.7, zorder=4)
    ax_rec.scatter([rq_p], [yi - 0.13], s=42, marker="D", color=col_p, edgecolor="white", lw=0.7, zorder=4)

ax_rec.text(0.905, 3.50, "← 70 bar", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E8449")
ax_rec.text(1.095, 3.50, "50 bar →", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#C0392B")

ax_rec.set_yticks(y_rec)
ax_rec.set_yticklabels([x[1] for x in rec_models], fontsize=8.2, fontweight="bold", color="#1E293B")
ax_rec.set_xlim(0.81, 1.19)
ax_rec.set_ylim(-0.55, 3.78)
ax_rec.set_xticks([0.85, 1.00, 1.15])
ax_rec.tick_params(axis="x", labelsize=7.5, colors="#475569")
ax_rec.set_xlabel("Compression Ratio $R_Q$", fontsize=8.0, fontweight="bold", color="#334155")

h_cstr = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markersize=6.5, label="CSTR")
h_pfr  = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#334155", markersize=6.0, label="PFR")
ax_rec.legend(handles=[h_cstr, h_pfr], loc="upper left", bbox_to_anchor=(-0.34, -0.18),
              ncol=2, frameon=False, fontsize=7.7, handletextpad=0.3, columnspacing=0.7)
bg_ax.text(0.918, 0.088, "Purge ΔD < 0.8 pp", ha="center", va="center",
           fontsize=7.6, fontweight="bold", color="#1E7E4E",
           bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F8F0", edgecolor="#1E7E4E", lw=0.9), zorder=6)

png_out = PKG / "Graphical_Abstract_JIEC_revised.png"
tif_out = PKG / "Graphical_Abstract_JIEC_revised.tif"
fig.savefig(png_out, dpi=300)
fig.savefig(tif_out, dpi=300, pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)
print("Saved PNG:", png_out, png_out.stat().st_size)
print("Saved TIF:", tif_out, tif_out.stat().st_size)
