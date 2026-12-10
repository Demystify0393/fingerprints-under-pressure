"""
final_figs.py - Create survival curve, LOGO matrix, and fold composition figures.
"""
import csv

import matplotlib.pyplot as plt

CURVES = "outputs/breakpoints/breakpoints_curves.csv"
AUC = "outputs/lenses/lenses_auc.csv"
FAMILIES = ("jpeg", "blur", "resize")
LENS_NAMES = ["coldstart", "colour", "combined", "residual", "spectrum"]

with open(CURVES, encoding="utf-8", newline="") as f:
    curves = list(csv.DictReader(f))
with open(AUC, encoding="utf-8", newline="") as f:
    auc = list(csv.DictReader(f))

plotted = {}
# Get fig 1's data
for r in curves:
    if r["population"] == "test_primary":
        plotted.setdefault((r["lens"], r["family"]), []).append((int(r["rung_index"]), float(r["auc"]), r["condition"]))

# Get fig 2's data
fold_order = list(dict.fromkeys(r["eval_set"] for r in auc if r["eval_set"].startswith("fold_")))
lens_order = list(dict.fromkeys(r["lens"] for r in auc if r["eval_set"] == "train_insample"))
grid = {(r["lens"], r["eval_set"]): float(r["auc"]) for r in auc if r["eval_set"].startswith("fold_") and r["condition"] == "anchor"}

# F1 - survival curves, one panel per family
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, family in zip(axes, FAMILIES):
    for lens in LENS_NAMES:
        pts = sorted(plotted[(lens, family)])
        ax.plot(range(len(pts)), [v for _, v, _ in pts], marker="o", ms=3, label=lens.title())
        ax.set_xticks(range(len(pts)), labels=[c.split("_", 1)[-1].title() for _, _, c in pts], rotation=45, ha="right", fontsize=7)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.set_title(family.title(), fontsize=10)
    ax.set_ylim(0.40, 1.0)
axes[0].set_ylabel("AUC (fake-positive)")
axes[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig("outputs/figures/writeup_f1_survival_curves.png", dpi=200)

# F2 - LOGO anchor heatmap (anchor cells only)
fig2, ax = plt.subplots(figsize=(7.2, 3))
im = ax.imshow([[grid[(lens, fold)] for fold in fold_order] for lens in lens_order], cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
ax.set_title("LOGO Anchor AUCs (held-out generator's fakes vs Nature)")
ax.set_xticks(range(len(fold_order)), labels=[f_.removeprefix("fold_") for f_ in fold_order], rotation=25, ha="right", fontsize=8)
ax.set_yticks(range(len(lens_order)), labels=[lens.title() for lens in lens_order], fontsize=8)
for i, lens in enumerate(lens_order):
    for j, fold in enumerate(fold_order):
        value = grid[(lens, fold)]
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color="white" if value < 0.75 else "black")
fig2.colorbar(im, ax=ax, label="AUC (fake-positive)")
fig2.tight_layout()
fig2.savefig("outputs/figures/writeup_f2_logo_matrix.png", dpi=200)

# F3 - population composition: real vs. fake across primaries and LOGO folds
POPULATION_ORDER = ["train_insample", "cal_checkpoint", "test_primary"] + fold_order
POPULATION_LABELS = {"train_insample": "Train (insample)", "cal_checkpoint": "Calibration", "test_primary": "Test"}
# Get fig 3 data
counts = {r["eval_set"]: (int(r["n_real"]), int(r["n_fake"])) for r in auc}
reals = [counts[p][0] for p in POPULATION_ORDER]
fakes = [counts[p][1] for p in POPULATION_ORDER]

fig3, ax = plt.subplots(figsize=(8.2, 3.2))
x = range(len(POPULATION_ORDER))
ax.bar(x, reals, color="tab:blue", label="Real (Nature)")
ax.bar(x, fakes, bottom=reals, color="tab:orange", label="Fake (generators)")
ax.set_xticks(x, labels=[POPULATION_LABELS.get(p, p.removeprefix("fold_").replace("_", " "))
                         for p in POPULATION_ORDER], rotation=25, ha="right", fontsize=8)
for i, (nr, nf) in enumerate(zip(reals, fakes)):
    ax.text(i, nr / 2, f"{nr / (nr + nf):.0%}", ha="center", va="center", fontsize=7, color="white")
    ax.text(i, nr + nf, f"{nr + nf:,}", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("Images")
ax.set_title("Eval-set Composition: Real vs. Fake Across Populations and LOGO Folds")
ax.legend(fontsize=8)
# Provide more space depending on nr and nf values
ax.set_ylim(0, max(nr + nf for nr, nf in zip(reals, fakes)) * 1.1)
fig3.tight_layout()
fig3.savefig("outputs/figures/writeup_f3_fold_composition.png", dpi=200)
