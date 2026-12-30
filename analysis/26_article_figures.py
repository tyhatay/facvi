"""Figures 3-12 of the revised manuscript, in the design of the earlier figure scripts (06-09). Run from the repo root."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

OUT = Path("outputs/v2/paper4")
OUT.mkdir(parents=True, exist_ok=True)
R = json.load(open("outputs/v2/results.json", encoding="utf-8"))
R2 = json.load(open("outputs/v2/results2.json", encoding="utf-8"))

# index, variables and weights exactly as in scripts/16 (its first section, nothing written)
src = Path(__file__).with_name("16_access_index_v2.py").read_text(encoding="utf-8")
src = src[: src.index("# ── 2. spatial structure")].replace('wdf.to_csv(OUT / "weights.csv", index=False)', "")
ns = {"__file__": str(Path(__file__).with_name("16_access_index_v2.py").resolve()), "__name__": "idx"}
exec(compile(src, "16", "exec"), ns)
grid, X, w, names, idx, cls, m06 = (ns[k] for k in ("grid", "X", "w", "names", "idx_val", "cls", "m06"))
assert abs(idx.mean() - R["index"]["mean"]) < 1e-9
C = pd.read_pickle("outputs/v2/cells.pkl")
eco = gpd.read_file("data/ecoregions_turkey.gpkg").to_crs("EPSG:4326")

SHORT = {"Zagros Mountains forest steppe": "Zagros F. Steppe", "Eastern Anatolian montane steppe": "E. Anatolian Steppe",
         "Eastern Anatolian deciduous forests": "E. Anatolian Decid.", "Caucasus mixed forests": "Caucasus Mixed",
         "Northern Anatolian conifer and deciduous forests": "N. Anatolian Conifer",
         "Euxine-Colchic broadleaf forests": "Euxine-Colchic",
         "Central Anatolian steppe and woodlands": "C. Anatolian Steppe-Wood",
         "Southern Anatolian montane conifer and deciduous forests": "S. Anatolian Montane",
         "Eastern Mediterranean conifer-broadleaf forests": "E. Mediterranean",
         "Anatolian conifer and deciduous mixed forests": "Anatolian Mixed",
         "Aegean and Western Turkey sclerophyllous and mixed forests": "Aegean-W. Turkey",
         "Balkan mixed forests": "Balkan Mixed"}
ORDER = [r["eco"] for r in R["ecoregions"]]
PAL = dict(zip(ORDER, plt.colormaps["tab20"](np.linspace(0, 1, len(ORDER)))))
VAR = {"S1": "Terrain Slope (S1)", "S2": "Topographic Wetness Index (S2)", "S3": "Soil Erodibility, K-factor (S3)",
       "S4": "Veg. Cover / NDVI inv. (S4)", "S5": "Snow Cover Days (S5)", "N1": "Road Density (N1)",
       "N2": "Road Surface Quality (N2)", "N3": "Drainage Proximity (N3)", "N4": "Fire Watchtower Dist. (N4)",
       "N5": "Fire Mgmt. Centre Dist. (N5)"}
DIM = {"Physical": "#4CAF50", "Network": "#FF9800"}
DC = {v: DIM["Physical" if v[0] == "S" else "Network"] for v in names}
XL = ["Very\nLow", "Low", "Medium", "High", "Very\nHigh"]
SC = [("s245_50", "SSP2-4.5\n2041–60"), ("s245_90", "SSP2-4.5\n2081–2100"), ("s585_50", "SSP5-8.5\n2041–60"),
      ("s585_90", "SSP5-8.5\n2081–2100")]
PATCHES = [mpatches.Patch(color=c, label=f"{d} ({d[0] if d == 'Network' else 'S'}1–{'N' if d == 'Network' else 'S'}5)")
           for d, c in DIM.items()]


def save(fig, n):
    fig.savefig(OUT / f"Figure {n}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Figure", n, flush=True)


# rasters as in scripts/06 (centroid lon/lat on a ~1 km mesh)
LON, LAT = grid.geometry.centroid.x.values, grid.geometry.centroid.y.values


def raster(lon, lat, v, res=0.009):
    ni, nj = int(round((LAT.max() - LAT.min()) / res)) + 1, int(round((LON.max() - LON.min()) / res)) + 1
    r = np.full((ni, nj), np.nan, dtype=np.float32)
    r[np.clip(np.round((LAT.max() - lat) / res).astype(int), 0, ni - 1),
      np.clip(np.round((lon - LON.min()) / res).astype(int), 0, nj - 1)] = v
    return r, [LON.min() - res / 2, LON.max() + res / 2, LAT.min() - res / 2, LAT.max() + res / 2]


def mapax(ax, lon, lat, v, title, cmap, vmin=None, vmax=None, norm=None, note=None, label=None):
    r, ext = raster(lon, lat, v)
    cm = plt.colormaps[cmap].copy() if isinstance(cmap, str) else cmap
    cm.set_bad("#d4d4d4")
    kw = dict(norm=norm) if norm else dict(vmin=vmin, vmax=vmax)
    im = ax.imshow(r, cmap=cm, extent=ext, origin="upper", aspect="auto", interpolation="nearest", **kw)
    eco.boundary.plot(ax=ax, color="white", linewidth=0.9, alpha=0.55, zorder=3)
    ax.set_xlim(25.5, 45.0)
    ax.set_ylim(35.3, 42.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
    ax.set_xlabel("Longitude (°)", fontsize=10)
    ax.set_ylabel("Latitude (°)", fontsize=10)
    ax.tick_params(labelsize=9)
    if note:
        ax.text(0.015, 0.035, note, transform=ax.transAxes, fontsize=9, va="bottom", zorder=6,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.8))
    if label:
        ax.text(0.015, 0.975, label, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", color="black")
    return im


# ── 3. weights ──────────────────────────────────────────────────────────────
o = np.argsort(w)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
y = np.arange(len(o))
clr = [DC[names[i]] for i in o]
a.hlines(y, 0, w[o] * 100, color=clr, linewidth=1.4, alpha=0.4)
a.scatter(w[o] * 100, y, color=clr, s=80, zorder=4)
for k, i in enumerate(o):
    a.text(w[i] * 100 + 0.5, k, f"{w[i] * 100:.1f}%", va="center", fontsize=11, color="#333")
a.set_yticks(y, [VAR[names[i]] for i in o], fontsize=11)
a.axvline(10, color="#888", linestyle="--", linewidth=1, alpha=0.6)
a.set_xlabel("Entropy Weight (%)", fontsize=12)
a.set_title("(a) Variable Weights by Entropy Method\n(dashed line = equal weight, 10%)", fontsize=12, fontweight="bold")
a.set_xlim(0, w.max() * 100 + 4)
a.grid(axis="x", alpha=0.25)
a.tick_params(left=False)
a.spines[["top", "right", "left"]].set_visible(False)
a.legend(handles=[mpatches.Patch(color=c, label=d) for d, c in DIM.items()], loc="lower right", fontsize=11)
phys = w[[v[0] == "S" for v in names]].sum() * 100
for k, (p, n) in enumerate(((phys, 100 - phys), (50, 50))):
    b.bar(k, p, color=DIM["Physical"], width=0.6, edgecolor="white")
    b.bar(k, n, bottom=p, color=DIM["Network"], width=0.6, edgecolor="white")
    for val, yy in ((p, p / 2), (n, p + n / 2)):
        b.text(k, yy, f"{val:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=11)
b.set_xticks([0, 1], ["Index", "Equal\nweights"], fontsize=10)
b.set_ylabel("Cumulative Weight (%)", fontsize=12)
b.set_ylim(0, 100)
b.set_title("(b) Dimension\nContribution", fontsize=12, fontweight="bold")
b.spines[["top", "right"]].set_visible(False)
b.tick_params(bottom=False)
fig.tight_layout()
save(fig, 3)

# ── 4. index and class maps ─────────────────────────────────────────────────
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
im = mapax(ax[0], LON, LAT, idx, "Forest Access Constraint Index", "YlOrRd", 0, 0.5,
           note=f"Mean index: {idx.mean():.3f}\nStd: {idx.std():.3f}", label="(a)")
fig.colorbar(im, ax=ax[0], orientation="horizontal", shrink=0.7, pad=0.14, label="Index score (maximum 0.63)", extend="max")
cm5 = matplotlib.colors.ListedColormap(plt.colormaps["YlOrRd"]([0.12, 0.32, 0.52, 0.72, 0.93]))
im = mapax(ax[1], LON, LAT, cls, "Constraint Class (national quintiles)", cm5, 0.5, 5.5, label="(b)")
cb = fig.colorbar(im, ax=ax[1], orientation="horizontal", shrink=0.7, pad=0.14, ticks=[1, 2, 3, 4, 5])
cb.ax.set_xticklabels(["Very Low", "Low", "Medium", "High", "Very High"])
save(fig, 4)

# ── 5. ecoregions ───────────────────────────────────────────────────────────
S = pd.DataFrame(R["ecoregions"])
fig, (am, ab) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2.4, 1]})
r, ext = raster(LON, LAT, idx)
cm = plt.colormaps["YlOrRd"].copy()
cm.set_bad("#e0e0e0")
im = am.imshow(r, cmap=cm, vmin=0, vmax=0.5, extent=ext, origin="upper", aspect="auto", interpolation="nearest",
               alpha=0.82)
fig.colorbar(im, ax=am, shrink=0.65, pad=0.01, label="Index score")
ep = eco[eco.ECO_NAME.isin(S.eco)]
ep.boundary.plot(ax=am, color="white", linewidth=2.0, alpha=0.5, zorder=3)
for n, c in PAL.items():
    ep[ep.ECO_NAME == n].boundary.plot(ax=am, color=[tuple(c)], linewidth=1.4, zorder=4)
for n, c in PAL.items():
    g = ep[ep.ECO_NAME == n]
    if len(g):
        parts = g.explode(index_parts=False)
        pt = parts.iloc[np.argmax(parts.area.values)].geometry.representative_point()
        dx, dy = {"Eastern Anatolian deciduous forests": (0.9, -0.45), "Central Anatolian steppe and woodlands": (-0.6, 0.1),
                  "Zagros Mountains forest steppe": (0, -0.3)}.get(n, (0, 0))
        am.text(min(max(pt.x + dx, 27.2), 43.2), min(max(pt.y + dy, 35.9), 42.0),
                f"{SHORT[n]}\n{S.set_index('eco').loc[n, 'mean']:.3f}", ha="center", va="center", fontsize=8.5,
                fontweight="bold", color="white", zorder=5,
                bbox=dict(facecolor=tuple(c), alpha=0.8, boxstyle="round,pad=0.2", edgecolor="none"))
am.set_xlim(25.5, 45.0)
am.set_ylim(35.3, 42.5)
am.set_xlabel("Longitude (°)", fontsize=12)
am.set_ylabel("Latitude (°)", fontsize=12)
am.set_title("(a) Access Constraint by RESOLVE Ecoregion", fontsize=14, fontweight="bold", loc="left")
P = S.sort_values("mean")
yy = np.arange(len(P))
sd = pd.Series(idx).groupby(grid["eco"] if "eco" in grid else gpd.sjoin(
    gpd.GeoDataFrame(geometry=gpd.points_from_xy(LON, LAT), crs="EPSG:4326"), eco[["ECO_NAME", "geometry"]],
    how="left", predicate="within").pipe(lambda j: j[~j.index.duplicated()]).ECO_NAME.values).std()
ab.barh(yy, P["mean"], color=[PAL[n] for n in P.eco], edgecolor="white", height=0.7)
ab.errorbar(P["mean"], yy, xerr=sd.reindex(P.eco).values, fmt="none", ecolor="#444", capsize=3, linewidth=0.8)
for i, (m, s_, v) in enumerate(zip(P["mean"], sd.reindex(P.eco).values, P.very_high)):
    ab.text(m + s_ + 0.008, i, f"{v:.0f}%", va="center", fontsize=10)
ab.set_yticks(yy, [SHORT[n] for n in P.eco], fontsize=11)
ab.set_xlabel("Mean index (±1σ)", fontsize=12)
ab.set_title("(b) Index by Ecoregion\n(% = Very High cells)", fontsize=13, fontweight="bold", loc="left")
ab.set_xlim(0, 0.6)
ab.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, 5)

# ── 6. evaluation with GDF fire records ─────────────────────────────────────
metric_crs = grid.crs
g = grid[["geometry"]].copy()
g["_i"] = np.arange(len(grid))
rt = gpd.read_file("data/fire_cache/ogm_response_time.gpkg", engine="pyogrio").to_crs(metric_crs)
jj = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
cell = jj.groupby("_i")["response_min"].agg(["median", "count"])
cell = cell[cell["count"] >= 2]
vi, tv = cell.index.values, cell["median"].values
fires = gpd.read_file("data/fire_cache/ogm_yangin_filtered.gpkg", engine="pyogrio").to_crs(metric_crs)
fj = gpd.sjoin(fires[["geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
has = np.zeros(len(grid), bool)
has[fj["_i"].unique()] = True

fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.55)
ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
x = np.arange(5)


def title(a, t):
    a.set_title(t, fontsize=10, fontweight="bold", pad=6)
    a.spines[["top", "right"]].set_visible(False)


def bars(a, v, colors, ylab, fmt, base=None):
    b_ = a.bar(x, v, color=colors, edgecolor="white", width=0.65, zorder=3)
    for bar, val in zip(b_, v):
        a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(v) * 0.03, f"{val:{fmt}}", ha="center",
               fontsize=8.5, fontweight="bold")
    if base is not None:
        a.axhline(base, color="#555", linestyle="--", linewidth=1.1, label=f"Avg ({base:{fmt}})")
        a.legend(fontsize=8)
    a.set_xticks(x, XL, fontsize=8.5)
    a.set_ylabel(ylab, fontsize=9)
    a.set_ylim(0, max(v) * 1.28)
    a.grid(axis="y", alpha=0.25)


med = R["response"]["medians"]
bars(ax[0], med, plt.colormaps["YlOrRd"](np.linspace(0.2, 0.9, 5)), "Median First Response Time (min)", ".1f")
title(ax[0], f"(a) Response Time by Constraint Class\nSpearman ρ = {R['response']['rho']:.3f}")
data = [tv[cls[vi] == k] for k in range(1, 6)]
bp = ax[1].boxplot(data, positions=x, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
for p_, c in zip(bp["boxes"], plt.colormaps["YlOrRd"](np.linspace(0.2, 0.9, 5))):
    p_.set_facecolor(c)
ax[1].set_xticks(x, [f"{l}\nn={len(d):,}" for l, d in zip(XL, data)], fontsize=8)
ax[1].set_ylabel("Cell median response time (min)", fontsize=9)
ax[1].grid(axis="y", alpha=0.25)
title(ax[1], "(b) Spread of Response Times\n(cells with at least two records)")
rates = [100 * has[cls == k].mean() for k in range(1, 6)]
bars(ax[2], rates, plt.colormaps["YlOrRd"](np.linspace(0.2, 0.9, 5)), "Cells with a fire record (%, 2015–2022)", ".1f",
     base=100 * has.mean())
title(ax[2], "(c) Fire Occurrence by Constraint Class")
fpr, tpr, _ = roc_curve(has, idx)
auc = roc_auc_score(has, idx)
ax[3].plot(fpr, tpr, color="#e74c3c", linewidth=2, label=f"All fires (AUC = {auc:.2f})")
ax[3].fill_between(fpr, tpr, alpha=0.07, color="#e74c3c")
ax[3].plot([0, 1], [0, 1], "k:", linewidth=1, alpha=0.5, label="Random (0.50)")
ax[3].set_xlim(0, 1)
ax[3].set_ylim(0, 1)
ax[3].set_xlabel("False Positive Rate", fontsize=9)
ax[3].set_ylabel("True Positive Rate", fontsize=9)
ax[3].legend(fontsize=8, loc="lower right")
title(ax[3], "(d) ROC Curve: Index vs. Fire Occurrence")
base = R["response"]["baselines"]
lab = {"Access constraint index": "Access constraint index", "Index without fire-facility distances": "Index without N4, N5",
       "Slope + distance to fire centre": "Slope + centre distance", "Distance to fire centre only": "Centre distance only"}
pos = np.arange(len(base))[::-1]
ax[4].barh(pos + 0.2, [r_["rho"] for r_ in base], 0.38, color="#e6550d", label="whole country")
ax[4].barh(pos - 0.2, [r_["within_block_rho"] for r_ in base], 0.38, color="#fdbe85", label="within 100 km blocks")
ax[4].set_yticks(pos, [lab.get(r_["model"], r_["model"]) for r_ in base], fontsize=8.5)
ax[4].set_xlabel("Spearman ρ with response time", fontsize=9)
ax[4].legend(fontsize=8, loc="lower right")
ax[4].grid(axis="x", alpha=0.25)
title(ax[4], "(e) Comparison with Simpler Measures")
yr = fires.groupby("yil").size()
yr.index = yr.index.astype(int)
yrt = rt.groupby("yil").response_min.median()
yrt.index = yrt.index.astype(int)
ax[5].bar(yr.index, yr.values, color="#3498db", alpha=0.75, width=0.55, label="Fire records", zorder=3)
for xx, v in yr.items():
    ax[5].text(xx, v + yr.max() * 0.015, f"{v:,}", ha="center", fontsize=7)
a2 = ax[5].twinx()
a2.plot(yrt.index, yrt.values, color="#e67e22", marker="o", linewidth=2, label="Median response time (min)", zorder=4)
a2.set_ylim(0, yrt.max() * 1.6)
a2.spines["top"].set_visible(False)
ax[5].set_xticks(yr.index, yr.index, fontsize=7.5, rotation=35)
ax[5].set_ylabel("Number of fire records", fontsize=9, color="#3498db")
a2.set_ylabel("Median response time (min)", fontsize=9, color="#e67e22")
h1, l1 = ax[5].get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
ax[5].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
ax[5].set_ylim(0, yr.max() * 1.25)
title(ax[5], "(f) Annual Fire Records (2015–2022)")
fig.suptitle("Evaluation of the Access Constraint Index with GDF Fire Records (2015–2022)", fontsize=12,
             fontweight="bold", y=0.99)
save(fig, 6)

# ── 7. sensitivity ──────────────────────────────────────────────────────────
ref = rankdata(idx)
ref = (ref - ref.mean()) / ref.std()


def rc(s):
    r_ = rankdata(s)
    return float(np.mean(ref * (r_ - r_.mean()) / r_.std()))


rng = np.random.default_rng(42)
mc = []
for _ in range(1000):
    wp = w * rng.uniform(0.7, 1.3, len(w))
    mc.append(rc(X @ (wp / wp.sum())))
mc = np.array(mc)
assert abs(mc.mean() - R["sensitivity"]["mc_mean"]) < 1e-9
loo = pd.Series(R["sensitivity"]["loo"])
fig = plt.figure(figsize=(14, 6), layout="constrained")
gs = fig.add_gridspec(1, 3, wspace=0.1)
a1, a2_, a3 = (fig.add_subplot(gs[i]) for i in range(3))
q5, q50 = np.percentile(mc, [5, 50])
a1.hist(mc, bins=40, color="#2196F3", alpha=0.75, edgecolor="white", linewidth=0.4)
a1.axvline(q50, color="#c0392b", linewidth=1.8, label=f"Median ρ = {q50:.3f}")
a1.axvline(q5, color="#c0392b", linewidth=1.2, linestyle="--", label=f"5th pct ρ = {q5:.3f}")
a1.text(0.03, 0.96, f"N = 1,000 runs\nPerturbation: ±30%\nMinimum ρ = {mc.min():.3f}", transform=a1.transAxes,
        fontsize=10, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
a1.set_xlabel("Spearman ρ (original vs. perturbed ranking)", fontsize=11)
a1.set_ylabel("Frequency", fontsize=11)
a1.set_title("(a) Monte Carlo Weight Perturbation", fontsize=11, fontweight="bold")
a1.legend(fontsize=9, loc="center left")
s = loo.sort_values()
p = np.arange(len(s))
a2_.barh(p, s.values * 100, color=[DC[v] for v in s.index], alpha=0.82, edgecolor="white", height=0.65)
for i, v in enumerate(s.values):
    a2_.text(v * 100 + 0.2, i, f"{v * 100:.2f}", va="center", fontsize=9, fontweight="bold")
a2_.set_yticks(p, [VAR[v] for v in s.index], fontsize=9.5)
a2_.set_xlim(0, s.max() * 118)
a2_.set_xlabel("Rank Correlation Drop (Δρ × 100)", fontsize=11)
a2_.set_title("(b) Variable Exclusion Sensitivity", fontsize=11, fontweight="bold")
a2_.legend(handles=PATCHES, fontsize=9, loc="lower right")
for v, wi in zip(names, w):
    a3.scatter(wi * 100, loo[v] * 100, color=DC[v], s=90, edgecolors="white", zorder=3)
    if loo[v] > 0.005:
        a3.annotate(v, (wi * 100, loo[v] * 100), xytext=(4, 3), textcoords="offset points", fontsize=10)
a3.set_xlabel("Original Weight (%)", fontsize=11)
a3.set_ylabel("Rank Correlation Drop (Δρ × 100)", fontsize=11)
a3.set_title("(c) Weight vs. Importance", fontsize=11, fontweight="bold")
a3.grid(alpha=0.25)
a3.legend(handles=PATCHES, fontsize=9)
for a_ in (a1, a2_, a3):
    a_.spines[["top", "right"]].set_visible(False)
fig.suptitle("Sensitivity Analysis of the Access Constraint Index (n = 352,349 forest-access cells)", fontsize=13,
             fontweight="bold")
save(fig, 7)

# ── 8. landslide co-occurrence ──────────────────────────────────────────────
slide = grid["landslide_risk"].values.astype(float) > 0
high = cls >= 4
cat = np.select([~high & ~slide, ~high & slide, high & ~slide, high & slide], [1, 2, 3, 4])
cols = ["#d0d0d0", "#3498db", "#f39c12", "#c0392b"]
labs = ["Lower constraint, no landslide", "Lower constraint + landslide", "High constraint, no landslide",
        "High constraint + landslide"]
fig, (a1, a2_) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
r, ext = raster(LON, LAT, cat)
a1.imshow(r, cmap=matplotlib.colors.ListedColormap(cols), vmin=0.5, vmax=4.5, extent=ext, origin="upper",
          aspect="auto", interpolation="nearest")
eco.boundary.plot(ax=a1, color="#888", linewidth=0.5, alpha=0.6)
a1.set_xlim(25.5, 45.0)
a1.set_ylim(35.3, 42.5)
a1.axis("off")
a1.legend(handles=[mpatches.Patch(color=cols[c - 1], label=f"{labs[c - 1]} (n={int((cat == c).sum()):,})")
                   for c in (4, 3, 2, 1)], fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
          frameon=False)
a1.set_title(f"(a) High Constraint (classes 4–5) and MTA Landslide Inventory\nCells with both = "
             f"{int((cat == 4).sum()):,} ({100 * (cat == 4).mean():.1f}%)", fontsize=12, fontweight="bold")
J = gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(LON, LAT), crs="EPSG:4326"), eco[["ECO_NAME", "geometry"]],
              how="left", predicate="within")
en = J[~J.index.duplicated()].ECO_NAME.values
T = pd.DataFrame({"e": en, "h": high, "b": high & slide}).groupby("e")[["h", "b"]].sum()
T = T[T.b > 0].sort_values("b", ascending=False).head(10)
xx = np.arange(len(T))
b_ = a2_.bar(xx, T.b, color="#c0392b", alpha=0.85, edgecolor="white", label="Cells with both")
for bar, v in zip(b_, T.b):
    a2_.text(bar.get_x() + bar.get_width() / 2, v + T.b.max() * 0.02, f"{int(v):,}", ha="center", fontsize=9,
             fontweight="bold")
a3 = a2_.twinx()
a3.plot(xx, 100 * T.b / T.h, color="#8e44ad", marker="o", linewidth=2, label="% of high-constraint cells with landslide")
a3.set_ylabel("% of high-constraint cells with landslide", fontsize=10, color="#8e44ad")
a3.tick_params(axis="y", labelcolor="#8e44ad")
a3.set_ylim(0)
a2_.set_xticks(xx, [SHORT[e] for e in T.index], fontsize=9, rotation=35, ha="right")
a2_.set_ylabel("Number of cells with both", fontsize=10)
a2_.set_title("(b) Co-occurrence by ecoregion", fontsize=12, fontweight="bold")
a2_.spines["top"].set_visible(False)
a3.spines["top"].set_visible(False)
h1, l1 = a2_.get_legend_handles_labels()
h2, l2 = a3.get_legend_handles_labels()
a2_.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
fig.tight_layout()
save(fig, 8)

# ── 9. snow cover across scenarios (four-panel, as the earlier scenario maps) ──
fig, ax = plt.subplots(2, 2, figsize=(12, 8), gridspec_kw={"hspace": 0.32, "wspace": 0.12})
panels = [("snow", "Observed, 2001–2023"), ("snow_s245_50", "SSP2-4.5, 2041–2060"),
          ("snow_s585_50", "SSP5-8.5, 2041–2060"), ("snow_s585_90", "SSP5-8.5, 2081–2100")]
for k, (a_, (c, t)) in enumerate(zip(ax.ravel(), panels)):
    v = C[c].values
    mapax(a_, C.lon.values, C.lat.values, v, t, "YlGnBu", 0, 180,
          note=f"Mean: {v.mean():.0f} days\nCells ≥90 days: {100 * (v >= 90).mean():.1f}%", label=f"({'abcd'[k]})")
fig.subplots_adjust(bottom=0.12)
cax = fig.add_axes([0.25, 0.035, 0.5, 0.018])
fig.colorbar(plt.cm.ScalarMappable(cmap="YlGnBu", norm=plt.Normalize(0, 180)), cax=cax, orientation="horizontal",
             label="Snow-covered days per year (maximum 246)", extend="max")
save(fig, 9)

# ── 10. scenario comparison ─────────────────────────────────────────────────
keys = ["snow"] + [f"snow_{s}" for s, _ in SC]
labels = ["Present"] + [l for _, l in SC]
colors = ["#08519c", "#4292c6", "#9ecae1", "#ef8a62", "#b2182b"]
fig = plt.figure(figsize=(15, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.6, 0.9], wspace=0.28)
a1, a2_, a3 = (fig.add_subplot(gs[i]) for i in range(3))
vp = a1.violinplot([C[k].values for k in keys], showextrema=False, widths=0.85)
for body, c in zip(vp["bodies"], colors):
    body.set_facecolor(c)
    body.set_alpha(0.75)
a1.scatter(np.arange(1, 6), [np.median(C[k]) for k in keys], color="white", s=30, zorder=3, edgecolor="black")
a1.axhline(90, color="#c0392b", linestyle="--", linewidth=1, label="90 days")
a1.set_xticks(np.arange(1, 6), labels, fontsize=8, rotation=40, ha="right")
a1.set_ylabel("Snow-covered days per year", fontsize=11)
a1.set_title("(a) Distribution by Scenario", fontsize=12, fontweight="bold")
a1.legend(fontsize=9)
a1.set_ylim(0)
d = C.snow_s245_50 - C.snow
im = mapax(a2_, C.lon.values, C.lat.values, d.values, "(b) Change: SSP2-4.5 2041–2060 minus present", "RdBu", -40, 40,
           note=f"Mean change: {d.mean():+.1f} days")
fig.colorbar(im, ax=a2_, orientation="horizontal", pad=0.14, shrink=0.8, label="Change in snow-covered days")
parts = [[100 * (C[k] < 30).mean(), 100 * ((C[k] >= 30) & (C[k] < 90)).mean(), 100 * (C[k] >= 90).mean()] for k in keys]
bottom = np.zeros(5)
for j, (lab_, c) in enumerate(zip(["< 30 days", "30–89 days", "≥ 90 days"], ["#deebf7", "#6baed6", "#08519c"])):
    v = np.array([p_[j] for p_ in parts])
    a3.bar(np.arange(5), v, bottom=bottom, color=c, label=lab_, edgecolor="white")
    for i in range(5):
        if v[i] >= 6:
            a3.text(i, bottom[i] + v[i] / 2, f"{v[i]:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold",
                    color="black" if j == 0 else "white")
    bottom += v
a3.set_xticks(np.arange(5), labels, fontsize=8, rotation=40, ha="right")
a3.set_ylabel("Forest-access cells (%)", fontsize=11)
a3.set_ylim(0, 100)
a3.set_title("(c) Snow-Duration Classes", fontsize=12, fontweight="bold")
a3.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False)
save(fig, 10)

# ── 11. ecoregion × scenario (heatmap + lines) ──────────────────────────────
pos_ = pd.Series(en, index=pd.MultiIndex.from_arrays([np.round(LON, 6), np.round(LAT, 6)]))
pos_ = pos_[~pos_.index.duplicated()]
ce = pos_.reindex(pd.MultiIndex.from_arrays([np.round(C.lon.values, 6), np.round(C.lat.values, 6)])).values
if pd.isna(ce).mean() > 0.01:
    ce = C.eco.values
T = C.assign(e=ce).groupby("e")[keys].mean()
F = C.assign(e=ce, **{k: 100 * (C[k] >= 90) for k in keys}).groupby("e")[keys].mean()
T = T.loc[[e for e in T.sort_values("snow", ascending=False).index if e in SHORT]]
F = F.loc[T.index]
fig, (a1, a2_) = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
im = a1.imshow(T.values, cmap="YlGnBu", aspect="auto")
for i in range(len(T)):
    for j in range(5):
        a1.text(j, i, f"{T.values[i, j]:.0f}\n{F.values[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                fontweight="bold", color="white" if T.values[i, j] > 0.45 * T.values.max() else "black")
a1.set_xticks(range(5), labels, fontsize=9)
a1.set_yticks(range(len(T)), [SHORT[e] for e in T.index], fontsize=10)
a1.set_title("(a) Snow Cover by Ecoregion × Scenario\n(mean days | % of cells ≥ 90 days)", fontsize=12,
             fontweight="bold", loc="left")
fig.colorbar(im, ax=a1, shrink=0.7, label="Mean snow-covered days")
for e in T.index:
    a2_.plot(range(5), T.loc[e].values, marker="o", color=PAL[e], linewidth=2, label=SHORT[e])
a2_.set_xticks(range(5), labels, fontsize=8.5)
a2_.set_ylabel("Mean snow-covered days", fontsize=11)
a2_.set_title("(b) Mean Snow Cover by Ecoregion and Scenario", fontsize=12, fontweight="bold")
a2_.grid(alpha=0.3)
a2_.legend(fontsize=8, loc="upper right", ncol=2)
a2_.set_ylim(0, T.values.max() * 1.35)
a2_.spines[["top", "right"]].set_visible(False)
save(fig, 11)

# ── 12. snow and summer climate by constraint class ─────────────────────────
cl = [R2["by_class"][str(k)] for k in range(1, 6)]
RNG = json.load(open("outputs/v2/robustness_r1.json", encoding="utf-8"))["class_model_range"]
fig, a = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"wspace": 0.28})
x1 = np.arange(1, 6)
for i, (suf, l, c) in enumerate((("", "Present", "#08519c"), ("_s245_50", "SSP2-4.5, 2041–60", "#6baed6"),
                                 ("_s585_90", "SSP5-8.5, 2081–2100", "#c6dbef"))):
    a[0].bar(x1 + (i - 1) * 0.27, [q[f"snow{suf}"] for q in cl], 0.27, label=l, color=c, edgecolor="white")
a[0].set_title("(a) Snow-covered days per year", fontsize=11, fontweight="bold")
for ax_, key, rk, t_, cc, lim in (
        (a[1], "dt", "dt", "(b) Warmest-month maximum (°C change)", ("#fd8d3c", "#a63603"), (0, 11.5)),
        (a[2], "dr_pct", "dr_pct", "(c) Warmest-quarter precipitation (% change)", ("#dfc27d", "#8c510a"), (-65, 0))):
    for i, (suf, l) in enumerate((("s245_50", "SSP2-4.5, 2041–60"), ("s585_90", "SSP5-8.5, 2081–2100"))):
        v = np.array([q[f"{key}_{suf}"] for q in cl])
        lo = np.array([RNG[suf][str(k)][rk][0] for k in range(1, 6)])
        hi_ = np.array([RNG[suf][str(k)][rk][1] for k in range(1, 6)])
        ax_.bar(x1 + (i - 0.5) * 0.4, v, 0.4, label=l, color=cc[i], edgecolor="white")
        ax_.errorbar(x1 + (i - 0.5) * 0.4, v, yerr=[np.maximum(v - lo, 0), np.maximum(hi_ - v, 0)], fmt="none",
                     ecolor="#222", capsize=3, linewidth=0.9)
    ax_.set_title(t_, fontsize=11, fontweight="bold")
    ax_.set_ylim(*lim)
for i, ax_ in enumerate(a):
    ax_.set_xticks(x1, XL, fontsize=8.5)
    ax_.legend(fontsize=8, loc="lower left" if i == 2 else "upper left")
    ax_.spines[["top", "right"]].set_visible(False)
    ax_.grid(axis="y", alpha=0.25)
    ax_.set_xlabel("Constraint class", fontsize=9)
save(fig, 12)
print("auc", round(auc, 3), "mc", round(float(mc.min()), 3))
