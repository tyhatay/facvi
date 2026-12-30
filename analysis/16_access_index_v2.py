"""
Version 2 of the analysis: a static access-constraint index (S1-S5, N1-N5) plus
separate climate projections (snow cover, summer heat and rain, winter rain).
Run from the repository root. Writes to outputs/v2/.
"""
import importlib.util
import json
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path.cwd()
DATA, OUT = ROOT / "data", ROOT / "outputs" / "v2"
OUT.mkdir(parents=True, exist_ok=True)
WC = DATA / "worldclim"
R = {}  # every number the manuscript quotes


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m05, m06 = load("m05", "05_entropy_rvi.py"), load("m06", "06_spatial_analysis.py")
logging.getLogger().setLevel(logging.WARNING)

grid = gpd.read_file(DATA / "turkey_rvi_all_scenarios.gpkg", engine="pyogrio")
if grid["ndvi_mean"].max() > 10:
    grid["ndvi_mean"] /= 1e8
N = len(grid)

# ── 1. static index ─────────────────────────────────────────────────────────
captured = {}
original = m05.entropy_weights


def capture(X, names):
    captured["X"], captured["names"] = X.copy(), list(names)
    return original(X, names)


m05.entropy_weights = capture
ranges = {}
for c in ["C1", "C2", "C3", "C4"]:
    a = np.abs(np.concatenate([grid[f"{c}_{s}"].values.astype(float) for s in m05.SCENARIOS]))
    ranges[c] = (np.nanmin(a), np.nanmax(a))
m05.compute_rvi(grid, "ssp245_2050", ranges)
static = [i for i, v in enumerate(captured["names"]) if v[0] != "C"]
names = [captured["names"][i] for i in static]
X = captured["X"][:, static]
w, wdf = original(X, names)
idx_val = np.clip(X @ w, 0, 1)
cls = np.digitize(idx_val, np.percentile(idx_val, [20, 40, 60, 80])) + 1
col = {v: X[:, i] for i, v in enumerate(names)}
wdf.to_csv(OUT / "weights.csv", index=False)
R["n_cells"] = N
R["weights_pct"] = {v: round(float(x) * 100, 2) for v, x in zip(names, w)}
R["index"] = {"mean": float(idx_val.mean()), "sd": float(idx_val.std()), "max": float(idx_val.max()),
              "quintiles": [float(x) for x in np.percentile(idx_val, [20, 40, 60, 80])]}
R["raw"] = {c: {"median": float(np.median(grid[c])), "p95": float(np.percentile(grid[c], 95)),
                "max": float(grid[c].max())} for c in ["slope_deg", "snow_days_mean", "road_density_m_km2",
                                                        "dist_yangin_kulesi_m", "dist_tke_m"] if c in grid}
R["cells_without_road_pct"] = float(100 * (grid["road_density_m_km2"] == 0).mean())
grid["RVI_static"], grid["CLASS_static"] = idx_val, cls
print("index done", R["index"]["mean"], R["weights_pct"], flush=True)

# ── 2. spatial structure ────────────────────────────────────────────────────
mor = m06.compute_global_moran(grid, "static")
R["moran"] = {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in mor.items()}
lisa = m06.compute_lisa(grid, "static")
lisa_col = [c for c in lisa.columns if "lisa" in c.lower() and "static" in c.lower()]
R["lisa_counts"] = {c: {str(k): int(v) for k, v in lisa[c].value_counts().items()} for c in lisa_col}
print("moran/lisa done", R["moran"], R["lisa_counts"], flush=True)

metric = grid.geometry.to_crs("EPSG:32636").centroid
ll = metric.to_crs("EPSG:4326")
lon, lat = ll.x.values, ll.y.values
block = (metric.x.values // 100000).astype(int) * 1000 + (metric.y.values // 100000).astype(int)

eco = gpd.read_file(DATA / "ecoregions_turkey.gpkg").to_crs("EPSG:4326")
ecol = "ECO_NAME" if "ECO_NAME" in eco.columns else [c for c in eco.columns if "eco" in c.lower()][0]
j = gpd.sjoin(gpd.GeoDataFrame(geometry=ll.values, crs="EPSG:4326"), eco[[ecol, "geometry"]], how="left",
              predicate="within")
grid["eco"] = j[~j.index.duplicated()][ecol].values
et = grid.groupby("eco").agg(n=("RVI_static", "size"), mean=("RVI_static", "mean"),
                             very_high=("CLASS_static", lambda s: 100 * (s == 5).mean()))
et = et[et.n >= 100].sort_values("mean", ascending=False)
et.to_csv(OUT / "ecoregions.csv")
R["ecoregions"] = et.round(4).reset_index().to_dict("records")

# ── 3. response time ────────────────────────────────────────────────────────
rt = gpd.read_file(DATA / "fire_cache" / "ogm_response_time.gpkg", engine="pyogrio").to_crs(grid.crs)
g = grid[["geometry"]].copy()
g["_i"] = np.arange(N)
jj = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
cell = jj.groupby("_i")["response_min"].agg(["median", "count"])
cell2 = cell[cell["count"] >= 2]
vi, y = cell2.index.values, cell2["median"].values
blocks = [np.where(block[vi] == b)[0] for b in np.unique(block[vi])]
rng = np.random.default_rng(42)
boot = [np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]) for _ in range(1000)]


def rho(s):
    return float(spearmanr(s[vi], y).statistic)


def within(s):
    vals = [(spearmanr(s[vi][b], y[b]).statistic, len(b)) for b in blocks if len(b) >= 30]
    v, n = np.array(vals).T
    return float(np.average(v, weights=n)), int((v > 0).sum()), len(v)


def ci(a, b=None):
    d = []
    for s in boot:
        r = spearmanr(a[vi][s], y[s]).statistic
        if b is not None:
            r -= spearmanr(b[vi][s], y[s]).statistic
        d.append(r)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


keep = [i for i, v in enumerate(names) if v not in ("N4", "N5")]
w_nf = original(X[:, keep], [names[i] for i in keep])[0]
cands = {"Access constraint index": idx_val,
         "Index without fire-facility distances": X[:, keep] @ w_nf,
         "Equal weights": X.mean(axis=1),
         "Slope + distance to fire centre": col["S1"] + col["N5"],
         "Slope only": col["S1"],
         "Distance to fire centre only": col["N5"],
         "Snow cover only": col["S5"]}
base_rows = []
for label, s in cands.items():
    wr, pos, nb = within(s)
    base_rows.append({"model": label, "rho": rho(s), "within_block_rho": wr, "blocks_positive": pos, "blocks": nb,
                      "diff_ci": None if label == "Access constraint index" else ci(idx_val, s)})
med = [float(np.median(y[cls[vi] == k])) for k in range(1, 6)]
R["response"] = {"n_records": int(len(rt)), "n_cells": int(len(vi)), "medians": med,
                 "class_n": [int((cls[vi] == k).sum()) for k in range(1, 6)], "rho": rho(idx_val),
                 "rho_ci": ci(idx_val), "baselines": base_rows,
                 "min1": float(spearmanr(idx_val[cell.index], cell["median"]).statistic),
                 "min5": float(spearmanr(idx_val[cell.index[cell['count'] >= 5]],
                                         cell["median"][cell['count'] >= 5]).statistic),
                 "n_min5": int((cell["count"] >= 5).sum())}
R["response"]["rank_corr_no_fire"] = float(spearmanr(cands["Index without fire-facility distances"], idx_val).statistic)
print("response done", R["response"]["rho"], med, flush=True)

# ── 4. sensitivity ──────────────────────────────────────────────────────────
ref_rank = rankdata(idx_val)
ref_rank = (ref_rank - ref_rank.mean()) / ref_rank.std()


def rank_corr(s):
    r = rankdata(s)
    return float(np.mean(ref_rank * (r - r.mean()) / r.std()))


rng = np.random.default_rng(42)
mc = []
for _ in range(1000):
    wp = w * rng.uniform(0.7, 1.3, len(w))
    mc.append(rank_corr(X @ (wp / wp.sum())))
mc = np.array(mc)
loo = {}
for i, v in enumerate(names):
    k = [q for q in range(len(names)) if q != i]
    loo[v] = 1 - rank_corr(X[:, k] @ (w[k] / w[k].sum()))
R["sensitivity"] = {"mc_mean": float(mc.mean()), "mc_min": float(mc.min()), "mc_p5": float(np.percentile(mc, 5)),
                    "loo": {k: float(v) for k, v in loo.items()}}
print("sensitivity done", R["sensitivity"]["mc_min"], flush=True)

# ── 5. landslide ────────────────────────────────────────────────────────────
slide = grid["landslide_risk"].values.astype(float) > 0
high = cls >= 4
a, b, c, d = (high & slide).sum(), (high & ~slide).sum(), (~high & slide).sum(), (~high & ~slide).sum()
aucs = []
for name, sub in grid.assign(s=slide).groupby("eco"):
    if sub.s.sum() >= 30 and (~sub.s).sum() >= 30:
        aucs.append((name, roc_auc_score(sub.s, sub.RVI_static), len(sub)))
R["landslide"] = {"cells": int(slide.sum()), "compound": int(a), "compound_pct": float(100 * a / N),
                  "odds_ratio": float((a * d) / (b * c)), "rate_high": float(100 * a / (a + b)),
                  "rate_other": float(100 * c / (c + d)), "auc": float(roc_auc_score(slide, idx_val)),
                  "auc_slope": float(roc_auc_score(slide, col["S1"])),
                  "eco_auc": [float(min(x[1] for x in aucs)), float(max(x[1] for x in aucs))],
                  "eco_below_half": int(sum(x[1] < 0.5 for x in aucs)), "eco_n": len(aucs)}

# ── 6. climate projections ──────────────────────────────────────────────────
F_PRESENT = (2012 - 1985) / (2050.5 - 1985)  # position of 2001-2023 between the baseline and 2041-2060
MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]
SCEN = [("SSP2-4.5 2050", "ssp245_50", "ssp245", "2041-2060"), ("SSP2-4.5 2100", "ssp245_90", "ssp245", "2081-2100"),
        ("SSP5-8.5 2050", "ssp585_50", "ssp585", "2041-2060"), ("SSP5-8.5 2100", "ssp585_90", "ssp585", "2081-2100")]
BIOS = (1, 5, 11, 13, 18, 19)
with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as src:
    T = src.transform
rows_, cols_ = (np.asarray(v) for v in rasterio.transform.rowcol(T, lon, lat))


def take(path, band):
    with rasterio.open(path) as src:
        assert src.transform.almost_equals(T), path
        a = src.read(band)[rows_, cols_].astype(float)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    a[np.abs(a) > 1e6] = np.nan
    return a


base = {b: take(WC / "baseline" / f"wc2.1_2.5m_bio{b}.tif", 1) for b in BIOS}
fut = {lab: {mod: {b: take(WC / f / f"wc2.1_2.5m_bioc_{mod}_{ssp}_{per}.tif", b) for b in BIOS} for mod in MODELS}
       for lab, f, ssp, per in SCEN}
near = {b: np.nanmean([fut["SSP2-4.5 2050"][mod][b] for mod in MODELS], axis=0) for b in BIOS}
present = {b: base[b] + F_PRESENT * (near[b] - base[b]) for b in BIOS}
snow = grid["snow_days_mean"].values.astype(float)
ok = np.all([np.isfinite(base[b]) & np.isfinite(present[b]) for b in BIOS], axis=0) & np.isfinite(snow)
print("climate cells", int(ok.sum()), flush=True)


def make():
    return HistGradientBoostingRegressor(monotonic_cst=[-1, -1, 1], max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=200, random_state=42)


def feats(d, mask):
    return np.column_stack([d[1][mask], d[11][mask], d[19][mask]])


out_snow, R["snow"] = {}, {"f_present": F_PRESENT, "n_cells": int(ok.sum())}
for tag, ref in (("corrected", present), ("uncorrected", base)):
    Xc, yc = feats(ref, ok), snow[ok]
    model = make().fit(Xc, yc)
    fitted = model.predict(Xc)
    res = {}
    for lab, *_ in SCEN:
        per = []
        for mod in MODELS:
            Xf = feats(fut[lab][mod], ok)
            Xf = np.where(np.isfinite(Xf), Xf, Xc)
            per.append(np.clip(yc + model.predict(Xf) - fitted, 0, 366))
        per = np.stack(per)
        mean = per.mean(axis=0)
        res[lab] = {"mean": float(mean.mean()), "gcm": [float(per.mean(axis=1).min()), float(per.mean(axis=1).max())],
                    "over90": int((mean >= 90).sum()), "over30": int((mean >= 30).sum()),
                    "highland_mean": float(mean[yc >= 90].mean())}
        if tag == "corrected":
            out_snow[lab] = mean
    R["snow"][tag] = res
R["snow"]["today"] = {"mean": float(snow[ok].mean()), "over90": int((snow[ok] >= 90).sum()),
                      "over30": int((snow[ok] >= 30).sum()), "highland_mean": float(snow[ok][snow[ok] >= 90].mean())}
Xc, yc = feats(present, ok), snow[ok]
pred = np.zeros_like(yc)
for tr, te in GroupKFold(10).split(Xc, yc, block[ok]):
    pred[te] = make().fit(Xc[tr], yc[tr]).predict(Xc[te])
R["snow"]["cv"] = {"r2": float(1 - np.sum((yc - pred) ** 2) / np.sum((yc - yc.mean()) ** 2)),
                   "mae": float(np.mean(np.abs(yc - pred)))}
west = lon[ok] < 35
for lab, tr in (("train_west", west), ("train_east", ~west)):
    p = make().fit(Xc[tr], yc[tr]).predict(Xc[~tr])
    R["snow"][lab] = {"r2": float(1 - np.sum((yc[~tr] - p) ** 2) / np.sum((yc[~tr] - yc[~tr].mean()) ** 2)),
                      "mae": float(np.mean(np.abs(yc[~tr] - p))), "bias": float(np.mean(p - yc[~tr]))}
print("snow done", R["snow"]["cv"], R["snow"]["today"], R["snow"]["corrected"], flush=True)

groups = {"highland": ok & (snow >= 90), "slow_access": ok & (cls >= 4), "steep": ok & (grid["slope_deg"].values >= 15),
          "all": ok}
R["climate_change"] = {}
for gname, mask in groups.items():
    r = {"cells": int(mask.sum()), "present": {str(b): float(np.nanmean(present[b][mask])) for b in BIOS}}
    for lab, *_ in SCEN:
        r[lab] = {}
        for b in (5, 13, 18, 19):
            per = []
            for mod in MODELS:
                delta = np.nanmean(fut[lab][mod][b][mask] - present[b][mask])
                per.append(delta if b == 5 else 100 * delta / np.nanmean(present[b][mask]))
            r[lab][str(b)] = [float(np.mean(per)), float(min(per)), float(max(per))]
    R["climate_change"][gname] = r
json.dump(R, open(OUT / "results.json", "w"), indent=1, default=float)

# ── 7. figures ──────────────────────────────────────────────────────────────
plt.rcParams.update({"font.size": 10})
LABEL = {"S1": "Slope", "S2": "Wetness index", "S3": "Soil erodibility", "S4": "Vegetation (inv.)",
         "S5": "Snow-cover days", "N1": "Road density (inv.)", "N2": "Road surface (inv.)",
         "N3": "Drainage proximity", "N4": "Watchtower distance", "N5": "Fire-centre distance"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=250, bbox_inches="tight")
    plt.close(fig)


def mapax(ax, v, title, cmap, vmin, vmax, mask=None):
    m = np.ones(N, bool) if mask is None else mask
    s = ax.scatter(lon[m], lat[m], c=v, s=0.12, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0, rasterized=True)
    ax.set_title(title)
    ax.set_aspect(1.28)
    ax.set_xticks([])
    ax.set_yticks([])
    return s


order = np.argsort(w)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh([f"{names[i]} {LABEL[names[i]]}" for i in order], w[order] * 100,
        color=["#8c6d31" if names[i][0] == "S" else "#3182bd" for i in order])
ax.set_xlabel("Weight (%)  —  brown: physical, blue: network")
save(fig, "Figure 3.png")

fig, ax = plt.subplots(2, 1, figsize=(9, 8.6), constrained_layout=True)
s = mapax(ax[0], idx_val, "(a) Access-constraint index", "YlOrRd", 0, float(np.percentile(idx_val, 99.5)))
fig.colorbar(s, ax=ax[0], shrink=0.7)
s = mapax(ax[1], cls, "(b) Quintile class (1 = lowest, 5 = highest)", plt.get_cmap("YlOrRd", 5), 0.5, 5.5)
fig.colorbar(s, ax=ax[1], shrink=0.7, ticks=[1, 2, 3, 4, 5])
save(fig, "Figure 4.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
e = et.iloc[::-1]
short = [n.replace(" forests", "").replace(" and mixed", "") for n in e.index]
ax[0].barh(short, e["mean"], color="#d95f0e")
ax[0].set_title("(a) Mean index")
ax[1].barh(short, e["very_high"], color="#993404")
ax[1].set_title("(b) Cells in the highest class (%)")
fig.tight_layout()
save(fig, "Figure 5.png")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
labs = ["1\nlowest", "2", "3", "4", "5\nhighest"]
ax[0].bar(labs, med, color=[plt.get_cmap("YlOrRd")(x) for x in (0.25, 0.4, 0.55, 0.7, 0.9)])
for i, (v, n) in enumerate(zip(med, R["response"]["class_n"])):
    ax[0].text(i, v + 0.3, f"{v:g} min\nn={n:,}", ha="center", fontsize=8)
ax[0].set_ylim(0, max(med) * 1.25)
ax[0].set_ylabel("Median first-response time (min)")
ax[0].set_xlabel("Index class")
ax[0].set_title("(a) Response time by class")
pos = np.arange(len(base_rows))[::-1]
ax[1].barh(pos + 0.2, [r["rho"] for r in base_rows], 0.38, label="whole country", color="#3182bd")
ax[1].barh(pos - 0.2, [r["within_block_rho"] for r in base_rows], 0.38, label="within 100 km blocks", color="#9ecae1")
ax[1].set_yticks(pos, [r["model"] for r in base_rows])
ax[1].set_xlabel("Spearman ρ with response time")
ax[1].set_title("(b) Comparison with simpler measures")
ax[1].legend(loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "Figure 6.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(mc, bins=40, color="#3182bd")
ax[0].set_xlabel("Spearman ρ with the unperturbed index")
ax[0].set_ylabel("Runs")
ax[0].set_title("(a) 1,000 weight perturbations (±30%)")
o = sorted(loo, key=loo.get)
ax[1].barh([f"{v} {LABEL[v]}" for v in o], [loo[v] for v in o], color="#756bb1")
ax[1].set_title("(b) Leave-one-out influence (1 − ρ)")
fig.tight_layout()
save(fig, "Figure 7.png")

fig, ax = plt.subplots(2, 2, figsize=(12, 7.2), constrained_layout=True)
today = snow[ok]
s = mapax(ax[0, 0], today, "(a) Observed, 2001–2023", "Blues", 0, 180, ok)
mapax(ax[0, 1], out_snow["SSP2-4.5 2050"], "(b) SSP2-4.5, 2041–2060", "Blues", 0, 180, ok)
mapax(ax[1, 0], out_snow["SSP5-8.5 2100"], "(c) SSP5-8.5, 2081–2100", "Blues", 0, 180, ok)
s2 = mapax(ax[1, 1], out_snow["SSP2-4.5 2050"] - today, "(d) Change, (b) minus (a)", "RdBu", -60, 60, ok)
fig.colorbar(s, ax=[ax[0, 0], ax[0, 1], ax[1, 0]], shrink=0.5, label="Snow-covered days per year",
             orientation="horizontal", pad=0.02)
fig.colorbar(s2, ax=ax[1, 1], shrink=0.6, label="Days", orientation="horizontal", pad=0.02)
save(fig, "Figure 8.png")

h = R["climate_change"]["highland"]
labels = [s_[0] for s_ in SCEN]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
tod = R["snow"]["today"]["over90"]
vals = [tod] + [R["snow"]["corrected"][l]["over90"] for l in labels]
ax[0].bar(["Today"] + [l.replace(" ", "\n") for l in labels], np.array(vals) / 1000, color="#3182bd")
ax[0].set_title("(a) Cells with ≥90 snow days (thousand)")
for a_, b_, title, color in ((ax[1], "5", "(b) Warmest-month maximum (°C change)", "#e6550d"),
                             (ax[2], "18", "(c) Warmest-quarter precipitation (% change)", "#8c6d31")):
    v = np.array([h[l][b_] for l in labels])
    a_.bar([l.replace(" ", "\n") for l in labels], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
           capsize=4, color=color)
    a_.set_title(title)
    a_.axhline(0, color="black", linewidth=0.8)
for a_ in ax:
    a_.tick_params(axis="x", labelsize=8)
fig.tight_layout()
save(fig, "Figure 9.png")

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.scatter(lon, lat, s=0.1, c="#d9d9d9", rasterized=True)
for mask, color, label in ((high & ~slide, "#fdae6b", "High access constraint"),
                           (slide & ~high, "#6baed6", "Mapped landslide"),
                           (high & slide, "#a50f15", "Both")):
    ax.scatter(lon[mask], lat[mask], s=0.15, c=color, label=label, rasterized=True)
ax.set_aspect(1.28)
ax.set_xticks([])
ax.set_yticks([])
ax.legend(markerscale=8, loc="lower left", fontsize=8)
save(fig, "Figure S1.png")
print("ALL DONE", flush=True)
