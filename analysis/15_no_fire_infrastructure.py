"""FACVI without the fire-infrastructure variables (N4, N5): association with response time."""
import importlib.util, logging, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr, rankdata

ROOT = Path.cwd()  # run from the repository root
spec = importlib.util.spec_from_file_location("m05", Path(__file__).with_name("05_entropy_rvi.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
logging.getLogger().setLevel(logging.WARNING)

grid = gpd.read_file(ROOT / "data" / "turkey_rvi_all_scenarios.gpkg", engine="pyogrio")
print("cells:", len(grid))
print("columns:", [c for c in grid.columns if not c.startswith(("C1_", "C2_", "C3_", "C4_", "RVI"))])
if grid["ndvi_mean"].max() > 10:
    grid["ndvi_mean"] /= 1e8

ranges = {}
for c in ["C1", "C2", "C3", "C4"]:
    a = np.abs(np.concatenate([grid[f"{c}_{s}"].values.astype(float) for s in m.SCENARIOS]))
    ranges[c] = (np.nanmin(a), np.nanmax(a))

captured = {}
original = m.entropy_weights
def capture(X, names):
    captured["X"], captured["names"] = X.copy(), list(names)
    return original(X, names)
m.entropy_weights = capture

rt = gpd.read_file(ROOT / "data" / "fire_cache" / "ogm_response_time.gpkg", engine="pyogrio").to_crs(grid.crs)
g = grid[["geometry"]].copy()
g["_i"] = np.arange(len(g))
j = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
cell = j.groupby("_i")["response_min"].agg(["median", "count"])
cell = cell[cell["count"] >= 2]
idx, y = cell.index.values, cell["median"].values
print("fires:", len(rt), "validation cells:", len(idx))

for sc in m.SCENARIOS:
    stored = grid[f"RVI_{sc}"].values
    m.compute_rvi(grid, sc, ranges)
    X, names = captured["X"], captured["names"]

    def run(keep, label):
        cols = [names.index(v) for v in keep]
        w, _ = original(X[:, cols], keep)
        score = np.clip(X[:, cols] @ w, 0, 1)
        cls = np.digitize(score, np.percentile(score, [20, 40, 60, 80])) + 1
        med = [np.median(y[cls[idx] == k]) if (cls[idx] == k).any() else np.nan for k in range(1, 6)]
        n = [int((cls[idx] == k).sum()) for k in range(1, 6)]
        rho = spearmanr(score[idx], y)
        net = sum(wi for wi, v in zip(w, keep) if v.startswith("N"))
        print(f"{label:28s} rho={rho.statistic:.4f} p={rho.pvalue:.1e} med_rt={med} n={n} "
              f"net_w={net:.3f} rank_corr_with_full={spearmanr(score, stored).statistic:.3f}")
        if label == "full":
            print("   reproduction max abs diff vs stored:", float(np.abs(score - stored).max()))
        if label == "without N4,N5":
            print("   weights:", {v: round(float(wi) * 100, 2) for v, wi in zip(keep, w)})
        return score

    print(f"\n=== {sc} ===")
    full = run(names, "full")
    run([v for v in names if v not in ("N4", "N5")], "without N4,N5")
    run([v for v in names if not v.startswith("N")], "without Network dimension")
    run(["N4", "N5"], "N4,N5 only")

    if sc == "ssp245_2050":
        R = rankdata
        Z = np.column_stack([np.ones(len(idx))] + [R(X[idx, names.index(v)]) for v in ("N4", "N5")])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        print("partial rank corr (FACVI, RT | N4,N5):", round(float(np.corrcoef(res(R(full[idx])), res(R(y)))[0, 1]), 4))
        for v in names:
            print(f"   {v} alone rho={spearmanr(X[idx, names.index(v)], y).statistic:+.3f}")
