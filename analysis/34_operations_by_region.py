"""
Where would the softer shoulder months matter? Forest cells with at least 90 snow-covered days today, by ecoregion,
with the change in soft time (March-April, September, November). Descriptive breakdown of analysis/31_soft_season.py.
Run from the repository root:  python -I -X utf8 analysis/34_operations_by_region.py
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.argv = ["31_soft_season.py", "project"]
src = (ROOT / "analysis/31_soft_season.py").read_text(encoding="utf-8")
exec(src.split('if STAGE == "validate":')[0])          # grid, observed snow and climate, model definition


def read_future(var, model):
    with rasterio.open((FUT_TX if var == "tmax" else FUT) / f"wc2.1_2.5m_{var}_{model}_ssp245_2041-2060.tif") as s:
        assert s.count == 12 and s.transform.almost_equals(T), (var, model)
        win = rasterio.windows.Window(int(z["col_off"]), int(z["row_off"]), z["tmin"].shape[3], z["tmin"].shape[2])
        a = s.read(window=win).astype("float32")
    return a[:, wr, wc_][:, ok]


eco = gpd.read_file(ROOT / "data" / "ecoregions_turkey.gpkg").to_crs("EPSG:4326")
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon[ok], lat[ok]), crs="EPSG:4326")
j = gpd.sjoin(pts, eco[["ECO_NAME", "geometry"]], how="left", predicate="within")
name = j[~j.index.duplicated()]["ECO_NAME"].values

sel = forest[ok] & (grid["snow_days_mean"].values[ok] >= 90)
s_now, tn_now, tx_now, pr_now = S[:, sel], TN[:, sel], TX[:, sel], PR[:, sel]
model = make().fit(X, y)
fitted = model.predict(feats(tn_now, pr_now))


def soft(s, tmin, tmax, prec):
    return (1 - s) * ((tmin >= 0) & (prec >= 2 * ((tmin + tmax) / 2)))


base = soft(s_now, tn_now, tx_now, pr_now)
delta = {}
for gcm in MODELS:
    tn, tx, pr = (read_future(v, gcm)[:, sel] for v in ("tmin", "tmax", "prec"))
    sf = np.clip(s_now + (model.predict(feats(tn, pr)) - fitted).reshape(s_now.shape), 0, 1)
    delta[gcm] = (soft(sf, tn, tx, pr) - base) * DAYS[:, None]          # (12, cells), days

eco_sel = name[sel]
groups_ = {e: eco_sel == e for e in pd.Series(eco_sel).dropna().unique()}
groups_["All"] = np.ones(int(sel.sum()), bool)
out = {}
for e, m in groups_.items():
    ma = [float((d[2] + d[3])[m].mean()) for d in delta.values()]
    nov = [float(d[10][m].mean()) for d in delta.values()]
    sep = [float(d[8][m].mean()) for d in delta.values()]
    out[e] = {"km2": int(m.sum()), "mar_apr": [round(float(np.mean(ma)), 1), round(min(ma), 1), round(max(ma), 1)],
              "nov": [round(float(np.mean(nov)), 1), round(min(nov), 1), round(max(nov), 1)],
              "sep": [round(float(np.mean(sep)), 1), round(min(sep), 1), round(max(sep), 1)]}
out = dict(sorted(out.items(), key=lambda kv: -kv[1]["km2"]))
(ROOT / "outputs" / "checks").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs" / "checks" / "operations_by_region.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for e, v in out.items():
    print(f"{e[:55]:55s} {v['km2']:6d}  MarApr {v['mar_apr']}  Nov {v['nov']}  Sep {v['sep']}")
