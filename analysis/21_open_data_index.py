"""Open-data version of the access index, estimated in Turkiye and applied unchanged to Portugal.
See criteria_open_data_trial.txt. Run from the project root."""
import glob
import importlib.util
import json
import logging
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

OUT = Path("outputs/open_access")
PT = Path("data/portugal_inputs")
OUT.mkdir(parents=True, exist_ok=True)

# fire stations mapped in OpenStreetMap (points and building outlines)
for tag, pbf in (("TR", Path("data/turkey-latest.osm.pbf")), ("PT", PT / "osm" / "portugal-latest.osm.pbf")):
    f = OUT / f"fire_{tag}.gpkg"
    if not f.exists():
        subprocess.run(["ogr2ogr", "-f", "GPKG", str(f), str(pbf), "points", "-where",
                        """other_tags LIKE '%"amenity"=>"fire_station"%'""", "-nln", "points"], check=True)
        subprocess.run(["ogr2ogr", "-f", "GPKG", str(f), str(pbf), "multipolygons", "-where",
                        "amenity='fire_station'", "-nln", "polys", "-update", "-append"], check=True)

# cell definition, snow days and the country outline are those of the other-countries script
SHARED = Path(__file__).with_name("20_exposure_other_countries.py")
ns = {"__file__": str(SHARED)}
exec(SHARED.read_text(encoding="utf-8").split("def take(")[0], ns)
spec = importlib.util.spec_from_file_location("m05", Path(__file__).with_name("05_entropy_rvi.py"))
m05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m05)
logging.getLogger().setLevel(logging.WARNING)

# entropy_weights() only knows the codes N1-N5; the fire station distance takes the slot N4
VARS = ["S1", "S2", "S3", "S5", "N1", "N2", "N3", "N4"]
INVERT = {"N1", "N2", "N3"}


def stations(tag, crs):
    pts = gpd.read_file(OUT / f"fire_{tag}.gpkg", layer="points").geometry
    pol = gpd.read_file(OUT / f"fire_{tag}.gpkg", layer="polys").geometry
    a = pts.to_crs(crs)
    b = pol.to_crs(crs).centroid
    return np.column_stack([np.r_[a.x.values, b.x.values], np.r_[a.y.values, b.y.values]])


# ── Turkiye: variables already on the grid, plus station distance ───────────
def turkey():
    g = gpd.read_file("data/turkey_rvi_all_scenarios.gpkg", engine="pyogrio")
    c = g.geometry.to_crs(32636).centroid
    d, _ = cKDTree(stations("TR", 32636)).query(np.column_stack([c.x, c.y]))
    V = {"S1": g.slope_deg, "S2": g.twi, "S3": g.k_factor, "S5": g.snow_days_mean, "N1": g.road_density_m_km2,
         "N2": g.surface_quality, "N3": g.dist_stream_m, "N4": d}
    V = {k: np.asarray(v, float) for k, v in V.items()}
    block = (c.x.values // 100000).astype(int) * 1000 + (c.y.values // 100000).astype(int)
    rt = gpd.read_file("data/fire_cache/ogm_response_time.gpkg", engine="pyogrio").to_crs(g.crs)
    cells = g[["geometry"]].copy()
    cells["_i"] = np.arange(len(g))
    j = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), cells, predicate="within")
    cell = j.groupby("_i")["response_min"].agg(["median", "count"])
    return V, block, cell


# ── Portugal: every variable built from open data ───────────────────────────
def portugal():
    world = ns["world"]
    poly = world[world.ADMIN == "Portugal"].geometry.union_all().intersection(shapely.box(-10, 36.8, -6, 42.3))
    files = sorted(glob.glob(str(PT / "worldcover" / "*.tif")))
    lon, lat, x, y = ns["forest_cells"](poly, files, -12.0, 45.0, 2 * 333, 3 * 333)
    n = len(x)
    left, top = x.min() - 500, y.max() + 500
    tr = from_origin(left, top, 1000, 1000)
    col, row = ((x - left) // 1000).astype(int), ((top - y) // 1000).astype(int)
    shape = (row.max() + 1, col.max() + 1)

    def to_cells(path, resampling=Resampling.average):
        out = np.full(shape, np.nan, np.float32)
        with rasterio.open(path) as s:
            reproject(rasterio.band(s, 1), out, dst_transform=tr, dst_crs="EPSG:3035", dst_nodata=np.nan,
                      resampling=resampling)
        return out[row, col].astype(float)

    def run(*cmd):
        subprocess.run([str(c) for c in cmd], check=True, capture_output=True)

    # terrain: slope from 30 m elevation, wetness index from 250 m as for Turkiye
    vrt, d30, sl, d250, twi_f = (OUT / f for f in ("pt_dem.vrt", "pt_dem30.tif", "pt_slope30.tif",
                                                   "pt_dem250.tif", "pt_twi250.tif"))
    if not sl.exists():
        run("gdalbuildvrt", "-overwrite", vrt, *glob.glob(str(PT / "dem" / "*.tif")))
        run("gdalwarp", "-overwrite", "-t_srs", "EPSG:32629", "-tr", 30, 30, "-r", "bilinear", "-dstnodata", -9999,
            "-co", "COMPRESS=LZW", vrt, d30)
        run("gdaldem", "slope", d30, sl, "-co", "COMPRESS=LZW")
    if not twi_f.exists():
        from pysheds.grid import Grid
        run("gdalwarp", "-overwrite", "-t_srs", "EPSG:32629", "-tr", 250, 250, "-r", "bilinear", "-dstnodata", -9999,
            vrt, d250)
        g = Grid.from_raster(str(d250))
        dem = g.read_raster(str(d250))
        flooded = g.fill_depressions(g.fill_pits(dem))
        fdir = g.flowdir(flooded)
        acc = np.asarray(g.accumulation(fdir), float)
        slp = np.asarray(g.cell_slopes(flooded, fdir), float)
        twi = np.log(acc * 250.0 / np.where(slp < 0.001, 0.001, slp))
        with rasterio.open(d250) as s:
            prof = s.profile | {"dtype": "float32", "nodata": -9999.0}
            sea = s.read(1) == -9999
        with rasterio.open(twi_f, "w", **prof) as dst:
            dst.write(np.where(np.isfinite(twi) & (acc > 0) & ~sea, twi, -9999).astype("float32"), 1)
    print("terrain done", flush=True)

    # soil erodibility (EPIC), 0-30 cm from three depth layers
    def prop(name, scale):
        layers = [to_cells(PT / "soil" / f"{name}_{d}.tif") * w for d, w in
                  (("0-5cm", 5 / 30), ("5-15cm", 10 / 30), ("15-30cm", 15 / 30))]
        return np.sum(layers, axis=0) * scale

    clay, silt, sand, soc = prop("clay", 0.1), prop("silt", 0.1), prop("sand", 0.1), prop("soc", 0.01)
    sn1 = 1 - sand / 100
    k = ((0.2 + 0.3 * np.exp(-0.0256 * sand * (1 - silt / 100)))
         * (silt / np.maximum(clay + silt, 0.001)) ** 0.3
         * (1 - 0.25 * soc / (soc + np.exp(3.72 - 2.95 * soc)))
         * (1 - 0.7 * sn1 / (sn1 + np.exp(-5.51 + 22.9 * sn1))))
    k = np.clip(k, 0.01, 0.65)

    # roads
    rf = OUT / "pt_roads.gpkg"
    if not rf.exists():
        run("ogr2ogr", "-f", "GPKG", rf, PT / "osm" / "portugal-latest.osm.pbf", "-oo",
            f"CONFIG_FILE={Path('data/osmconf.ini').resolve()}", "-where",
            "highway IN ('track', 'unclassified', 'tertiary')", "lines", "--config", "OSM_MAX_TMPFILE_SIZE", 2000,
            "--config", "OSM_USE_CUSTOM_INDEXING", "NO")
    roads = gpd.read_file(rf, engine="pyogrio").to_crs(3035)
    roads = roads[roads.length >= 10]
    score = roads["surface"].str.lower().str.strip().map(
        {"asphalt": 1.0, "concrete": 0.9, "paved": 0.9, "compacted": 0.6, "gravel": 0.5, "fine_gravel": 0.5,
         "pebblestone": 0.4, "ground": 0.2, "dirt": 0.2, "mud": 0.1, "grass": 0.1, "unpaved": 0.2}).fillna(0.2).values
    boxes = shapely.box(x - 500, y - 500, x + 500, y + 500)
    geoms = roads.geometry.values
    ri, ci = shapely.STRtree(boxes).query(np.asarray(geoms), predicate="intersects")
    length = shapely.length(shapely.intersection(np.asarray(geoms)[ri], boxes[ci]))
    dens = np.bincount(ci, weights=length, minlength=n)
    surf = np.divide(np.bincount(ci, weights=length * score[ri], minlength=n), dens, out=np.zeros(n), where=dens > 0)
    print("roads done", len(roads), "segments; cells without road %.1f%%" % (100 * (dens == 0).mean()), flush=True)

    # drainage distance
    shp = glob.glob("data/rasters/hydrosheds/HydroRIVERS_v10_eu_shp/**/*.shp", recursive=True)[0]
    riv = gpd.read_file(shp, bbox=(-10.5, 36.0, -5.5, 43.0), engine="pyogrio").to_crs(3035)
    cells_pt = shapely.points(x, y)
    _, dist = shapely.STRtree(riv.geometry.values).query_nearest(cells_pt, return_distance=True, all_matches=False)

    d_st, _ = cKDTree(stations("PT", 3035)).query(np.column_stack([x, y]))
    snow, _ = ns["snow_days"](lon, lat)
    V = {"S1": to_cells(sl), "S2": to_cells(twi_f), "S3": k, "S5": snow, "N1": dens, "N2": surf, "N3": dist, "N4": d_st}
    block = (x // 100000).astype(int) * 1000 + (y // 100000).astype(int)

    # fire records
    f = pd.read_csv("data/portugal_sgif/FOGOS.csv",
                    usecols=["Ano", "Tipo", "Tempo1Intervencao", "Lat_4326", "Lon_4326"], low_memory=False)
    f = f[f.Ano.between(2015, 2022) & (f.Tipo == "Florestal")]
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce")
    f = pd.DataFrame({"lat": num(f.Lat_4326), "lon": num(f.Lon_4326), "resp": num(f.Tempo1Intervencao)}).dropna()
    f = f[f.resp.between(1, 480)]
    fx, fy = Transformer.from_crs(4326, 3035, always_xy=True).transform(f.lon.values, f.lat.values)
    lookup = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([col, row]))
    key = pd.MultiIndex.from_arrays([((fx - left) // 1000).astype(int), ((top - fy) // 1000).astype(int)])
    f["_i"] = lookup.reindex(key).values
    cell = f.dropna(subset=["_i"]).astype({"_i": int}).groupby("_i")["resp"].agg(["median", "count"])
    return V, block, cell


def matrix(V, limits):
    cols = []
    for v in VARS:
        lo, hi = limits[v]
        a = np.clip((V[v] - lo) / (hi - lo), 0, 1)
        a = 1 - a if v in INVERT else a
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
        cols.append(a + 1e-8)
    return np.column_stack(cols)


def evaluate(label, X, w, block, cell):
    idx = X @ w
    cls = np.digitize(idx, np.percentile(idx, [20, 40, 60, 80])) + 1
    c2 = cell[cell["count"] >= 2]
    vi, y = c2.index.values.astype(int), c2["median"].values
    blocks = [np.where(block[vi] == b)[0] for b in np.unique(block[vi])]
    rng = np.random.default_rng(42)
    boot = [np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]) for _ in range(1000)]
    col = {v: X[:, i] for i, v in enumerate(VARS)}
    cands = {"index": idx, "slope only": col["S1"], "station distance only": col["N4"],
             "slope + station distance": col["S1"] + col["N4"], "equal weights": X.mean(axis=1)}
    out = {"cells": len(idx), "validation_cells": int(len(vi)),
           "medians": [float(np.median(y[cls[vi] == k])) if (cls[vi] == k).any() else None for k in range(1, 6)],
           "class_n": [int((cls[vi] == k).sum()) for k in range(1, 6)]}
    for name, s in cands.items():
        inner = [(spearmanr(s[vi][b], y[b]).statistic, len(b)) for b in blocks if len(b) >= 30]
        v, m = np.array(inner).T
        r = {"rho": float(spearmanr(s[vi], y).statistic), "within_block": float(np.average(v, weights=m))}
        if name == "index":
            d = [spearmanr(s[vi][k], y[k]).statistic for k in boot]
        else:
            d = [spearmanr(idx[vi][k], y[k]).statistic - spearmanr(s[vi][k], y[k]).statistic for k in boot]
        r["ci" if name == "index" else "index_minus_this_ci"] = [float(np.percentile(d, 2.5)),
                                                                float(np.percentile(d, 97.5))]
        out[name] = r
    print(label, json.dumps(out), flush=True)
    return out


R = {}
Vt, bt, ct = turkey()
lim_t = {v: (float(np.nanmin(Vt[v])), float(np.nanmax(Vt[v]))) for v in VARS}
Xt = matrix(Vt, lim_t)
w_t = m05.entropy_weights(Xt, VARS)[0]
R["weights_turkiye"] = {v: round(float(a) * 100, 2) for v, a in zip(VARS, w_t)}
print("weights", R["weights_turkiye"], flush=True)
R["turkiye"] = evaluate("TURKIYE", Xt, w_t, bt, ct)

Vp, bp, cp = portugal()
np.savez_compressed(OUT / "portugal_variables.npz", **Vp, block=bp)
cp.to_csv(OUT / "portugal_response_cells.csv")
R["portugal_raw"] = {v: [float(np.nanmedian(Vp[v])), float(np.nanmedian(Vt[v]))] for v in VARS}
print("medians [Portugal, Turkiye]", R["portugal_raw"], flush=True)
R["portugal_transfer"] = evaluate("PORTUGAL, Turkish weights", matrix(Vp, lim_t), w_t, bp, cp)
lim_p = {v: (float(np.nanmin(Vp[v])), float(np.nanmax(Vp[v]))) for v in VARS}
Xp = matrix(Vp, lim_p)
w_p = m05.entropy_weights(Xp, VARS)[0]
R["weights_portugal"] = {v: round(float(a) * 100, 2) for v, a in zip(VARS, w_p)}
R["portugal_own"] = evaluate("PORTUGAL, own weights", Xp, w_p, bp, cp)
json.dump(R, open(OUT / "results.json", "w"), indent=1)
