"""
Share of forest fires reached more than 20 minutes after notification, by class of
the access-constraint index and by class of slope + distance to a fire centre.
All valid fire records inside the analysis domain are used (script 28).
Run from the repository root, after scripts 28 and 16.
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path.cwd()
LIMIT_MIN = 20
here = Path(__file__).with_name("16_access_index_v2.py")
src = here.read_text(encoding="utf-8")
ns = {"__file__": str(here), "__name__": "part1"}
# reuse script 16 up to the end of the index construction (same data, same weights)
exec(compile(src.split("# ── 2. spatial structure")[0], "16", "exec"), ns)
grid, idx_val, cls, captured = ns["grid"], ns["idx_val"], ns["cls"], ns["captured"]
col = {v: captured["X"][:, i] for i, v in enumerate(captured["names"])}

g = grid[["geometry"]].copy()
metric = grid.geometry.to_crs("EPSG:32636").centroid
g["block"] = (metric.x.values // 100000).astype(int) * 1000 + (metric.y.values // 100000).astype(int)
g["index_class"] = np.asarray(cls)
g["simple_class"] = pd.qcut(col["S1"] + col["N5"], 5, labels=False) + 1

rt = gpd.read_file(ROOT / "data" / "fire_cache" / "ogm_response_time.gpkg", engine="pyogrio").to_crs(grid.crs)
j = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
j["late"] = (j.response_min > LIMIT_MIN).astype(float)

R = {"limit_min": LIMIT_MIN, "fires": int(len(j))}
for k in ("index_class", "simple_class"):
    R[k] = {"fires": [int(v) for v in j.groupby(k).size()], "late_pct": [float(100 * v) for v in j.groupby(k).late.mean()],
            "late_fires_class5": int(j.late[j[k] == 5].sum())}

# classes 4-5 against 1-3 within 100 km blocks holding at least 20 fires of each
rng = np.random.default_rng(42)
a = j.assign(hard=j.index_class >= 4).groupby(["block", "hard"]).late.agg(["mean", "size"]).unstack()
a = a[(a[("size", False)] >= 20) & (a[("size", True)] >= 20)]
diff = 100 * (a[("mean", True)] - a[("mean", False)]).values
w = a["size"].min(axis=1).values
boot = [np.average(diff[s], weights=w[s]) for s in (rng.integers(0, len(a), len(a)) for _ in range(5000))]
R["within_blocks"] = {"blocks": int(len(a)), "positive": int((diff > 0).sum()), "points": float(np.average(diff, weights=w)),
                      "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}

# top class of the index against top class of slope + distance, resampling blocks
tab = np.array([[b.late[b.index_class == 5].sum(), (b.index_class == 5).sum(),
                 b.late[b.simple_class == 5].sum(), (b.simple_class == 5).sum()]
                for _, b in j.groupby("block")], float)


def gap(t):
    s = t.sum(axis=0)
    return 100 * (s[0] / s[1] - s[2] / s[3])


boot = [gap(tab[rng.integers(0, len(tab), len(tab))]) for _ in range(5000)]
R["class5_index_minus_simple"] = {"points": float(gap(tab)), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}
json.dump(R, open(ROOT / "outputs" / "v2" / "late_arrivals.json", "w"), indent=1)
print(json.dumps(R, indent=1))
