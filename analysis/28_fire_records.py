"""
Fire records used for evaluation: forest fires only, duplicate entries removed,
burned area recorded. Writes the two cache files read by the later scripts.

The geodatabase YANGIN.gdb is read from the folder in FACVI_OGM_DIR (default data/ogm).
Run from the repository root.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pyogrio

GDB = os.path.join(os.environ.get("FACVI_OGM_DIR", "data/ogm"), "YANGIN.gdb")
CACHE, OUT = Path("data/fire_cache"), Path("outputs/v2")
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
FOREST = "0"          # record type of forest fires (field YANGIN_TURU)
RT_MIN, RT_MAX = 1, 480

d = pyogrio.read_dataframe(GDB, layer="Yangin2022", columns=[
    "YANGIN_BASLAMA_TARIHI", "YANGIN_BASLAMA_SAATI", "YANGIN_TURU", "TOPLAM_YANAN_ALAN",
    "ILK_MUDAHALE_SURESI", "ID"])
d["yil"] = pd.to_datetime(d.YANGIN_BASLAMA_TARIHI, errors="coerce", utc=True).dt.year
d = d[d.yil.between(2015, 2022) & d.geometry.notna()].copy()
d["yil"] = d.yil.astype(int)
d["response_min"] = pd.to_numeric(d.ILK_MUDAHALE_SURESI, errors="coerce")
n = {"all_records": len(d)}

f = d[d.YANGIN_TURU == FOREST].copy()
n["other_record_types"] = len(d) - len(f)

# the same event entered twice: same place, date and hour; keep the fuller entry
valid = f.response_min.between(RT_MIN, RT_MAX)
f["info"] = 4 * valid + 2 * f.TOPLAM_YANAN_ALAN.notna() + f.ID.notna()
f["x"], f["y"] = f.geometry.x.round(5), f.geometry.y.round(5)
u = f.sort_values("info", ascending=False, kind="stable").drop_duplicates(
    ["x", "y", "YANGIN_BASLAMA_TARIHI", "YANGIN_BASLAMA_SAATI"])
n["duplicates"] = len(f) - len(u)

a = u[u.TOPLAM_YANAN_ALAN.notna()].sort_index()
n["no_burned_area"] = len(u) - len(a)
n["forest_fires"] = len(a)
rt = a[a.response_min.between(RT_MIN, RT_MAX)]
n["response_missing"] = int(a.response_min.isna().sum())
n["response_zero_or_less"] = int((a.response_min < RT_MIN).sum())
n["response_above_max"] = int((a.response_min > RT_MAX).sum())
n["response_valid"] = len(rt)
n["response_median"] = float(rt.response_min.median())
n["response_mean"] = float(rt.response_min.mean())
n["by_year"] = {int(k): int(v) for k, v in a.groupby("yil").size().items()}

a[["yil", "TOPLAM_YANAN_ALAN", "YANGIN_TURU", "geometry"]].to_crs(4326).pipe(
    pyogrio.write_dataframe, CACHE / "ogm_yangin_filtered.gpkg")
rt[["yil", "response_min", "TOPLAM_YANAN_ALAN", "geometry"]].to_crs(4326).pipe(
    pyogrio.write_dataframe, CACHE / "ogm_response_time.gpkg")
json.dump(n, open(OUT / "fire_records.json", "w"), indent=1)
print(json.dumps(n, indent=1))
