"""Is 'hard-to-access forests sit in the faster-warming / faster-drying half' true model by model?"""
import json
import numpy as np, pandas as pd, rasterio
C = pd.read_pickle("outputs/v2/cells.pkl")
WC = "data/worldclim"
with rasterio.open(f"{WC}/baseline/wc2.1_2.5m_bio1.tif") as s:
    T = s.transform
rows, cols = (np.asarray(v) for v in rasterio.transform.rowcol(T, C.lon.values, C.lat.values))
def take(p, b):
    with rasterio.open(p) as s:
        a = s.read(b)[rows, cols].astype(float)
    a[np.abs(a) > 1e6] = np.nan
    return a
high = (C.cls >= 4).values
out = {}
for k, f, ssp, per in [("s245_50","ssp245_50","ssp245","2041-2060"),("s245_90","ssp245_90","ssp245","2081-2100"),
                       ("s585_50","ssp585_50","ssp585","2041-2060"),("s585_90","ssp585_90","ssp585","2081-2100")]:
    rows_out = []
    for m in ["MEAN","BCC-CSM2-MR","CNRM-CM6-1","IPSL-CM6A-LR","MRI-ESM2-0"]:
        if m == "MEAN":
            dt, dr = C[f"dt_{k}"].values, C[f"dr_{k}"].values / C.rain.values
        else:
            p = f"{WC}/{f}/wc2.1_2.5m_bioc_{m}_{ssp}_{per}.tif"
            dt = take(p, 5) - C.tmax.values
            dr = (take(p, 18) - C.rain.values) / C.rain.values
        warm, dry = dt > np.nanmedian(dt), dr < np.nanmedian(dr)
        rows_out.append({"model": m, "high_warm": 100*warm[high].mean(), "low_warm": 100*warm[~high].mean(),
                         "high_dry": 100*dry[high].mean(), "low_dry": 100*dry[~high].mean(),
                         "high_both": 100*(warm&dry)[high].mean(), "low_both": 100*(warm&dry)[~high].mean(),
                         "dt_high": np.nanmean(dt[high]), "dt_low": np.nanmean(dt[~high])})
    t = pd.DataFrame(rows_out)
    print(k); print(t.round(1).to_string(index=False))
    out[k] = rows_out
json.dump(out, open("outputs/v2/robustness.json","w"), indent=1, default=float)
