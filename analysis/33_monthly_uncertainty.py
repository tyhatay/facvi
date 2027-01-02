"""
Uncertainty of the monthly ground-condition results: snow model refitted on resampled 100 km blocks,
each fit applied to four climate models. The rule for reporting the seasonal result was fixed before the intervals were computed.
Run from the repository root:  python -I -X utf8 analysis/33_monthly_uncertainty.py
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.argv = ["31_soft_season.py", "project"]
src = (ROOT / "analysis/31_soft_season.py").read_text(encoding="utf-8")
exec(src.split('if STAGE == "validate":')[0])          # grid, observed snow and climate, model definition

OUT2 = ROOT / "outputs" / "checks"
OUT2.mkdir(parents=True, exist_ok=True)
N_REFIT = 100


def read_future(var, model):
    with rasterio.open((FUT_TX if var == "tmax" else FUT) / f"wc2.1_2.5m_{var}_{model}_ssp245_2041-2060.tif") as s:
        assert s.count == 12 and s.transform.almost_equals(T), (var, model)
        win = rasterio.windows.Window(int(z["col_off"]), int(z["row_off"]), z["tmin"].shape[3], z["tmin"].shape[2])
        a = s.read(window=win).astype("float32")
    return a[:, wr, wc_][:, ok]


sel = forest[ok] & (grid["snow_days_mean"].values[ok] >= 90)
s_now, tn_now, tx_now, pr_now = S[:, sel], TN[:, sel], TX[:, sel], PR[:, sel]
future = {m: tuple(read_future(v, m)[:, sel] for v in ("tmin", "tmax", "prec")) for m in MODELS}


def split(s, tmin, tmax, prec, frost=0.0, wet="gaussen"):
    humid = prec >= (2 * ((tmin + tmax) / 2) if wet == "gaussen" else wet)
    frozen = tmin < frost
    free = 1 - s
    return {"soft": free * (~frozen & humid), "dry": free * (~frozen & ~humid)}


n = int(ok.sum())
cell_block = block[ok]
members = {b: np.flatnonzero(cell_block == b) for b in np.unique(cell_block)}
names = np.array(list(members))
rng = np.random.default_rng(42)
rows_out = []
for rep in range(N_REFIT):
    idx = np.concatenate([members[b] for b in rng.choice(names, len(names))])
    r = (np.arange(12)[:, None] * n + idx).ravel()
    model = make().fit(X[r], y[r])
    fitted = model.predict(feats(tn_now, pr_now))
    for gcm, (tn, tx, pr) in future.items():
        sf = np.clip(s_now + (model.predict(feats(tn, pr)) - fitted).reshape(s_now.shape), 0, 1)
        for frost in (-2.0, 0.0, 2.0):
            for wet in ("gaussen", 50.0, 100.0):
                a, b = split(s_now, tn_now, tx_now, pr_now, frost, wet), split(sf, tn, tx, pr, frost, wet)
                d = {k: (b[k] - a[k]).mean(axis=1) * DAYS for k in a}
                rows_out.append({"rep": rep, "model": gcm, "frost": frost, "wet": str(wet),
                                 "snow": float(((sf - s_now) * DAYS[:, None]).sum(axis=0).mean()),
                                 "soft_mar_apr": float(d["soft"][2] + d["soft"][3]), "soft_nov": float(d["soft"][10]),
                                 "soft_sep": float(d["soft"][8]),
                                 "soft_other9": float(d["soft"].sum() - d["soft"][2] - d["soft"][3] - d["soft"][10]),
                                 "soft": float(d["soft"].sum()), "dry": float(d["dry"].sum())})
    if rep % 10 == 9:
        print("refit", rep + 1, flush=True)

t = pd.DataFrame(rows_out)
t.to_csv(OUT2 / "monthly_uncertainty_all.csv", index=False)
cen = t[(t.frost == 0.0) & (t.wet == "gaussen")]
assert len(cen) == N_REFIT * 4
R = {"cells": int(sel.sum()), "projections": len(cen)}
for k in ("snow", "soft_mar_apr", "soft_nov", "soft_sep", "soft_other9", "soft", "dry"):
    every = [g[k].quantile(0.025) for _, g in t.groupby(["frost", "wet"])]
    R[k] = {"mean": round(float(cen[k].mean()), 2), "ci95": [round(float(cen[k].quantile(q)), 2) for q in (0.025, 0.975)],
            "lowest_lower_bound_any_threshold": round(float(min(every)), 2),
            "share_positive": round(float((cen[k] > 0).mean()), 3)}
(OUT2 / "monthly_uncertainty.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))
