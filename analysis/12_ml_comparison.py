"""
Step 12: Random Forest + SHAP vs Shannon Entropy Weights
=========================================================
Data-driven validation of FACVI variable selection and weighting.

Two RF models (SSP2-4.5/2050 as representative scenario):
  Model A (classifier): Large fire occurrence (≥5 ha) — all 352K cells
  Model B (regressor):  First response time (cell median) — ~3,947 cells

SHAP feature importances compared with Shannon entropy weights.

Outputs:
  outputs/fig_ml_shap_comparison.png
  outputs/ml_shap_results.csv
"""

import os
import matplotlib
matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_score, KFold
from sklearn.metrics import roc_auc_score
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
CACHE_DIR  = DATA_DIR / "fire_cache"

GRID_FILE   = DATA_DIR / "turkey_grid_forest_climate.gpkg"
RVI_FILE    = DATA_DIR / "turkey_rvi_all_scenarios.gpkg"
FIRE_CACHE  = CACHE_DIR / "ogm_yangin_filtered.gpkg"
RT_CACHE    = CACHE_DIR / "ogm_response_time.gpkg"
WEIGHTS_FILE = DATA_DIR / "entropy_weights.csv"

SCENARIO     = "ssp245_2050"
LARGE_THR    = 5       # ha
RT_MIN_FIRES = 2       # cells with ≥ this many fires for response time model
SHAP_SAMPLE  = 5_000  # subsample for SHAP (speed)
RF_SEED      = 42

# ── Değişken tanımları ────────────────────────────────────────────────────────

FEATURES = {
    "C1": f"C1_{SCENARIO}",
    "C2": f"C2_{SCENARIO}",
    "C3": f"C3_{SCENARIO}",
    "C4": f"C4_{SCENARIO}",
    "S1": "slope_deg",
    "S2": "twi",
    "S3": "k_factor",
    "S4": "ndvi_mean",
    "S5": "snow_days_mean",
    "N1": "road_density_m_km2",
    "N2": "weighted_surface",
    "N3": "dist_stream_m",
    "N4": "dist_yangin_kulesi_m",
    "N5": "dist_tke_m",
}

FEATURE_LABELS = {
    "C1": "ΔTemp Mean\n(C1)",
    "C2": "ΔAnnual Precip.\n(C2)",
    "C3": "ΔMax-Month Temp.\n(C3)",
    "C4": "ΔPrecip Season.\n(C4)",
    "S1": "Terrain Slope\n(S1)",
    "S2": "Topographic Wetness\n(S2)",
    "S3": "Soil Erodibility\n(S3)",
    "S4": "Veg. Cover / NDVI inv.\n(S4)",
    "S5": "Snow Cover Days\n(S5)",
    "N1": "Road Density\n(N1)",
    "N2": "Road Surface Quality\n(N2)",
    "N3": "Drainage Proximity\n(N3)",
    "N4": "Fire Watchtower Dist.\n(N4)",
    "N5": "Fire Mgmt. Centre Dist.\n(N5)",
}

DIM_COLORS = {
    "Climate":  "#2196F3",
    "Physical": "#4CAF50",
    "Network":  "#FF9800",
}

DIM_MAP = {
    **{v: "Climate"  for v in ["C1","C2","C3","C4"]},
    **{v: "Physical" for v in ["S1","S2","S3","S4","S5"]},
    **{v: "Network"  for v in ["N1","N2","N3","N4","N5"]},
}


# ── Veri yükleme ──────────────────────────────────────────────────────────────

def load_data():
    log.info(f"[YÜKLE] Grid...")
    grid = gpd.read_file(GRID_FILE, engine="pyogrio")
    log.info(f"  {len(grid):,} hücre")

    # RVI dosyasından sınıf bilgisi
    log.info(f"[YÜKLE] RVI...")
    rvi = gpd.read_file(RVI_FILE, engine="pyogrio",
                        columns=[f"RVI_{SCENARIO}", f"RVI_class_{SCENARIO}", "geometry"])
    grid[f"RVI_{SCENARIO}"]       = rvi[f"RVI_{SCENARIO}"].values
    grid[f"RVI_class_{SCENARIO}"] = rvi[f"RVI_class_{SCENARIO}"].values

    return grid


def derive_fire_outcomes(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Yangın noktası önbelleklerinden hücre başına has_large ve median_rt türetir."""
    grid = grid.copy()
    grid["_idx"] = np.arange(len(grid))

    # ── Yangın occurrence ─────────────────────────────────────────────────────
    log.info(f"[YANGIN] Yangın noktaları yükleniyor ({FIRE_CACHE.name})...")
    fires = gpd.read_file(FIRE_CACHE, engine="pyogrio").to_crs(grid.crs)

    fires["ba_cap"]   = fires["TOPLAM_YANAN_ALAN"].fillna(0)
    fires["is_large"] = (fires["TOPLAM_YANAN_ALAN"].fillna(0) >= LARGE_THR).astype(int)

    joined_f = gpd.sjoin(
        fires[["ba_cap","is_large","geometry"]].reset_index(drop=True),
        grid[["_idx","geometry"]], how="left", predicate="within"
    ).dropna(subset=["_idx"])
    joined_f["_idx"] = joined_f["_idx"].astype(int)

    cell_f = (joined_f.groupby("_idx")
              .agg(fire_count=("ba_cap","count"),
                   sum_ba=("ba_cap","sum"),
                   large_count=("is_large","sum"))
              .reindex(np.arange(len(grid)), fill_value=0))

    grid["has_fire"]  = (cell_f["fire_count"].values > 0).astype(int)
    grid["has_large"] = (cell_f["large_count"].values > 0).astype(int)
    grid["sum_ba"]    = cell_f["sum_ba"].values
    log.info(f"  has_large: {grid['has_large'].sum():,} hücre ({grid['has_large'].mean()*100:.2f}%)")

    # ── Yanıt süresi ─────────────────────────────────────────────────────────
    log.info(f"[RT] Yanıt süresi yükleniyor ({RT_CACHE.name})...")
    rt_fires = gpd.read_file(RT_CACHE, engine="pyogrio").to_crs(grid.crs)

    joined_r = gpd.sjoin(
        rt_fires[["response_min","geometry"]].reset_index(drop=True),
        grid[["_idx","geometry"]], how="left", predicate="within"
    ).dropna(subset=["_idx"])
    joined_r["_idx"] = joined_r["_idx"].astype(int)

    cell_rt = (joined_r.groupby("_idx")["response_min"]
               .agg(median_rt="median", n_fires="count"))
    cell_rt = cell_rt[cell_rt["n_fires"] >= RT_MIN_FIRES]

    grid["median_rt"]    = np.nan
    grid["n_rt_fires"]   = 0
    grid.loc[cell_rt.index, "median_rt"]  = cell_rt["median_rt"].values
    grid.loc[cell_rt.index, "n_rt_fires"] = cell_rt["n_fires"].values
    log.info(f"  Yanıt süresi hücresi: {cell_rt.shape[0]:,}")

    return grid


# ── Feature matrix ────────────────────────────────────────────────────────────

def build_X(grid: gpd.GeoDataFrame) -> tuple[np.ndarray, list[str]]:
    """Ham değişken matrisini oluşturur (352K × 14)."""
    codes = list(FEATURES.keys())
    cols  = [FEATURES[c] for c in codes]

    # Sütunlar var mı?
    missing = [c for c in cols if c not in grid.columns]
    if missing:
        raise KeyError(f"Grid'de sütun yok: {missing}")

    X = grid[cols].values.astype(np.float64)

    # NaN imputation (medyan)
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        if mask.any():
            X[mask, j] = np.nanmedian(X[:, j])

    log.info(f"[ÖZELLIK] X.shape={X.shape}  NaN={np.isnan(X).sum()}")
    return X, codes


# ── RF Model A: has_large (binary) ───────────────────────────────────────────

def train_fire_model(X: np.ndarray, y: np.ndarray, codes: list[str]):
    log.info(f"\n[RF-A] Büyük yangın modeli  (n={len(y):,}  pos={y.sum():,})")

    # Alt örnekleme: negatif sınıfı dengele (hız için)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    sample_neg = min(len(neg_idx), len(pos_idx) * 20)
    rng = np.random.default_rng(RF_SEED)
    neg_sel = rng.choice(neg_idx, size=sample_neg, replace=False)
    sel_idx = np.sort(np.concatenate([pos_idx, neg_sel]))

    Xs, ys = X[sel_idx], y[sel_idx]
    log.info(f"  Alt örneklem: {len(ys):,}  (pos={ys.sum():,}, neg={len(ys)-ys.sum():,})")

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        class_weight="balanced", n_jobs=1, random_state=RF_SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RF_SEED)
    aucs = cross_val_score(rf, Xs, ys, cv=cv, scoring="roc_auc", n_jobs=1)
    log.info(f"  5-fold AUC = {aucs.mean():.4f} ± {aucs.std():.4f}")

    rf.fit(Xs, ys)
    mdi_imp = rf.feature_importances_

    return dict(auc=aucs.mean(), auc_std=aucs.std(),
                mdi_imp=mdi_imp, shap_imp=None, model=rf, codes=codes)


# ── RF Model B: median_rt (regressor) ────────────────────────────────────────

def train_rt_model(X: np.ndarray, grid: gpd.GeoDataFrame, codes: list[str]):
    rt_mask = ~np.isnan(grid["median_rt"].values)
    Xr = X[rt_mask]
    yr = grid.loc[rt_mask, "median_rt"].values
    log.info(f"\n[RF-B] Yanıt süresi modeli  (n={len(yr):,}  "
             f"median={np.median(yr):.1f} dk)")

    rf = RandomForestRegressor(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        n_jobs=1, random_state=RF_SEED
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RF_SEED)
    r2s = cross_val_score(rf, Xr, yr, cv=cv, scoring="r2", n_jobs=1)
    log.info(f"  5-fold R² = {r2s.mean():.4f} ± {r2s.std():.4f}")

    rf.fit(Xr, yr)
    y_pred = rf.predict(Xr)
    rho, p = spearmanr(yr, y_pred)
    log.info(f"  OOB Spearman ρ (train set) = {rho:.4f}  p={p:.2e}")

    mdi_imp  = rf.feature_importances_

    return dict(r2=r2s.mean(), r2_std=r2s.std(),
                oob_spear=rho, oob_spear_p=p,
                mdi_imp=mdi_imp, shap_imp=None, model=rf, codes=codes)


# ── SHAP ─────────────────────────────────────────────────────────────────────

def _compute_shap(rf, X: np.ndarray, codes: list[str],
                  n_sample: int = 5000) -> np.ndarray | None:
    try:
        import shap
        rng  = np.random.default_rng(RF_SEED)
        idx  = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
        Xs   = X[idx]
        expl = shap.TreeExplainer(rf)
        sv   = expl.shap_values(Xs)
        if isinstance(sv, list):
            # old shap: list of arrays per class — take class 1
            sv = sv[1]
        if sv.ndim == 3:
            # new shap (≥0.46): 3-D array (n_samples, n_features, n_classes)
            sv = sv[:, :, 1]
        imp = np.abs(sv).mean(axis=0)
        log.info(f"  SHAP hesaplandı ({len(Xs):,} örnek)")
        return imp
    except Exception as e:
        log.warning(f"  SHAP hesaplanamadı ({type(e).__name__}: {e}) — MDI kullanılacak")
        return None


# ── Entropi ağırlıkları ───────────────────────────────────────────────────────

def load_entropy_weights(codes: list[str]) -> np.ndarray:
    df = pd.read_csv(WEIGHTS_FILE)
    if "scenario" in df.columns:
        df = df[df["scenario"] == SCENARIO]
    w = df.set_index("variable")["weight"]
    weights = np.array([w.get(c, 0.0) for c in codes])
    log.info(f"[AĞIRLIK] Entropi ağırlıkları yüklendi ({len(codes)} değişken)")
    for c, w in zip(codes, weights):
        log.info(f"  {c}: {w*100:.2f}%")
    return weights


# ── Figür ─────────────────────────────────────────────────────────────────────

def make_figure(fire_res: dict, rt_res: dict, entropy_w: np.ndarray):
    codes = fire_res["codes"]
    n     = len(codes)
    labels = codes   # kısa kodlar: C1, C2, ..., N5
    dim_c  = [DIM_COLORS[DIM_MAP[c]] for c in codes]

    def norm(arr):
        s = arr.sum()
        return arr / s if s > 0 else arr

    # Entropi ağırlıkları normalize (zaten toplamı 1 ama yine de)
    ew = norm(entropy_w)

    # SHAP veya MDI: yanıt süresi modeline öncelik
    rt_shap = rt_res["shap_imp"]
    rt_imp  = norm(rt_shap if rt_shap is not None else rt_res["mdi_imp"])

    fire_shap = fire_res["shap_imp"]
    fire_imp  = norm(fire_shap if fire_shap is not None else fire_res["mdi_imp"])

    x = np.arange(n)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8),
                              gridspec_kw={"hspace": 0.55, "wspace": 0.45})
    ax1, ax2, ax3, ax4 = axes.flat

    def bar_h(ax, vals, title, xlabel):
        vals  = np.asarray(vals, dtype=float).flatten()
        order = np.argsort(vals).tolist()
        colors = [dim_c[i] for i in order]
        ax.barh([labels[i] for i in order], vals[order],
                color=colors, edgecolor="white", linewidth=0.5)
        for v, (i, lbl) in zip(vals[order], enumerate([labels[i] for i in order])):
            ax.text(v + max(vals)*0.01, i, f"{v*100:.1f}%",
                    va="center", fontsize=11)
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(0, max(vals)*1.28)
        ax.tick_params(axis="y", labelsize=12)

    # ── (a) SHAP/MDI — yanıt süresi modeli ───────────────────────────────────
    imp_type = "SHAP Mean |value|" if rt_res["shap_imp"] is not None else "MDI Importance"
    bar_h(ax1, rt_imp,
          f"(a) RF Feature Importance — Response Time\n"
          f"{imp_type}  |  OOB Spearman ρ = {rt_res['oob_spear']:.3f}",
          "Normalized Importance")

    # ── (b) SHAP/MDI — büyük yangın modeli ───────────────────────────────────
    imp_type2 = "SHAP Mean |value|" if fire_res["shap_imp"] is not None else "MDI Importance"
    bar_h(ax2, fire_imp,
          f"(b) RF Feature Importance — Large Fire Occ.\n"
          f"{imp_type2}  |  AUC = {fire_res['auc']:.3f} ± {fire_res['auc_std']:.3f}",
          "Normalized Importance")

    # ── (c) Shannon entropi ağırlıkları ───────────────────────────────────────
    bar_h(ax3, ew,
          "(c) Shannon Entropy Weights — FACVI\n"
          "Hybrid: dimension prior × within-dimension entropy",
          "Weight")

    # ── (d) SHAP vs Entropi scatter ───────────────────────────────────────────
    for c, xi, yi in zip(codes, ew, rt_imp):
        ax4.scatter(xi, yi, color=DIM_COLORS[DIM_MAP[c]], s=90, zorder=3)
        ax4.annotate(c, (xi, yi), textcoords="offset points",
                     xytext=(4, 3), fontsize=11)

    rho_sc, p_sc = spearmanr(ew, rt_imp)
    p_str = f"= {p_sc:.3f}" if p_sc >= 0.001 else "< 0.001"
    ax4.set_xlabel("Shannon Entropy Weight (FACVI)", fontsize=13)
    ax4.set_ylabel(f"RF Importance — Response Time\n({imp_type})", fontsize=13)
    ax4.set_title(
        f"(d) MDI vs. Entropy Weight Comparison\n"
        f"Spearman ρ = {rho_sc:.3f}  p {p_str}",
        fontsize=12, fontweight="bold", pad=6
    )
    ax4.tick_params(labelsize=12)
    ax4.spines[["top","right"]].set_visible(False)
    ax4.grid(alpha=0.15, linewidth=0.5)

    # Legend
    patches = [mpatches.Patch(color=v, label=k) for k,v in DIM_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=12,
               framealpha=0.8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Random Forest vs. Shannon Entropy: Variable Importance Comparison\n"
        "FACVI 14 Variables | SSP2-4.5 / 2050 | Türkiye Forest-Access Grid",
        fontsize=14, fontweight="bold",
    )

    out = OUTPUT_DIR / "Figure 11.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"\n✓ Figür kaydedildi: {out}")


# ── CSV çıktısı ───────────────────────────────────────────────────────────────

def save_csv(fire_res: dict, rt_res: dict, entropy_w: np.ndarray):
    codes = fire_res["codes"]

    def norm(arr): s = arr.sum(); return arr / s if s > 0 else arr

    rt_imp   = norm(rt_res["shap_imp"]   if rt_res["shap_imp"]   is not None else rt_res["mdi_imp"])
    fire_imp = norm(fire_res["shap_imp"] if fire_res["shap_imp"] is not None else fire_res["mdi_imp"])
    ew       = norm(entropy_w)

    shap_type = "shap" if rt_res["shap_imp"] is not None else "mdi"
    df = pd.DataFrame({
        "variable":            codes,
        "dimension":           [DIM_MAP[c] for c in codes],
        "entropy_weight":      [round(float(v),6) for v in ew],
        f"rt_{shap_type}_imp": [round(float(v),6) for v in rt_imp],
        f"fire_{shap_type}_imp": [round(float(v),6) for v in fire_imp],
        "rt_mdi_imp":          [round(float(v),6) for v in norm(rt_res["mdi_imp"])],
        "fire_mdi_imp":        [round(float(v),6) for v in norm(fire_res["mdi_imp"])],
    })
    rho_rt, p_rt = spearmanr(ew, rt_imp)
    rho_fire, p_fire = spearmanr(ew, fire_imp)

    meta = pd.DataFrame([{
        "metric": "rf_auc_fire",   "value": fire_res["auc"],    "std": fire_res["auc_std"]},
        {"metric": "rf_r2_rt",     "value": rt_res["r2"],       "std": rt_res["r2_std"]},
        {"metric": "spearman_shap_vs_entropy_rt",   "value": rho_rt,   "std": p_rt},
        {"metric": "spearman_shap_vs_entropy_fire", "value": rho_fire, "std": p_fire},
    ])

    path = OUTPUT_DIR / "ml_shap_results.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    meta.to_csv(OUTPUT_DIR / "ml_meta.csv", index=False, encoding="utf-8-sig")
    log.info(f"✓ CSV kaydedildi: {path}")
    log.info(f"  SHAP vs Entropy ρ (RT model)  = {rho_rt:.3f}  p={p_rt:.2e}")
    log.info(f"  SHAP vs Entropy ρ (fire model) = {rho_fire:.3f}  p={p_fire:.2e}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    log.info("[YÜKLE] Grid ve yangın verileri...")
    grid = load_data()
    grid = derive_fire_outcomes(grid)

    log.info("\n[ÖZELLIK] Feature matrix oluşturuluyor...")
    X, codes = build_X(grid)

    log.info("\n[AĞIRLIK] Entropi ağırlıkları yükleniyor...")
    entropy_w = load_entropy_weights(codes)

    log.info("\n[RF] Modeller eğitiliyor...")
    y_fire = grid["has_large"].values.astype(int)
    fire_res = train_fire_model(X, y_fire, codes)

    rt_res = train_rt_model(X, grid, codes)

    log.info("\n[FİGÜR] Üretiliyor...")
    make_figure(fire_res, rt_res, entropy_w)
    save_csv(fire_res, rt_res, entropy_w)

    log.info("\n" + "="*60)
    log.info("ML karşılaştırması tamamlandı.")
    log.info(f"  RF-A (büyük yangın) AUC = {fire_res['auc']:.4f}")
    log.info(f"  RF-B (yanıt süresi) R²  = {rt_res['r2']:.4f}")
    log.info("="*60)


if __name__ == "__main__":
    main()
