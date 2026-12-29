"""
Step 08: OGM Orman Yangın Noktaları ile FACVI Doğrulaması (Geliştirilmiş)
==========================================================================
Üç paralel analiz:
  1. Tüm yangınlar (2015-2022): cell-level binary → ROC-AUC
  2. Büyük yangınlar (≥10 ha) : erişim güçlüğüyle ilişkili → AUC
  3. Yanan alan/hücre (outlier-capped ≤P99 ~ 50 ha/yangın) → Spearman ρ

Kaynak: OGM YANGIN.gdb (Yangin2022)  — 46,297 nokta, tüm koordinatlar geçerli
"""

import os
import matplotlib
matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR     = Path("data")
OUTPUT_DIR   = Path("outputs")
CACHE_DIR    = DATA_DIR / "fire_cache"
CACHE_DIR.mkdir(exist_ok=True)

RVI_FILE     = DATA_DIR / "turkey_rvi_all_scenarios.gpkg"
YANGIN_GDB   = os.path.join(os.environ.get("FACVI_OGM_DIR", "data/ogm"), "YANGIN.gdb")
YANGIN_CACHE = CACHE_DIR / "ogm_yangin_filtered.gpkg"
RT_CACHE     = CACHE_DIR / "ogm_response_time.gpkg"  # ILK_MUDAHALE_SURESI

RT_MIN_MIN   = 1    # dakika — alt sınır
RT_MAX_MIN   = 480  # dakika — üst sınır (8 saat)

YEAR_START     = 2015
YEAR_END       = 2022
LARGE_FIRE_THR = 5         # ha — "büyük yangın" eşiği
OUTLIER_CAP    = None      # P99 üzerinden hesaplanır (dinamik)

CLASS_LABELS = {1:"Very\nLow", 2:"Low", 3:"Medium", 4:"High", 5:"Very\nHigh"}


# ── OGM yangın noktalarını yükle ─────────────────────────────────────────────

def load_ogm_fires(target_crs) -> gpd.GeoDataFrame:
    """2015-2022 OGM yangın noktaları; GDB'den veya önbellekten."""
    if YANGIN_CACHE.exists():
        log.info(f"[CACHE] {YANGIN_CACHE}")
        gdf = gpd.read_file(YANGIN_CACHE, engine="pyogrio")
        if gdf.crs != target_crs:
            gdf = gdf.to_crs(target_crs)
        return gdf

    log.info(f"[OGM] Yangın GDB yükleniyor...")
    raw = gpd.read_file(YANGIN_GDB, layer="Yangin2022", engine="pyogrio")
    log.info(f"  Ham kayıt: {len(raw):,}")

    raw["yil"] = (pd.to_datetime(raw["YANGIN_BASLAMA_TARIHI"], utc=True, errors="coerce")
                  .dt.year)
    fires = raw[(raw["yil"] >= YEAR_START) & (raw["yil"] <= YEAR_END)].copy()
    fires = fires[fires.geometry.notna()].copy()
    fires = fires[["yil", "TOPLAM_YANAN_ALAN", "YANGIN_TURU", "geometry"]].copy()
    fires = fires.to_crs(target_crs)

    fires.to_file(YANGIN_CACHE, driver="GPKG")
    log.info(f"  {len(fires):,} kayıt önbelleklendi → {YANGIN_CACHE}")
    return fires


# ── Outlier cap hesapla ───────────────────────────────────────────────────────

def get_outlier_cap(fires: gpd.GeoDataFrame) -> float:
    ba = fires["TOPLAM_YANAN_ALAN"].dropna()
    ba = ba[ba > 0]
    cap = float(np.percentile(ba, 99))
    log.info(f"  Outlier cap (P99 yanan alan): {cap:.1f} ha")
    return cap


# ── Spatial join: yangın noktaları → grid hücreleri ──────────────────────────

def assign_fires_to_grid(grid: gpd.GeoDataFrame,
                          fires: gpd.GeoDataFrame,
                          outlier_cap: float) -> gpd.GeoDataFrame:
    log.info(f"[SPATIAL JOIN] {len(fires):,} nokta × {len(grid):,} hücre...")
    grid = grid.copy()
    grid["_idx"] = np.arange(len(grid))

    fires_sub = fires[["TOPLAM_YANAN_ALAN", "geometry"]].copy()
    fires_sub["ba_capped"] = fires_sub["TOPLAM_YANAN_ALAN"].fillna(0).clip(upper=outlier_cap)
    fires_sub["is_large"]  = (fires_sub["TOPLAM_YANAN_ALAN"].fillna(0) >= LARGE_FIRE_THR).astype(int)

    # Spatial join: her yangın noktasının hangi hücreye düştüğünü bul
    grid_idx = grid[["_idx", "geometry"]].copy()
    joined = gpd.sjoin(
        fires_sub[["ba_capped", "is_large", "geometry"]].reset_index(drop=True),
        grid_idx,
        how="left",
        predicate="within"
    )
    joined = joined.dropna(subset=["_idx"])
    joined["_idx"] = joined["_idx"].astype(int)

    # Hücre bazında topla
    cell_stats = (joined.groupby("_idx")
                  .agg(fire_count=("ba_capped", "count"),
                       sum_ba_ha=("ba_capped", "sum"),
                       large_count=("is_large", "sum"))
                  .reindex(np.arange(len(grid)), fill_value=0))

    grid["fire_count"]   = cell_stats["fire_count"].values
    grid["has_fire"]     = (grid["fire_count"] > 0).astype(int)
    grid["sum_ba_ha"]    = cell_stats["sum_ba_ha"].values
    grid["large_count"]  = cell_stats["large_count"].values
    grid["has_large"]    = (grid["large_count"] > 0).astype(int)

    n_fire  = grid["has_fire"].sum()
    n_large = grid["has_large"].sum()
    log.info(f"  Yangın olan hücre     : {n_fire:,} ({n_fire/len(grid)*100:.1f}%)")
    log.info(f"  Büyük yangın (≥{LARGE_FIRE_THR} ha): {n_large:,} ({n_large/len(grid)*100:.1f}%)")
    return grid


# ── İstatistiksel doğrulama ───────────────────────────────────────────────────

def compute_stats(grid: gpd.GeoDataFrame) -> dict:
    facvi    = grid["RVI_ssp245_2050"].values
    has_fire = grid["has_fire"].values
    has_lg   = grid["has_large"].values
    sum_ba   = grid["sum_ba_ha"].values

    rho_all,  p_all  = spearmanr(facvi, grid["fire_count"].values)
    rho_ba,   p_ba   = spearmanr(facvi, sum_ba)
    auc_all  = roc_auc_score(has_fire, facvi)
    auc_lg   = roc_auc_score(has_lg,   facvi)
    fpr_all, tpr_all, _ = roc_curve(has_fire, facvi)
    fpr_lg,  tpr_lg,  _ = roc_curve(has_lg,   facvi)

    log.info(f"\n  Tüm yangınlar   — Spearman ρ={rho_all:.4f} p={p_all:.2e} | AUC={auc_all:.4f}")
    log.info(f"  Büyük (≥{LARGE_FIRE_THR} ha) — AUC={auc_lg:.4f}")
    log.info(f"  Yanan alan/hücre  — Spearman ρ={rho_ba:.4f}  p={p_ba:.2e}")

    # Sınıf bazlı
    class_col = "RVI_class_ssp245_2050"
    classes   = sorted(grid[class_col].unique())
    fire_rates, lg_rates, mean_ba, n_cells = [], [], [], []
    for cls in classes:
        m = (grid[class_col] == cls).values
        fire_rates.append(has_fire[m].mean() * 100)
        lg_rates.append(has_lg[m].mean() * 100)
        mean_ba.append(sum_ba[m].mean())
        n_cells.append(m.sum())
        log.info(f"  Class {cls}: fire={fire_rates[-1]:.1f}%  large={lg_rates[-1]:.2f}%  "
                 f"mean_ba={mean_ba[-1]:.3f} ha")

    return dict(
        rho_all=rho_all, p_all=p_all, auc_all=auc_all,
        rho_ba=rho_ba,   p_ba=p_ba,   auc_lg=auc_lg,
        fpr_all=fpr_all, tpr_all=tpr_all,
        fpr_lg=fpr_lg,   tpr_lg=tpr_lg,
        classes=classes,
        fire_rates=fire_rates, lg_rates=lg_rates,
        mean_ba=mean_ba, n_cells=n_cells,
        n_fire=has_fire.sum(), n_large=has_lg.sum(), n_total=len(grid)
    )


# ── Yanıt süresi verisi (ILK_MUDAHALE_SURESI) ────────────────────────────────

def load_response_times(target_crs) -> gpd.GeoDataFrame:
    """
    OGM Yangin2022'den ilk müdahale süresini (dakika) yükler ve temizler.
    Geçerli aralık: RT_MIN_MIN – RT_MAX_MIN (1–480 dk).
    """
    if RT_CACHE.exists():
        log.info(f"[CACHE] {RT_CACHE}")
        gdf = gpd.read_file(RT_CACHE, engine="pyogrio")
        return gdf.to_crs(target_crs) if gdf.crs != target_crs else gdf

    log.info("[RT] ILK_MUDAHALE_SURESI yükleniyor...")
    cols = ["YANGIN_BASLAMA_TARIHI", "ILK_MUDAHALE_SURESI", "TOPLAM_YANAN_ALAN", "geometry"]
    raw  = gpd.read_file(YANGIN_GDB, layer="Yangin2022", engine="pyogrio", columns=cols)

    raw["yil"] = (pd.to_datetime(raw["YANGIN_BASLAMA_TARIHI"], utc=True, errors="coerce")
                  .dt.year)
    rt = raw[(raw["yil"] >= YEAR_START) & (raw["yil"] <= YEAR_END)].copy()
    rt["response_min"] = pd.to_numeric(rt["ILK_MUDAHALE_SURESI"], errors="coerce")
    rt = rt[(rt["response_min"] >= RT_MIN_MIN) & (rt["response_min"] <= RT_MAX_MIN)].copy()
    rt = rt[rt.geometry.notna()].to_crs(target_crs)
    rt = rt[["yil", "response_min", "TOPLAM_YANAN_ALAN", "geometry"]].copy()

    rt.to_file(RT_CACHE, driver="GPKG")
    log.info(f"  {len(rt):,} geçerli kayıt  |  "
             f"Medyan={rt['response_min'].median():.1f} dk  "
             f"Ort.={rt['response_min'].mean():.1f} dk")
    return rt


def compute_response_time_stats(grid: gpd.GeoDataFrame,
                                 rt_fires: gpd.GeoDataFrame) -> dict:
    """
    Her hücredeki yangınların medyan yanıt süresini hesaplar ve
    FACVI skoru ile Spearman korelasyonu kurar.
    """
    log.info(f"\n[RT] Spatial join: {len(rt_fires):,} yangın → {len(grid):,} hücre")
    grid2 = grid.copy()
    grid2["_idx2"] = np.arange(len(grid2))

    joined = gpd.sjoin(
        rt_fires[["response_min", "geometry"]].reset_index(drop=True),
        grid2[["_idx2", "geometry"]],
        how="left", predicate="within",
    )
    joined = joined.dropna(subset=["_idx2"])
    joined["_idx2"] = joined["_idx2"].astype(int)

    cell_rt = joined.groupby("_idx2")["response_min"].agg(
        median_rt="median", mean_rt="mean", n_fires="count"
    )
    # Sadece ≥2 yangın olan hücreler — daha güvenilir medyan
    cell_rt = cell_rt[cell_rt["n_fires"] >= 2]

    idx        = cell_rt.index.values
    rt_vals    = cell_rt["median_rt"].values
    facvi_vals = grid2.loc[idx, "RVI_ssp245_2050"].values

    rho, p = spearmanr(facvi_vals, rt_vals)
    log.info(f"  {len(idx):,} hücre (≥2 yangın)  |  "
             f"Spearman ρ = {rho:.4f}  p = {p:.2e}")

    # Sınıf bazlı medyan yanıt süresi
    class_col = "RVI_class_ssp245_2050"
    grid2["median_rt"] = np.nan
    grid2.loc[idx, "median_rt"] = rt_vals

    classes = sorted(grid2[class_col].unique())
    class_mrt, class_n = [], []
    for cls in classes:
        mask = (grid2[class_col] == cls) & grid2["median_rt"].notna()
        vals = grid2.loc[mask, "median_rt"].values
        class_mrt.append(float(np.median(vals)) if len(vals) > 0 else np.nan)
        class_n.append(int(len(vals)))
        log.info(f"  Class {cls}: medyan_rt={class_mrt[-1]:.1f} dk  "
                 f"n_hücre={class_n[-1]:,}")

    return dict(rho=rho, p=p, classes=classes,
                class_mrt=class_mrt, class_n=class_n,
                n_cells_rt=len(idx))


# ── Yıllık trend ─────────────────────────────────────────────────────────────

def yearly_trend(fires: gpd.GeoDataFrame) -> pd.DataFrame:
    return (fires.groupby("yil")
            .agg(count=("TOPLAM_YANAN_ALAN","size"),
                 total_ha=("TOPLAM_YANAN_ALAN","sum"))
            .reset_index())


# ── Figür ─────────────────────────────────────────────────────────────────────

def make_figure(st: dict, trend: pd.DataFrame, outlier_cap: float,
                rt_stats: dict | None = None):
    fig = plt.figure(figsize=(15, 9))
    gs  = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])  # (a) Yanıt süresi — PRIMARY VALIDATION
    ax2 = fig.add_subplot(gs[0, 1])  # (b) Tüm yangın oranı — bar
    ax3 = fig.add_subplot(gs[0, 2])  # (c) ROC eğrileri
    ax4 = fig.add_subplot(gs[1, 0])  # (d) Yanan alan/hücre — bar
    ax5 = fig.add_subplot(gs[1, 1])  # (e) Büyük yangın oranı — bar
    ax6 = fig.add_subplot(gs[1, 2])  # (f) Yıllık trend

    classes  = st["classes"]
    xlabels  = [CLASS_LABELS[c] for c in classes]
    x        = np.arange(len(classes))
    col_all  = plt.colormaps["YlOrRd"](np.linspace(0.20, 0.90, len(classes)))
    col_lg   = plt.colormaps["Oranges"](np.linspace(0.25, 0.92, len(classes)))
    col_ba   = plt.colormaps["YlOrBr"](np.linspace(0.20, 0.90, len(classes)))

    def bar_panel(ax, values, colors, ylabel, title, baseline=None, fmt=".1f"):
        bars = ax.bar(x, values, color=colors, edgecolor="white",
                      linewidth=0.7, width=0.65, zorder=3)
        if baseline is not None:
            ax.axhline(baseline, color="#555", linestyle="--",
                       linewidth=1.1, label=f"Avg ({baseline:{fmt}})")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(values) * 0.03,
                    f"{val:{fmt}}", ha="center", va="bottom",
                    fontsize=8, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        if baseline is not None:
            ax.legend(fontsize=8, framealpha=0.6)
        ax.set_ylim(0, max(values) * 1.32)

    # ── (a) Yanıt süresi — PRIMARY VALIDATION ────────────────────────────────
    if rt_stats is not None:
        col_rt = plt.colormaps["RdYlGn_r"](np.linspace(0.15, 0.90, len(rt_stats["classes"])))
        rt_p   = "p < 0.0001" if rt_stats["p"] < 0.0001 else f"p = {rt_stats['p']:.4f}"
        bar_panel(ax1, rt_stats["class_mrt"], col_rt,
                  "Median First Response Time (min)",
                  f"(a) Response Time by FACVI Class\nSpearman ρ = {rt_stats['rho']:.3f}  {rt_p}",
                  fmt=".1f")
        # Kalın çerçeve — primary validation
        for spine in ax1.spines.values():
            spine.set_linewidth(1.6)
    else:
        ax1.text(0.5, 0.5, "Response time\ndata unavailable",
                 ha="center", va="center", transform=ax1.transAxes, fontsize=10,
                 color="gray")
        ax1.set_title("(a) First Response Time", fontsize=9.5, fontweight="bold", pad=6)

    # ── (b) Tüm yangın oranı ───────────────────────────────────────────────────
    p_str = "p < 0.0001" if st["p_all"] < 0.0001 else f"p = {st['p_all']:.4f}"
    bar_panel(ax2, st["fire_rates"], col_all,
              f"Fire Rate (%, {YEAR_START}–{YEAR_END})",
              f"(b) All Fires: Rate by FACVI Class\nSpearman ρ = {st['rho_all']:.3f}  {p_str}",
              baseline=st["n_fire"]/st["n_total"]*100)
    # İpucu: ters ilişki beklenen
    ax2.text(0.97, 0.97,
             "Inverse trend expected:\nremote cells = fewer ignitions",
             transform=ax2.transAxes, fontsize=7, ha="right", va="top",
             color="#555555", style="italic",
             bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                       ec="#CCCCCC", alpha=0.85))

    # ── (c) ROC eğrileri ───────────────────────────────────────────────────────
    ax3.plot(st["fpr_all"], st["tpr_all"], color="#e74c3c", linewidth=2,
             label=f"All fires  (AUC = {st['auc_all']:.3f})")
    ax3.plot(st["fpr_lg"],  st["tpr_lg"],  color="#c0392b", linewidth=2,
             linestyle="--", label=f"Large ≥{LARGE_FIRE_THR} ha (AUC = {st['auc_lg']:.3f})")
    ax3.plot([0,1],[0,1], "k:", linewidth=1, alpha=0.5, label="Random (0.500)")
    ax3.fill_between(st["fpr_all"], st["tpr_all"], alpha=0.07, color="#e74c3c")
    ax3.fill_between(st["fpr_lg"],  st["tpr_lg"],  alpha=0.07, color="#c0392b")
    ax3.set_xlabel("False Positive Rate", fontsize=8.5)
    ax3.set_ylabel("True Positive Rate", fontsize=8.5)
    ax3.set_title("(c) ROC Curves — FACVI vs. Fire Occurrence\n"
                  "SSP2-4.5 / 2050", fontsize=9.5, fontweight="bold", pad=6)
    ax3.text(0.05, 0.10, "AUC < 0.5: access-mediated\nignition effect (see text)",
             transform=ax3.transAxes, fontsize=7, ha="left", va="bottom",
             color="#555555", style="italic",
             bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                       ec="#CCCCCC", alpha=0.85))
    ax3.legend(fontsize=8, loc="lower right")
    ax3.set_xlim(0,1); ax3.set_ylim(0,1)
    ax3.spines[["top","right"]].set_visible(False)
    ax3.grid(alpha=0.15, linewidth=0.5)

    # ── (d) Yanan alan/hücre (outlier-capped) ─────────────────────────────────
    p_ba = "p < 0.0001" if st["p_ba"] < 0.0001 else f"p = {st['p_ba']:.4f}"
    bar_panel(ax4, st["mean_ba"], col_ba,
              f"Mean Burned Area per Cell (ha)\n[outlier cap: ≤{outlier_cap:.0f} ha/fire]",
              f"(d) Mean Burned Area by FACVI Class\nSpearman ρ = {st['rho_ba']:.3f}  {p_ba}",
              fmt=".3f")

    # ── (e) Büyük yangın oranı ─────────────────────────────────────────────────
    bar_panel(ax5, st["lg_rates"], col_lg,
              f"Large Fire Rate (%, ≥{LARGE_FIRE_THR} ha)",
              f"(e) Large Fires (≥{LARGE_FIRE_THR} ha) by FACVI Class\nAUC = {st['auc_lg']:.3f}",
              baseline=st["n_large"]/st["n_total"]*100,
              fmt=".2f")

    # ── (f) Yıllık trend ───────────────────────────────────────────────────────
    yrs   = trend["yil"].values.astype(int)
    cnt   = trend["count"].values
    ha    = trend["total_ha"].values
    c_cnt = "#3498db"
    c_ha  = "#e67e22"
    ax6b  = ax6.twinx()

    bars6 = ax6.bar(yrs, cnt, color=c_cnt, alpha=0.75,
                    width=0.55, label="Fire count", zorder=3)
    ax6b.plot(yrs, ha, color=c_ha, marker="o", linewidth=2,
              markersize=5, label="Total burned area (ha)", zorder=4)

    for bar, val in zip(bars6, cnt):
        ax6.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(cnt)*0.015,
                 f"{val:,}", ha="center", va="bottom", fontsize=6.5)

    ax6.set_xticks(yrs); ax6.set_xticklabels(yrs, fontsize=7.5, rotation=35)
    ax6.set_ylabel("Number of Fire Events", fontsize=8.5, color=c_cnt)
    ax6b.set_ylabel("Total Burned Area (ha)", fontsize=8.5, color=c_ha)
    ax6.tick_params(axis="y", labelcolor=c_cnt)
    ax6b.tick_params(axis="y", labelcolor=c_ha)
    ax6b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
    ax6.set_title(f"(f) Annual Fire Trend ({YEAR_START}–{YEAR_END})",
                  fontsize=9.5, fontweight="bold", pad=6)
    ax6.spines[["top"]].set_visible(False)

    lines1, labels1 = ax6.get_legend_handles_labels()
    lines2, labels2 = ax6b.get_legend_handles_labels()
    ax6.legend(lines1+lines2, labels1+labels2, fontsize=7.5, loc="upper left")

    plt.suptitle(
        f"Operational Evaluation of FACVI Using GDF Fire Records ({YEAR_START}–{YEAR_END})\n"
        f"Türkiye Forest-Access Grid | GDF Fire Database",
        fontsize=11.5, fontweight="bold", y=1.01
    )

    out = OUTPUT_DIR / "Figure 9.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"\n✓ Figür kaydedildi: {out}")


# ── CSV çıktısı ───────────────────────────────────────────────────────────────

def save_csv(st: dict, rt_stats: dict | None = None):
    d = {
        "facvi_class":    st["classes"],
        "class_label":    [CLASS_LABELS[c].replace("\n"," ") for c in st["classes"]],
        "n_cells":        st["n_cells"],
        "fire_rate_pct":  [round(v,3) for v in st["fire_rates"]],
        "large_rate_pct": [round(v,3) for v in st["lg_rates"]],
        "mean_ba_ha":     [round(v,4) for v in st["mean_ba"]],
        "spearman_rho_count": st["rho_all"],
        "spearman_p_count":   st["p_all"],
        "spearman_rho_ba":    st["rho_ba"],
        "spearman_p_ba":      st["p_ba"],
        "auc_all_fires":      st["auc_all"],
        "auc_large_fires":    st["auc_lg"],
    }
    if rt_stats is not None:
        d["median_response_time_min"] = [round(v,1) for v in rt_stats["class_mrt"]]
        d["n_cells_with_rt"]          = rt_stats["class_n"]
        d["spearman_rho_rt"]          = rt_stats["rho"]
        d["spearman_p_rt"]            = rt_stats["p"]

    df   = pd.DataFrame(d)
    path = OUTPUT_DIR / "validation_fire.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log.info(f"✓ CSV kaydedildi: {path}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    if not RVI_FILE.exists():
        raise FileNotFoundError(f"Önce 05 çalıştırın: {RVI_FILE}")

    log.info(f"[YÜKLE] {RVI_FILE}")
    grid = gpd.read_file(RVI_FILE, engine="pyogrio")
    log.info(f"  {len(grid):,} hücre  |  CRS: {grid.crs}")

    log.info("\n[OGM] Yangın noktaları yükleniyor...")
    fires = load_ogm_fires(grid.crs)
    log.info(f"  Yangın noktası: {len(fires):,}  ({YEAR_START}–{YEAR_END})")

    outlier_cap = get_outlier_cap(fires)

    log.info("\n[SPATIAL JOIN] Grid hücrelerine atanıyor...")
    grid = assign_fires_to_grid(grid, fires, outlier_cap)

    log.info("\n[İSTATİSTİK] Doğrulama metrikleri hesaplanıyor...")
    stats = compute_stats(grid)

    log.info("\n[RT] İlk müdahale süresi yükleniyor...")
    rt_fires = load_response_times(grid.crs)
    log.info(f"  Yanıt süresi kaydı: {len(rt_fires):,}  (1–{RT_MAX_MIN} dk)")

    log.info("\n[RT] Hücre-FACVI korelasyonu hesaplanıyor...")
    rt_stats = compute_response_time_stats(grid, rt_fires)

    log.info("\n[TREND] Yıllık trend hesaplanıyor...")
    trend = yearly_trend(fires)

    log.info("\n[FİGÜR] Üretiliyor...")
    make_figure(stats, trend, outlier_cap, rt_stats=rt_stats)

    save_csv(stats, rt_stats=rt_stats)

    log.info("\n" + "="*60)
    log.info(f"Yangın doğrulaması tamamlandı.")
    log.info(f"  Tüm yangınlar   AUC = {stats['auc_all']:.4f} | ρ = {stats['rho_all']:.4f}")
    log.info(f"  Büyük (≥{LARGE_FIRE_THR} ha) AUC = {stats['auc_lg']:.4f}")
    log.info(f"  Yanan alan/hüc  ρ   = {stats['rho_ba']:.4f}")
    log.info(f"  Yanıt süresi    ρ   = {rt_stats['rho']:.4f}  p = {rt_stats['p']:.2e}")
    log.info("="*60)


if __name__ == "__main__":
    main()
