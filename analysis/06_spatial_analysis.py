"""
RVI Pipeline — Adım 6: Uzamsal Otokorelasyon ve Görselleştirme
===============================================================
Moran's I ve LISA (Local Indicators of Spatial Association) analizi.
4 senaryo için RVI haritaları ve karşılaştırmalı figürler üretir.

Çıktılar:
  - outputs/moran_results.csv      — Global Moran's I tablosu
  - outputs/lisa_{scenario}.gpkg   — LISA cluster haritaları
  - outputs/fig_rvi_maps.png       — 4 senaryo harita paneli
  - outputs/fig_weights.png        — Entropi ağırlık grafiği
  - outputs/fig_regional.png       — Bölgesel RVI karşılaştırması
"""

import os
import matplotlib
matplotlib.use("Agg")  # headless backend — crash önleme

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from pathlib import Path
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR    = Path("data")
OUTPUT_DIR  = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_RVI        = DATA_DIR / "turkey_rvi_all_scenarios.gpkg"
INPUT_WEIGHTS    = DATA_DIR / "entropy_weights.csv"
ECOREGION_FILE   = DATA_DIR / "ecoregions_turkey.gpkg"
MIN_ECO_CELLS    = 500   # bu sayının altındaki ekorejyonlar figürde atlanır

SCENARIOS = ["ssp245_2050", "ssp245_2100", "ssp585_2050", "ssp585_2100"]
SCENARIO_LABELS = {
    "ssp245_2050": "SSP2-4.5 / 2050",
    "ssp245_2100": "SSP2-4.5 / 2100",
    "ssp585_2050": "SSP5-8.5 / 2050",
    "ssp585_2100": "SSP5-8.5 / 2100",
}

# Risk renk paleti (beyaz → kırmızı)
RISK_CMAP = "YlOrRd"


# ── Global Moran's I ──────────────────────────────────────────────────────────

def compute_global_moran(grid: gpd.GeoDataFrame, scenario: str) -> dict:
    """
    Global Moran's I istatistiği — uzamsal otokorelasyon.
    libpysal + esda kullanır.

    Not: KNN ağırlık matrisi kullanılır (k=8). Queen komşuluk
    rastgele örneklemede geçersiz sonuç verir (I > 1 mümkün).
    """
    try:
        from libpysal.weights import KNN
        from esda.moran import Moran

        col = f"RVI_{scenario}"
        log.info(f"  [{scenario}] Moran's I hesaplanıyor...")

        grid_proj = grid.to_crs("EPSG:32636")

        # Tüm hücreler, KNN (k=8), 999 permütasyon
        w = KNN.from_dataframe(grid_proj, k=8, silence_warnings=True)
        w.transform = "R"  # Row standardizasyon

        np.random.seed(42)
        mi = Moran(grid_proj[col].values, w, permutations=999)

        result = {
            "scenario":     scenario,
            "moran_I":      mi.I,
            "expected_I":   mi.EI,
            "variance":     mi.VI_norm,
            "z_score":      mi.z_norm,
            "p_value":      mi.p_sim,
            "n_sample":     len(grid_proj),
            "interpretation": (
                "Güçlü pozitif kümelenme" if mi.I > 0.3 and mi.p_sim < 0.05
                else "Zayıf kümelenme" if mi.I > 0 and mi.p_sim < 0.05
                else "Rastgele dağılım"
            )
        }

        log.info(f"    I={mi.I:.4f}, z={mi.z_norm:.2f}, p_sim={mi.p_sim:.4f}")
        return result

    except Exception as e:
        log.error(f"  [{scenario}] Moran hatası: {e}")
        return {"scenario": scenario, "error": str(e)}


def compute_lisa(grid: gpd.GeoDataFrame, scenario: str) -> gpd.GeoDataFrame:
    """
    LISA (Local Moran's I) — hotspot/coldspot tespiti.
    KNN (k=8) ağırlık matrisi kullanılır.
    """
    try:
        from libpysal.weights import KNN
        from esda.moran import Moran_Local

        col = f"RVI_{scenario}"
        grid_proj = grid.to_crs("EPSG:32636")

        log.info(f"  LISA: {len(grid_proj):,} hücre (tam), 999 permütasyon")
        w = KNN.from_dataframe(grid_proj, k=8, silence_warnings=True)
        w.transform = "R"

        y = grid_proj[col].values
        lisa = Moran_Local(y, w, permutations=999, seed=42, n_jobs=-1)

        # LISA küme tipleri (α = 0.05)
        sig = lisa.p_sim < 0.05
        grid_proj[f"lisa_q_{scenario}"] = lisa.q            # Quadrant (1-4)
        grid_proj[f"lisa_sig_{scenario}"] = sig.astype(int)

        # Cluster tipi etiketi
        cluster_map = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
        grid_proj[f"lisa_cluster_{scenario}"] = np.where(
            sig,
            pd.Series(lisa.q).map(cluster_map),
            "NS"
        )

        cluster_counts = pd.Series(grid_proj[f"lisa_cluster_{scenario}"]).value_counts()
        log.info(f"  [{scenario}] LISA dağılımı:")
        for cluster_type, count in cluster_counts.items():
            log.info(f"    {cluster_type}: {count:,} hücre")

        return grid_proj

    except Exception as e:
        log.error(f"  LISA hatası: {e}")
        return grid


# ── Görselleştirme ────────────────────────────────────────────────────────────

def _grid_to_raster(grid: gpd.GeoDataFrame, col: str, res: float = 0.009):
    """
    863k hücreli vektör grid'i 2D numpy array'e çevirir.
    Poliqon geometrisi yerine centroid koordinatları kullanır — hafıza verimli.
    res: derece cinsinden hücre boyutu (~1km)
    """
    centroids = grid.geometry.centroid
    lons = centroids.x.values
    lats = centroids.y.values
    vals = grid[col].values.astype(float)

    lon_min, lon_max = lons.min(), lons.max()
    lat_min, lat_max = lats.min(), lats.max()

    n_cols = int(np.round((lon_max - lon_min) / res)) + 1
    n_rows = int(np.round((lat_max - lat_min) / res)) + 1

    col_idx = np.round((lons - lon_min) / res).astype(int)
    row_idx = np.round((lat_max - lats) / res).astype(int)

    # Sınır kontrolü
    col_idx = np.clip(col_idx, 0, n_cols - 1)
    row_idx = np.clip(row_idx, 0, n_rows - 1)

    raster = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    raster[row_idx, col_idx] = vals

    extent = [lon_min - res/2, lon_max + res/2,
              lat_min - res/2, lat_max + res/2]
    return raster, extent


def plot_rvi_maps(grid: gpd.GeoDataFrame,
                  eco: gpd.GeoDataFrame | None = None):
    """
    4-panel FACVI map (2×2) with RESOLVE ecoregion boundaries.
    Pre-computes rasters before plt.subplots to avoid memory conflicts.
    """
    SC_LABELS = {
        "ssp245_2050": "SSP2-4.5 / 2050",
        "ssp245_2100": "SSP2-4.5 / 2100",
        "ssp585_2050": "SSP5-8.5 / 2050",
        "ssp585_2100": "SSP5-8.5 / 2100",
    }
    # Pre-compute rasters BEFORE opening any figure
    rasters = {}
    for scenario in SCENARIOS:
        col = f"RVI_{scenario}"
        if col in grid.columns:
            rasters[scenario] = _grid_to_raster(grid, col)

    # Global high-risk threshold (SSP5-8.5/2100 P80) — consistent across panels
    ref_raster = rasters.get("ssp585_2100", (None, None))[0]
    global_p80 = float(np.nanpercentile(grid["RVI_ssp585_2100"].values, 80))

    cmap = plt.colormaps["YlOrRd"].copy()
    cmap.set_bad(color="#d4d4d4")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8),
                             gridspec_kw={"hspace": 0.28, "wspace": 0.1})
    axes = axes.flatten()

    for i, scenario in enumerate(SCENARIOS):
        ax = axes[i]
        if scenario not in rasters:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=12)
            continue

        raster, extent = rasters[scenario]
        im = ax.imshow(
            raster, cmap=cmap, vmin=0, vmax=0.5,
            extent=extent, origin="upper", aspect="auto",
            interpolation="nearest",
        )
        # Ecoregion boundaries
        if eco is not None:
            eco.boundary.plot(ax=ax, color="white", linewidth=0.9,
                              alpha=0.55, zorder=3)

        # Panel label (a, b, c, d) top-left
        panel_lbl = chr(ord("a") + i)
        ax.text(0.015, 0.975, f"({panel_lbl})",
                transform=ax.transAxes, fontsize=12, fontweight="bold",
                va="top", color="white",
                bbox=dict(facecolor="none", edgecolor="none"))

        ax.set_title(SC_LABELS[scenario], fontsize=12, fontweight="bold", pad=6)
        if i >= 2:
            ax.set_xlabel("Longitude (°)", fontsize=10)
        if i % 2 == 0:
            ax.set_ylabel("Latitude (°)", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.set_xlim(25.5, 45.0)
        ax.set_ylim(35.3, 42.5)

        # Stats box — consistent threshold across panels
        mean_v      = float(np.nanmean(grid[f"RVI_{scenario}"].values))
        forest_vals = raster[np.isfinite(raster)]
        hi_pct      = float((grid[f"RVI_{scenario}"].values > global_p80).mean() * 100)
        ax.text(
            0.015, 0.035,
            f"Mean FACVI: {mean_v:.3f}\nAbove P80: {hi_pct:.1f}%",
            transform=ax.transAxes, fontsize=9, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="none", alpha=0.80),
            zorder=6,
        )

    # Single shared colorbar below all four panels
    fig.subplots_adjust(bottom=0.12, hspace=0.28, wspace=0.1)
    cbar_ax = fig.add_axes([0.25, 0.05, 0.50, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=0.5))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", label="FACVI score")
    cb.ax.tick_params(labelsize=9)

    fig.suptitle(
        "Forest Access Climate Vulnerability Index (FACVI) across CMIP6 SSP Scenarios\n"
        "Türkiye Forest-Access Domain — RESOLVE Ecoregion Boundaries Shown",
        fontsize=14, fontweight="bold", y=1.005,
    )
    out_path = OUTPUT_DIR / "Figure 4.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ FACVI maps saved: {out_path}")


def plot_entropy_weights(weights_df: pd.DataFrame):
    """
    Publication-quality entropy weight lollipop chart.
    Left: per-variable weights (mean ± range across 4 scenarios), full names.
    Right: dimension-level stacked bar showing scenario stability.
    """
    VAR_LABELS = {
        "C1": "ΔMean Temperature (C1)",
        "C2": "ΔAnnual Precipitation (C2)",
        "C3": "ΔMax-Month Temperature (C3)",
        "C4": "ΔPrecip. Seasonality (C4)",
        "S1": "Terrain Slope (S1)",
        "S2": "Topographic Wetness Index (S2)",
        "S3": "Soil Erodibility — K-factor (S3)",
        "S4": "Veg. Cover / NDVI inv. (S4)",
        "S5": "Snow Cover Days (S5)",
        "N1": "Road Density (N1)",
        "N2": "Road Surface Quality (N2)",
        "N3": "Drainage Proximity (N3)",
        "N4": "Fire Watchtower Dist. (N4)",
        "N5": "Fire Mgmt. Centre Dist. (N5)",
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

    # Override dimension column from DIM_MAP (fills any NaN from older CSV)
    weights_df = weights_df.copy()
    weights_df["dimension"] = weights_df["variable"].map(DIM_MAP)

    pivot = weights_df.pivot_table(
        index="variable", columns="scenario", values="weight_pct"
    )
    pivot["mean"]  = pivot[SCENARIOS].mean(axis=1)
    pivot["lo"]    = pivot[SCENARIOS].min(axis=1)
    pivot["hi"]    = pivot[SCENARIOS].max(axis=1)
    pivot = pivot.sort_values("mean", ascending=True)

    fig, (ax_lol, ax_dim) = plt.subplots(
        1, 2, figsize=(11, 4.5),
        gridspec_kw={"width_ratios": [2.2, 1]},
    )

    # ── Left: lollipop chart ─────────────────────────────────────────────────
    y_pos  = np.arange(len(pivot))
    labels = [VAR_LABELS.get(v, v) for v in pivot.index]
    clrs   = [DIM_COLORS[DIM_MAP[v]] for v in pivot.index]

    # Horizontal error bars (range across scenarios)
    ax_lol.hlines(y_pos, pivot["lo"], pivot["hi"],
                  color=[c for c in clrs], linewidth=1.5, alpha=0.35)
    # Mean dots
    ax_lol.scatter(pivot["mean"], y_pos, color=clrs, s=80, zorder=4)
    # Stem lines to y-axis
    ax_lol.hlines(y_pos, 0, pivot["lo"],
                  color=[c for c in clrs], linewidth=0.6, alpha=0.2, linestyle=":")

    # Weight value labels
    for i, (_, row) in enumerate(pivot.iterrows()):
        mean_val = row["mean"]
        lbl = "<0.1%" if mean_val < 0.05 else f"{mean_val:.1f}%"
        ax_lol.text(row["hi"] + 0.3, i, lbl,
                    va="center", fontsize=11, color="#333")

    ax_lol.set_yticks(y_pos)
    ax_lol.set_yticklabels(labels, fontsize=11)
    ax_lol.axvline(x=100/14, color="#888", linestyle="--", linewidth=1,
                   alpha=0.6, label=f"Equal weight ({100/14:.1f}%)")
    ax_lol.set_xlabel("Entropy Weight (%)", fontsize=12)
    ax_lol.set_title("Variable Weights by Entropy Method\n"
                      "(dot = mean; bar = range across scenarios)",
                      fontsize=12, fontweight="bold", pad=8)
    ax_lol.set_xlim(0, pivot["hi"].max() + 4)
    ax_lol.grid(axis="x", alpha=0.25)
    ax_lol.tick_params(left=False)
    ax_lol.spines[["top","right","left"]].set_visible(False)

    # Dimension legend
    patches = [mpatches.Patch(color=c, label=d) for d, c in DIM_COLORS.items()]
    ax_lol.legend(handles=patches, loc="lower right", fontsize=11,
                  framealpha=0.8, edgecolor="none")

    # ── Right: dimension-level stacked bar by scenario ────────────────────────
    dim_sc = (weights_df.groupby(["scenario","dimension"])["weight_pct"]
              .sum().unstack("dimension"))
    dim_sc = dim_sc[["Climate","Physical","Network"]]
    SC_SHORT = {
        "ssp245_2050": "SSP2-4.5\n2050",
        "ssp245_2100": "SSP2-4.5\n2100",
        "ssp585_2050": "SSP5-8.5\n2050",
        "ssp585_2100": "SSP5-8.5\n2100",
    }
    dim_sc.index = [SC_SHORT[s] for s in dim_sc.index]

    bottom = np.zeros(len(dim_sc))
    for dim in ["Climate","Physical","Network"]:
        vals = dim_sc[dim].values
        bars = ax_dim.bar(range(len(dim_sc)), vals, bottom=bottom,
                          color=DIM_COLORS[dim], label=dim,
                          edgecolor="white", linewidth=0.8, width=0.6)
        # Label inside bar
        for j, (v, b) in enumerate(zip(vals, bottom)):
            if v > 3:
                ax_dim.text(j, b + v/2, f"{v:.0f}%",
                            ha="center", va="center",
                            fontsize=11, color="white", fontweight="bold")
        bottom += vals

    ax_dim.set_xticks(range(len(dim_sc)))
    ax_dim.set_xticklabels(dim_sc.index, fontsize=9, rotation=15, ha='center')
    ax_dim.set_ylabel("Cumulative Weight (%)", fontsize=12)
    ax_dim.set_ylim(0, 100)
    ax_dim.set_title("Dimension Contribution\nby Scenario-Horizon", fontsize=13, fontweight="bold")
    ax_dim.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)
    ax_dim.spines[["top","right"]].set_visible(False)
    ax_dim.grid(axis="y", alpha=0.25)
    ax_dim.tick_params(bottom=False)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "Figure 3.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Weight chart saved: {out_path}")


def plot_scenario_comparison(grid: gpd.GeoDataFrame,
                             eco: gpd.GeoDataFrame | None = None):
    """
    3-panel scenario comparison figure:
    (a) Violin plots — FACVI distribution for all 4 scenarios
    (b) ΔFACVI raster — SSP5-8.5/2100 minus SSP2-4.5/2050 (where is change largest?)
    (c) High-risk fraction shift — stacked bar showing low/mid/high FACVI share per scenario
    """
    col_ref  = "RVI_ssp245_2050"
    col_high = "RVI_ssp585_2100"
    if col_ref not in grid.columns or col_high not in grid.columns:
        log.warning("  Senaryo karşılaştırması için sütunlar eksik, atlandı.")
        return

    # Pre-compute delta raster BEFORE any figure
    delta_vals = grid[col_high].values - grid[col_ref].values
    grid_tmp = grid.copy()
    grid_tmp["_delta"] = delta_vals
    delta_raster, extent = _grid_to_raster(grid_tmp, "_delta")

    SC_COLORS = {
        "ssp245_2050": "#5b9bd5",
        "ssp245_2100": "#1a5276",
        "ssp585_2050": "#e57373",
        "ssp585_2100": "#b71c1c",
    }
    SC_SHORT = {
        "ssp245_2050": "SSP2-4.5\n2050",
        "ssp245_2100": "SSP2-4.5\n2100",
        "ssp585_2050": "SSP5-8.5\n2050",
        "ssp585_2100": "SSP5-8.5\n2100",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 5),
                             gridspec_kw={"width_ratios": [1.1, 1.6, 0.9]})
    ax_viol, ax_delta, ax_bar = axes

    # ── (a) Violin plots ─────────────────────────────────────────────────────
    rvi_arrays = [grid[f"RVI_{s}"].values for s in SCENARIOS if f"RVI_{s}" in grid.columns]
    valid_sc   = [s for s in SCENARIOS if f"RVI_{s}" in grid.columns]

    parts = ax_viol.violinplot(
        rvi_arrays,
        positions=range(len(valid_sc)),
        widths=0.65,
        showmedians=True,
        showextrema=False,
    )
    for i, (pc, sc) in enumerate(zip(parts["bodies"], valid_sc)):
        pc.set_facecolor(SC_COLORS[sc])
        pc.set_alpha(0.75)
        pc.set_edgecolor("none")
    parts["cmedians"].set_color("white")
    parts["cmedians"].set_linewidth(2)

    # IQR overlay as thin lines
    for i, arr in enumerate(rvi_arrays):
        q25, q75 = np.nanpercentile(arr, [25, 75])
        ax_viol.vlines(i, q25, q75, color="white", linewidth=5, alpha=0.4)

    # Global P80 threshold
    p80 = float(np.nanpercentile(grid[col_high].values, 80))
    ax_viol.axhline(p80, color="#c0392b", linestyle="--", linewidth=1.2,
                    label=f"Upper-tail P80 threshold ({p80:.2f})", alpha=0.8)

    ax_viol.set_xticks(range(len(valid_sc)))
    ax_viol.set_xticklabels([SC_SHORT[s] for s in valid_sc], fontsize=10)
    ax_viol.set_ylabel("FACVI Score", fontsize=11)
    ax_viol.set_ylim(0, 0.55)
    ax_viol.set_title("(a) FACVI Distribution\nby Scenario-Horizon", fontsize=12, fontweight="bold")
    ax_viol.legend(fontsize=9, loc="upper left", framealpha=0.8, edgecolor="none")
    ax_viol.grid(axis="y", alpha=0.25)
    ax_viol.spines[["top","right"]].set_visible(False)

    # ── (b) Delta FACVI raster ────────────────────────────────────────────────
    abs_max = max(abs(float(np.nanpercentile(delta_raster, 2))),
                  abs(float(np.nanpercentile(delta_raster, 98))))
    abs_max = min(abs_max, 0.4)  # cap at 0.4 for readability

    cmap_div = plt.colormaps["RdYlBu_r"].copy()
    cmap_div.set_bad(color="#d4d4d4")
    im = ax_delta.imshow(
        delta_raster, cmap=cmap_div,
        vmin=-abs_max, vmax=abs_max,
        extent=extent, origin="upper", aspect="auto",
        interpolation="nearest",
    )
    cb = fig.colorbar(im, ax=ax_delta, shrink=0.6, pad=0.18,
                      orientation="horizontal",
                      label="ΔFACVI (SSP5-8.5/2100 − SSP2-4.5/2050)")
    cb.ax.tick_params(labelsize=9)

    if eco is not None:
        eco.boundary.plot(ax=ax_delta, color="white", linewidth=0.7,
                          alpha=0.5, zorder=3)

    ax_delta.set_xlim(25.5, 45.0)
    ax_delta.set_ylim(35.3, 42.5)
    ax_delta.set_xlabel("Longitude (°)", fontsize=10)
    ax_delta.set_ylabel("Latitude (°)", fontsize=10)
    ax_delta.tick_params(labelsize=9)
    ax_delta.set_title("(b) ΔFACVI Change Map\nSSP5-8.5/2100 vs. SSP2-4.5/2050",
                        fontsize=12, fontweight="bold")

    mean_delta = float(np.nanmean(delta_raster))
    ax_delta.text(
        0.015, 0.035, f"Mean Δ: +{mean_delta:.3f}",
        transform=ax_delta.transAxes, fontsize=9, va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="none", alpha=0.85), zorder=6,
    )

    # ── (c) Risk-tier stacked bars ────────────────────────────────────────────
    # Referans senaryodan (SSP2-4.5/2050) sabit eşikler: p33 ve p67
    # Bu eşikler tüm senaryolara uygulanır → kaç hücrenin daha yüksek
    # risk kategorisine taşındığı görülür
    ref_arr   = grid[f"RVI_{SCENARIOS[0]}"].values
    t_lo      = float(np.percentile(ref_arr, 33))   # alt sınır (≈P33)
    t_hi      = float(np.percentile(ref_arr, 67))   # üst sınır (≈P67)
    thresholds = [0.0, t_lo, t_hi, 1.01]
    tier_labels = [f"Low (< {t_lo:.2f})",
                   f"Moderate ({t_lo:.2f}–{t_hi:.2f})",
                   f"High (> {t_hi:.2f})"]
    tier_colors = ["#5b9bd5", "#f0ad4e", "#c0392b"]

    tier_data = []
    for sc in valid_sc:
        arr = grid[f"RVI_{sc}"].values
        n   = len(arr)
        pcts = []
        for lo, hi in zip(thresholds[:-1], thresholds[1:]):
            pcts.append(float(np.sum((arr >= lo) & (arr < hi)) / n * 100))
        tier_data.append(pcts)

    bottoms = np.zeros(len(valid_sc))
    for t_i, (tlbl, tclr) in enumerate(zip(tier_labels, tier_colors)):
        vals = [td[t_i] for td in tier_data]
        ax_bar.bar(range(len(valid_sc)), vals, bottom=bottoms,
                   color=tclr, label=tlbl,
                   edgecolor="white", linewidth=0.8, width=0.6)
        for j, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 5:
                ax_bar.text(j, b + v/2, f"{v:.0f}%",
                            ha="center", va="center",
                            fontsize=11, color="white", fontweight="bold")
        bottoms += np.array(vals)

    ax_bar.set_xticks(range(len(valid_sc)))
    ax_bar.set_xticklabels([SC_SHORT[s] for s in valid_sc], fontsize=10)
    ax_bar.set_ylabel("Forest-access cells (%)", fontsize=11)
    ax_bar.set_ylim(0, 100)
    ax_bar.set_title("(c) Risk-Tier Composition\nby Scenario-Horizon", fontsize=12, fontweight="bold")
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=9, frameon=False)
    ax_bar.spines[["top","right"]].set_visible(False)
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.tick_params(bottom=False)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "Figure 5.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Scenario comparison saved: {out_path}")


# ── Ekorejyon bazlı bölgesel analiz ─────────────────────────────────────────

def _load_ecoregions() -> gpd.GeoDataFrame | None:
    """RESOLVE 2017 ekorejyonlarını yükler."""
    if not ECOREGION_FILE.exists():
        log.warning(f"  Ekorejyon dosyası bulunamadı: {ECOREGION_FILE}")
        log.warning("  Önce scripts/00d_ecoregion_prep.py çalıştırın.")
        return None
    eco = gpd.read_file(ECOREGION_FILE)
    if eco.crs is None or eco.crs.to_epsg() != 4326:
        eco = eco.set_crs("EPSG:4326") if eco.crs is None else eco.to_crs("EPSG:4326")
    return eco


def _assign_ecoregions(grid: gpd.GeoDataFrame,
                       eco: gpd.GeoDataFrame) -> pd.Series:
    """
    Spatial join: her grid hücresine ECO_NAME atar.
    Hız için centroid kullanır; sınırda kalan hücreler 'nearest' ile çözülür.
    """
    centroids = grid.copy()
    centroids.geometry = grid.geometry.centroid

    joined = gpd.sjoin(
        centroids[["geometry"]],
        eco[["ECO_NAME", "ECO_SHORT", "geometry"]],
        how="left",
        predicate="within",
    )
    # Tekrarlı index varsa ilkini al
    joined = joined[~joined.index.duplicated(keep="first")]

    # within ile eşleşemeyen hücreler (kıyı kenarı) → nearest ile doldur
    unmatched = joined["ECO_NAME"].isna()
    if unmatched.any():
        nn = gpd.sjoin_nearest(
            centroids[unmatched][["geometry"]],
            eco[["ECO_NAME", "ECO_SHORT", "geometry"]],
            how="left",
        )
        nn = nn[~nn.index.duplicated(keep="first")]
        joined.loc[unmatched, "ECO_NAME"]  = nn["ECO_NAME"]
        joined.loc[unmatched, "ECO_SHORT"] = nn["ECO_SHORT"]

    return joined["ECO_NAME"]


def _eco_summary_for_scenario(grid: gpd.GeoDataFrame,
                               eco_labels: pd.Series,
                               scenario: str,
                               global_p80: float) -> list[dict]:
    """Tek senaryo için ekorejyon bazlı RVI istatistikleri."""
    rvi_col = f"RVI_{scenario}"
    if rvi_col not in grid.columns:
        return []
    rvi = grid[rvi_col].values
    rows = []
    for eco_name in eco_labels.dropna().unique():
        mask = (eco_labels == eco_name).values
        if mask.sum() < MIN_ECO_CELLS:
            continue
        rv = rvi[mask]
        rows.append({
            "ecoregion": eco_name,
            "senaryo":   scenario,
            "n_hucre":   int(mask.sum()),
            "rvi_mean":  float(np.nanmean(rv)),
            "rvi_std":   float(np.nanstd(rv)),
            "rvi_p75":   float(np.nanpercentile(rv, 75)),
            "rvi_p95":   float(np.nanpercentile(rv, 95)),
            "pct_high":  float((rv > global_p80).mean() * 100),
        })
    return rows


def compute_eco_hotspots(grid: gpd.GeoDataFrame,
                         eco: gpd.GeoDataFrame) -> pd.DataFrame | None:
    """SSP5-8.5/2100 için ekorejyon bazlı RVI özeti."""
    scenario = "ssp585_2100"
    rvi_col  = f"RVI_{scenario}"
    if rvi_col not in grid.columns:
        log.warning(f"  {rvi_col} bulunamadı.")
        return None

    log.info("  Ekorejyon ataması yapılıyor (spatial join)...")
    eco_labels = _assign_ecoregions(grid, eco)
    global_p80 = float(np.nanpercentile(grid[rvi_col].values, 80))
    rows = _eco_summary_for_scenario(grid, eco_labels, scenario, global_p80)
    if not rows:
        return None

    df = pd.DataFrame(rows).sort_values("rvi_mean", ascending=False).reset_index(drop=True)

    log.info(f"\n  Ekorejyon RVI Özeti (SSP5-8.5/2100, ≥{MIN_ECO_CELLS} hücre):")
    log.info(f"  {'Ekorejyon':45s} {'N':>7s} {'Mean':>7s} {'P95':>7s} {'Yüksek%':>8s}")
    log.info("  " + "-" * 75)
    for _, r in df.iterrows():
        log.info(f"  {r['ecoregion']:45s} {r['n_hucre']:7,} {r['rvi_mean']:7.4f} "
                 f"{r['rvi_p95']:7.4f} {r['pct_high']:8.1f}%")
    return df


def compute_eco_scenarios(grid: gpd.GeoDataFrame,
                          eco: gpd.GeoDataFrame) -> pd.DataFrame | None:
    """4 senaryo × ekorejyon RVI özeti — uzun format."""
    ref_col = "RVI_ssp585_2100"
    if ref_col not in grid.columns:
        return None

    eco_labels = _assign_ecoregions(grid, eco)
    global_p80 = float(np.nanpercentile(grid[ref_col].values, 80))

    rows = []
    for scenario in SCENARIOS:
        rows.extend(_eco_summary_for_scenario(grid, eco_labels, scenario, global_p80))
    return pd.DataFrame(rows) if rows else None


def _eco_short_map(eco: gpd.GeoDataFrame) -> dict:
    """ECO_NAME → ECO_SHORT eşleme sözlüğü."""
    return dict(zip(eco["ECO_NAME"], eco["ECO_SHORT"]))


def plot_eco_map(grid: gpd.GeoDataFrame,
                 eco: gpd.GeoDataFrame,
                 summary_df: pd.DataFrame):
    """
    2-panel ekorejyon haritası:
    Sol: SSP5-8.5/2100 RVI raster + gerçek ekorejyon poligon sınırları
    Sağ: Ekorejyon bazlı mean RVI bar grafiği (±std)
    """
    rvi_col = "RVI_ssp585_2100"
    if rvi_col not in grid.columns:
        return

    short_map = _eco_short_map(eco)
    raster, extent = _grid_to_raster(grid, rvi_col)

    # Renk paleti — SSP5-8.5/2100 RVI'ya göre sıralı
    N = len(summary_df)
    palette = plt.colormaps["tab20"](np.linspace(0, 1, max(N, 2)))
    color_map = {r["ecoregion"]: palette[i] for i, r in summary_df.iterrows()}

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(14, 5.5),
        gridspec_kw={"width_ratios": [2.4, 1]},
    )

    # ── Sol: RVI raster ──────────────────────────────────────────────────────
    cmap_rvi = plt.colormaps["YlOrRd"].copy()
    cmap_rvi.set_bad(color="#e0e0e0")
    im = ax_map.imshow(
        raster, cmap=cmap_rvi, vmin=0, vmax=0.5,
        extent=extent, origin="upper", aspect="auto",
        interpolation="nearest", alpha=0.82,
    )
    cb = fig.colorbar(im, ax=ax_map, shrink=0.65, pad=0.01,
                 orientation="vertical", label="FACVI score (SSP5-8.5/2100)")
    cb.ax.tick_params(labelsize=11)
    cb.set_label("FACVI score (SSP5-8.5/2100)", fontsize=12)

    # Ekorejyon sınırları — geopandas ile çiz (MultiPolygon uyumlu)
    eco_plot = eco[eco["ECO_NAME"].isin(summary_df["ecoregion"])].copy()

    # Beyaz gölge sınırı
    eco_plot.boundary.plot(ax=ax_map, color="white", linewidth=2.0, alpha=0.5, zorder=3)

    # Her ekorejyon için renkli sınır
    for eco_name, clr in color_map.items():
        sub = eco_plot[eco_plot["ECO_NAME"] == eco_name]
        if len(sub):
            sub.boundary.plot(ax=ax_map, color=[tuple(clr)], linewidth=1.4, zorder=4)

    # Centroid etiketleri
    for _, row in eco_plot.drop_duplicates(subset="ECO_NAME").iterrows():
        clr = color_map.get(row["ECO_NAME"], np.array([0.5, 0.5, 0.5, 1.0]))
        cx = row.geometry.centroid.x
        cy = row.geometry.centroid.y
        s = summary_df[summary_df["ecoregion"] == row["ECO_NAME"]]
        if len(s):
            short = short_map.get(row["ECO_NAME"], row["ECO_NAME"][:15])
            mean_v = s.iloc[0]["rvi_mean"]
            ax_map.text(
                cx, cy,
                f"{short}\n{mean_v:.3f}",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="white",
                bbox=dict(facecolor=tuple(clr), alpha=0.75,
                          boxstyle="round,pad=0.2", edgecolor="none"),
                zorder=5,
            )

    ax_map.set_xlim(25.5, 45.0)
    ax_map.set_ylim(35.3, 42.5)
    ax_map.set_xlabel("Longitude (°)", fontsize=13)
    ax_map.set_ylabel("Latitude (°)", fontsize=13)
    ax_map.set_title(
        "(a) Forest Access Climate Vulnerability Index (FACVI)\n"
        "by RESOLVE Ecoregion — SSP5-8.5 / 2100",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax_map.tick_params(labelsize=12)

    # ── Sağ: Bar grafiği ─────────────────────────────────────────────────────
    plot_df = summary_df.sort_values("rvi_mean")
    y_pos   = np.arange(len(plot_df))
    bars_clr = [color_map.get(r, "#888") for r in plot_df["ecoregion"]]
    ax_bar.barh(y_pos, plot_df["rvi_mean"],
                color=bars_clr, edgecolor="white", height=0.7, alpha=0.9)
    ax_bar.barh(y_pos, plot_df["rvi_mean"],
                xerr=plot_df["rvi_std"],
                color="none", ecolor="#444", capsize=3, linewidth=0.8)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax_bar.text(row["rvi_mean"] + 0.004, i,
                    f'{row["pct_high"]:.0f}%', va="center", fontsize=11, color="#222")

    short_labels = [short_map.get(n, n[:20]) for n in plot_df["ecoregion"]]
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(short_labels, fontsize=11)
    ax_bar.set_xlabel("Mean FACVI (±1σ)", fontsize=13)
    ax_bar.set_title("(b) FACVI by Ecoregion\n(% = Very High cells)", fontsize=13, fontweight="bold", loc="left")
    ax_bar.set_xlim(0, 0.45)
    ax_bar.grid(axis="x", alpha=0.3)
    ax_bar.tick_params(labelsize=12)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "Figure 6.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Ekorejyon haritası kaydedildi: {out_path}")


def plot_eco_scenario(df: pd.DataFrame, eco: gpd.GeoDataFrame):
    """
    2-panel senaryo × ekorejyon karşılaştırması:
    Sol:  Heatmap — satır=ekorejyon, sütun=senaryo, renk=mean RVI
    Sağ:  Çizgi grafiği — SSP2-4.5/2050 → SSP5-8.5/2100 yükseliş
    """
    SC_SHORT = {
        "ssp245_2050": "SSP2-4.5\n2050",
        "ssp245_2100": "SSP2-4.5\n2100",
        "ssp585_2050": "SSP5-8.5\n2050",
        "ssp585_2100": "SSP5-8.5\n2100",
    }
    short_map = _eco_short_map(eco)

    # SSP5-8.5/2100 sırasına göre sırala
    order = (df[df["senaryo"] == "ssp585_2100"]
             .sort_values("rvi_mean", ascending=False)["ecoregion"].tolist())
    short_order = [short_map.get(e, e[:20]) for e in order]

    pivot     = df.pivot(index="ecoregion", columns="senaryo", values="rvi_mean").loc[order, SCENARIOS]
    pivot_pct = df.pivot(index="ecoregion", columns="senaryo", values="pct_high").loc[order, SCENARIOS]

    n_eco = len(order)
    palette = plt.colormaps["tab20"](np.linspace(0, 1, max(n_eco, 2)))

    # Heatmap renk sınırları: veri aralığının tamamını kapsa
    vmin = max(0.10, float(pivot.values.min()) - 0.02)
    vmax = min(0.80, float(pivot.values.max()) + 0.02)

    fig, (ax_heat, ax_line) = plt.subplots(
        1, 2,
        figsize=(7 + n_eco * 0.3, max(6, n_eco * 0.6)),
        gridspec_kw={"width_ratios": [1.5, 1]},
    )

    # ── Sol: Heatmap ──────────────────────────────────────────────────────────
    im = ax_heat.imshow(pivot.values, cmap="YlOrRd",
                        vmin=vmin, vmax=vmax, aspect="auto")
    fig.colorbar(im, ax=ax_heat, shrink=0.8, pad=0.02, label="Mean FACVI")

    ax_heat.set_xticks(range(len(SCENARIOS)))
    ax_heat.set_xticklabels([SC_SHORT[s] for s in SCENARIOS], fontsize=10)
    ax_heat.set_yticks(range(n_eco))
    ax_heat.set_yticklabels(short_order, fontsize=9)

    for i in range(n_eco):
        for j in range(len(SCENARIOS)):
            v   = pivot.values[i, j]
            pct = pivot_pct.values[i, j]
            tc  = "white" if v > (vmin + vmax) / 2 else "#111"
            ax_heat.text(j, i, f"{v:.3f}\n{pct:.0f}%",
                         ha="center", va="center",
                         fontsize=8, color=tc, fontweight="bold")

    ax_heat.set_title("(a) FACVI by Ecoregion × Scenario\n(mean FACVI | % Very High)",
                      fontsize=12, fontweight="bold", loc="left")
    ax_heat.tick_params(length=0)

    # ── Sağ: Çizgi grafiği ────────────────────────────────────────────────────
    x_pos = np.arange(len(SCENARIOS))
    for i, (eco_name, clr) in enumerate(zip(order, palette)):
        y_vals = pivot.loc[eco_name, SCENARIOS].values
        short  = short_map.get(eco_name, eco_name[:18])
        ax_line.plot(x_pos, y_vals, marker="o", color=clr,
                     linewidth=1.8, markersize=5)
        ax_line.text(x_pos[-1] + 0.08, y_vals[-1],
                     short, va="center", fontsize=8, color=clr)

    ax_line.set_xticks(x_pos)
    ax_line.set_xticklabels([SC_SHORT[s] for s in SCENARIOS], fontsize=10)
    ax_line.set_ylabel("Mean FACVI", fontsize=11)
    ax_line.set_title("(b) Mean FACVI by Ecoregion and Scenario", fontsize=12, fontweight="bold", loc="left")
    ax_line.set_xlim(-0.3, len(SCENARIOS) - 0.1)
    ax_line.set_ylim(vmin - 0.02, vmax + 0.02)
    ax_line.grid(alpha=0.3)
    ax_line.tick_params(labelsize=9)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "Figure 7.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Ekorejyon-senaryo figürü kaydedildi: {out_path}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    if not INPUT_RVI.exists():
        raise FileNotFoundError(f"Önce 05_entropy_rvi.py çalıştırın: {INPUT_RVI}")

    log.info(f"[YÜKLE] {INPUT_RVI}")
    grid = gpd.read_file(INPUT_RVI)
    log.info(f"  → {len(grid):,} hücre")

    # Ekorejyon verisini yükle
    eco = _load_ecoregions()

    # 1. Global Moran's I
    log.info("\n[MORAN] Global uzamsal otokorelasyon hesaplanıyor...")
    moran_results = []
    for scenario in SCENARIOS:
        result = compute_global_moran(grid, scenario)
        moran_results.append(result)

    moran_df = pd.DataFrame(moran_results)
    moran_out = OUTPUT_DIR / "moran_results.csv"
    moran_df.to_csv(moran_out, index=False, encoding="utf-8-sig")
    log.info(f"\n✓ Moran sonuçları: {moran_out}")
    log.info("\n── Global Moran's I Özeti ──")
    print(moran_df[["scenario", "moran_I", "z_score", "p_value", "interpretation"]].to_string(index=False))

    # 2. LISA — SSP5-8.5/2100
    log.info("\n[LISA] SSP5-8.5 / 2100 için LISA hesaplanıyor...")
    grid_lisa = compute_lisa(grid.copy(), "ssp585_2100")
    lisa_out = OUTPUT_DIR / "lisa_ssp585_2100.gpkg"
    grid_lisa.to_file(lisa_out, driver="GPKG")
    log.info(f"✓ LISA sonuçları: {lisa_out}")

    # 3. Temel RVI figürleri
    log.info("\n[FİGÜR] RVI haritaları ve senaryo grafiği üretiliyor...")
    try:
        plot_rvi_maps(grid, eco=eco)
        plot_scenario_comparison(grid, eco=eco)
        if INPUT_WEIGHTS.exists():
            weights_df = pd.read_csv(INPUT_WEIGHTS)
            plot_entropy_weights(weights_df)
    except Exception as e:
        log.error(f"  Figür hatası: {e}", exc_info=True)

    # 4. Ekorejyon bazlı analizler
    if eco is not None:
        log.info("\n[EKOREJYon] RESOLVE ekorejyon bazlı analiz...")
        try:
            # 4a. SSP5-8.5/2100 özeti
            eco_summary = compute_eco_hotspots(grid, eco)
            if eco_summary is not None:
                eco_out = OUTPUT_DIR / "ecoregion_rvi_summary.csv"
                eco_summary.to_csv(eco_out, index=False, encoding="utf-8-sig")
                log.info(f"✓ Ekorejyon özeti: {eco_out}")

                # 4b. Ekorejyon haritası
                plot_eco_map(grid, eco, eco_summary)
        except Exception as e:
            log.error(f"  Ekorejyon harita hatası: {e}")

        try:
            # 4c. 4 senaryo × ekorejyon
            log.info("\n[EKOxSENARYO] 4 senaryo × ekorejyon karşılaştırması...")
            eco_sc_df = compute_eco_scenarios(grid, eco)
            if eco_sc_df is not None:
                sc_out = OUTPUT_DIR / "ecoregion_scenarios.csv"
                eco_sc_df.to_csv(sc_out, index=False, encoding="utf-8-sig")
                log.info(f"✓ Ekorejyon-senaryo tablosu: {sc_out}")
                plot_eco_scenario(eco_sc_df, eco)
        except Exception as e:
            log.error(f"  Ekorejyon-senaryo hatası: {e}")
    else:
        log.warning("  Ekorejyon verisi yüklenemedi, bölgesel analizler atlandı.")

    # 5. MTA heyelan doğrulaması
    if "landslide_risk" in grid.columns:
        log.info("\n[DOĞRULAMA] MTA heyelan × FACVI doğrulama analizi...")
        try:
            validate_landslide_prediction(grid)
        except Exception as e:
            log.error(f"  Doğrulama hatası: {e}", exc_info=True)
    else:
        log.warning("  landslide_risk kolonu bulunamadı — doğrulama atlandı.")

    log.info(f"\n{'='*60}")
    log.info("Pipeline tamamlandi. Ciktilar: outputs/")
    log.info(f"{'='*60}")


def validate_landslide_prediction(grid: gpd.GeoDataFrame):
    """
    MTA heyelan verisini FACVI'ya karşı bağımsız doğrulama.

    Yaklaşım:
      1. Her FACVI sınıfı (1-5) için heyelan varlık oranı (presence rate)
      2. ROC-AUC: FACVI skoru → heyelan presence predictor
      3. 2-panel figür: sınıf bazlı bar chart + ROC curve
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    # Heyelan presence (binary)
    has_slide = (grid["landslide_risk"].fillna(0) > 0).astype(int).values
    n_slide   = has_slide.sum()
    n_total   = len(grid)
    log.info(f"  Heyelan hücresi: {n_slide:,} / {n_total:,} ({n_slide/n_total*100:.1f}%)")

    # Validation senaryosu: SSP2-4.5/2050 (en temiz taban senaryo)
    val_col = "RVI_ssp245_2050"
    facvi   = grid[val_col].values

    # ── ROC-AUC ──────────────────────────────────────────────────────────────
    auc = roc_auc_score(has_slide, facvi)
    fpr, tpr, _ = roc_curve(has_slide, facvi)
    log.info(f"  ROC-AUC (SSP2-4.5/2050): {auc:.3f}")

    # ── Sınıf bazlı presence rate ─────────────────────────────────────────────
    class_col = "RVI_class_ssp245_2050"
    classes   = sorted(grid[class_col].unique())
    class_labels_map = {1: "Very Low", 2: "Low", 3: "Medium", 4: "High", 5: "Very High"}

    presence_rates = []
    cell_counts    = []
    for cls in classes:
        mask = grid[class_col] == cls
        rate = has_slide[mask].mean() * 100
        presence_rates.append(rate)
        cell_counts.append(mask.sum())
        log.info(f"  Class {cls} ({class_labels_map.get(cls,'?'):10s}): "
                 f"{mask.sum():6,} cells  heyelan rate={rate:.1f}%")

    # ── Figür ────────────────────────────────────────────────────────────────
    fig, (ax_bar, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel (a): sınıf bazlı heyelan oranı
    bar_colors = plt.colormaps["YlOrRd"](np.linspace(0.2, 0.95, len(classes)))
    bars = ax_bar.bar(classes, presence_rates, color=bar_colors,
                      edgecolor="white", linewidth=0.8, width=0.65)
    baseline_rate = has_slide.mean() * 100
    ax_bar.axhline(baseline_rate, color="#555", linestyle="--",
                   linewidth=1.2, label=f"Overall rate ({baseline_rate:.1f}%)")
    for bar, rate, cnt in zip(bars, presence_rates, cell_counts):
        ax_bar.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.3,
                    f"{rate:.1f}%\n(n={cnt//1000}k)", ha="center",
                    va="bottom", fontsize=8.5, fontweight="bold")
    ax_bar.set_xticks(classes)
    ax_bar.set_xticklabels([class_labels_map.get(c, c) for c in classes],
                           fontsize=9)
    ax_bar.set_ylabel("Landslide Presence Rate (%)", fontsize=10)
    ax_bar.set_title("(a) MTA Landslide Rate by FACVI Class\n(SSP2-4.5 / 2050)",
                     fontsize=10, fontweight="bold")
    ax_bar.legend(fontsize=8.5)
    ax_bar.set_ylim(0, max(presence_rates) * 1.25)
    ax_bar.spines[["top","right"]].set_visible(False)
    ax_bar.tick_params(labelsize=9)

    # Panel (b): ROC curve
    ax_roc.plot(fpr, tpr, color="#c0392b", linewidth=2,
                label=f"FACVI (AUC = {auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4, label="Random")
    ax_roc.fill_between(fpr, tpr, alpha=0.08, color="#c0392b")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate", fontsize=10)
    ax_roc.set_title(f"(b) ROC Curve — FACVI vs. MTA Landslide Inventory Presence\nAUC = {auc:.3f}",
                     fontsize=10, fontweight="bold")
    ax_roc.legend(fontsize=9, loc="lower right")
    ax_roc.set_xlim(0, 1); ax_roc.set_ylim(0, 1)
    ax_roc.spines[["top","right"]].set_visible(False)
    ax_roc.tick_params(labelsize=9)
    ax_roc.text(0.55, 0.12,
                f"n(landslide) = {n_slide:,}\nn(total cells) = {n_total:,}",
                transform=ax_roc.transAxes, fontsize=8, color="#444",
                va="bottom")

    plt.suptitle("FACVI–MTA Landslide Inventory Co-occurrence\n"
                 "Türkiye Forest-Access Grid, SSP2-4.5 / 2050",
                 fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = OUTPUT_DIR / "Figure S1.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Doğrulama figürü: {out_path}")

    # Özet CSV
    val_df = pd.DataFrame({
        "facvi_class":      classes,
        "class_label":      [class_labels_map.get(c, c) for c in classes],
        "n_cells":          cell_counts,
        "landslide_rate_pct": presence_rates,
    })
    val_df["auc"] = auc
    val_df.to_csv(OUTPUT_DIR / "validation_landslide.csv",
                  index=False, encoding="utf-8-sig")
    log.info(f"✓ Doğrulama tablosu: {OUTPUT_DIR}/validation_landslide.csv")


if __name__ == "__main__":
    main()
