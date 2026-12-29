"""
RVI Pipeline — Adım 7: Duyarlılık Analizi (Sensitivity Analysis)
=================================================================
Monte Carlo ağırlık perturbasyonu ile FACVI sıralama kararlılığını test eder.

Yöntem:
  1. Monte Carlo (n=1000): tüm değişken ağırlıkları ±30% uniform perturb,
     yeniden normalize, Spearman ρ (orijinal sıra vs perturbe sıra)
  2. Dışlama analizi: her değişken sırayla çıkarılır, ρ düşüşü ölçülür
     → hangi değişken silinince sıralama en çok bozuluyor?

Referans senaryo: SSP2-4.5/2050 (taban senaryo)

Çıktı:
  outputs/fig_sensitivity.png      — 3-panel yayın kalitesi figür
  outputs/sensitivity_mc.csv       — 1000 koşu ρ değerleri
  outputs/sensitivity_exclusion.csv — dışlama analizi sonuçları
"""

import matplotlib
matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import spearmanr
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

GRID_FILE    = DATA_DIR / "turkey_grid_forest_climate.gpkg"
WEIGHTS_FILE = DATA_DIR / "entropy_weights.csv"

SCENARIO   = "ssp245_2050"   # referans senaryo
N_ITER     = 1000            # Monte Carlo koşu sayısı
PERTURB    = 0.30            # ±%30 uniform pertürbasyon
RNG_SEED   = 42

# Değişken tam adları (figür için)
VAR_LABELS = {
    "C1": "ΔTemp Mean (C1)",
    "C2": "ΔAnnual Precip. (C2)",
    "C3": "ΔMax-Month Temp. (C3)",
    "C4": "ΔPrecip Season. (C4)",
    "S1": "Terrain Slope (S1)",
    "S2": "Topographic Wetness (S2)",
    "S3": "Soil Erodibility (S3)",
    "S4": "Veg. Cover / NDVI inv. (S4)",
    "S5": "Snow Cover Days (S5)",
    "N1": "Road Density (N1)",
    "N2": "Road Surface Quality (N2)",
    "N3": "Drainage Proximity (N3)",
    "N4": "Fire Watchtower Dist. (N4)",
    "N5": "Fire Mgmt. Centre Dist. (N5)",
}

DIM_COLORS = {
    "C1": "#2196F3", "C2": "#2196F3", "C3": "#2196F3", "C4": "#2196F3",   # mavi — iklim
    "S1": "#4CAF50", "S2": "#4CAF50", "S3": "#4CAF50", "S4": "#4CAF50", "S5": "#4CAF50",  # yeşil — fiziksel
    "N1": "#FF9800", "N2": "#FF9800", "N3": "#FF9800", "N4": "#FF9800", "N5": "#FF9800",  # turuncu — ağ
}


# ── Normalizasyon (step 05 ile aynı) ─────────────────────────────────────────

def minmax_normalize(arr: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    arr = arr.astype(float)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi - lo < 1e-10:
        return np.full_like(arr, epsilon)
    return np.clip((arr - lo) / (hi - lo) + epsilon, epsilon, 1.0)


def build_X(grid: gpd.GeoDataFrame, scenario: str,
            climate_global_ranges: dict) -> tuple[np.ndarray, list[str]]:
    """
    Step 05 ile aynı normalizasyon mantığıyla X matrisini yeniden oluşturur.
    Döndürür: (X: ndarray shape (n,10), var_order: list[str])
    """
    n = len(grid)
    variables = {}

    # İklim değişkenleri — global aralık normalizasyonu
    for c in ["C1", "C2", "C3", "C4"]:
        col = f"{c}_{scenario}"
        if col not in grid.columns:
            variables[c] = np.full(n, 1e-8)
            continue
        raw_abs = np.abs(grid[col].values.astype(float))
        g_min, g_max = climate_global_ranges.get(c, (raw_abs.min(), raw_abs.max()))
        eps = 1e-8
        if g_max - g_min > 1e-10:
            norm = (raw_abs - g_min) / (g_max - g_min)
            variables[c] = np.clip(norm + eps, eps, 1.0)
        else:
            variables[c] = np.full(n, eps)

    # Fiziksel değişkenler — statik
    variables["S1"] = minmax_normalize(grid["slope_deg"].values)
    variables["S2"] = minmax_normalize(grid["twi"].values)
    variables["S3"] = minmax_normalize(grid["k_factor"].values)
    ndvi_norm = minmax_normalize(grid["ndvi_mean"].values)
    variables["S4"] = 1.0 - ndvi_norm + 1e-8
    if "snow_days_mean" in grid.columns:
        variables["S5"] = minmax_normalize(grid["snow_days_mean"].values)
    else:
        variables["S5"] = np.full(n, 0.5)

    # Ağ değişkenleri
    variables["N1"] = 1.0 - minmax_normalize(grid["road_density_m_km2"].values) + 1e-8
    variables["N2"] = 1.0 - minmax_normalize(grid["surface_quality"].values) + 1e-8
    n3_col = "dist_stream_m"
    if n3_col in grid.columns:
        variables["N3"] = 1.0 - minmax_normalize(grid[n3_col].values) + 1e-8
    else:
        variables["N3"] = np.full(n, 0.5)
    variables["N4"] = minmax_normalize(grid["dist_yangin_kulesi_m"].values) if "dist_yangin_kulesi_m" in grid.columns else np.full(n, 0.5)
    variables["N5"] = minmax_normalize(grid["dist_tke_m"].values)           if "dist_tke_m"           in grid.columns else np.full(n, 0.5)

    var_order = ["C1", "C2", "C3", "C4", "S1", "S2", "S3", "S4", "S5", "N1", "N2", "N3", "N4", "N5"]
    X = np.column_stack([variables[v] for v in var_order])

    # NaN doldur (okyanus/sınır hücreleri)
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        if mask.any():
            X[mask, j] = np.nanmedian(X[:, j])

    return X, var_order


# ── Monte Carlo ───────────────────────────────────────────────────────────────

def monte_carlo_sensitivity(X: np.ndarray, w_orig: np.ndarray,
                             n_iter: int, perturb: float,
                             seed: int) -> np.ndarray:
    """
    1000 koşu: her koşuda ağırlıkları ±perturb uniform perturb,
    normalize et, FACVI hesapla, Spearman ρ döndür.
    """
    rng   = np.random.default_rng(seed)
    facvi_orig = X @ w_orig
    ranks_orig = facvi_orig.argsort().argsort().astype(float)

    rho_vals = np.zeros(n_iter)
    for i in range(n_iter):
        noise   = rng.uniform(1 - perturb, 1 + perturb, size=len(w_orig))
        w_perturb = w_orig * noise
        w_perturb = np.clip(w_perturb, 0, None)
        w_perturb /= w_perturb.sum()

        facvi_p  = X @ w_perturb
        rho, _   = spearmanr(facvi_orig, facvi_p)
        rho_vals[i] = rho

        if (i + 1) % 200 == 0:
            log.info(f"  [{i+1}/{n_iter}] median ρ = {np.median(rho_vals[:i+1]):.4f}")

    return rho_vals


# ── Dışlama analizi ───────────────────────────────────────────────────────────

def exclusion_sensitivity(X: np.ndarray, w_orig: np.ndarray,
                           var_order: list[str]) -> pd.DataFrame:
    """
    Her değişkeni sırayla sıfıra ayarla (dışla), kalan ağırlıkları normalize et,
    Spearman ρ hesapla. Düşük ρ → o değişken kritik.
    """
    facvi_orig = X @ w_orig
    rows = []

    for j, var in enumerate(var_order):
        w_excl = w_orig.copy()
        w_excl[j] = 0.0
        if w_excl.sum() > 0:
            w_excl /= w_excl.sum()
        facvi_excl = X @ w_excl
        rho, _     = spearmanr(facvi_orig, facvi_excl)
        rows.append({"variable": var, "rho_excluded": rho,
                     "rho_drop": 1.0 - rho, "weight_orig": w_orig[j]})
        log.info(f"  [{var}] ρ_excl={rho:.4f}  Δρ={1-rho:.4f}  (w={w_orig[j]*100:.2f}%)")

    return pd.DataFrame(rows).sort_values("rho_drop", ascending=False)


# ── Figür ─────────────────────────────────────────────────────────────────────

def plot_sensitivity(rho_vals: np.ndarray, excl_df: pd.DataFrame,
                     w_orig: np.ndarray, var_order: list[str]):
    """
    3-panel yayın kalitesi duyarlılık figürü.
    (a) Monte Carlo ρ histogramı
    (b) Dışlama analizi — Δρ çubuk grafiği
    (c) Orijinal ağırlık vs Δρ scatter (hangi ağırlıklı değişken ne kadar kritik)
    """
    fig = plt.figure(figsize=(14, 6), layout="constrained")
    gs  = fig.add_gridspec(1, 3, wspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ── Panel (a): Monte Carlo histogram ─────────────────────────────────────
    q5, q50, q95 = np.percentile(rho_vals, [5, 50, 95])
    ax1.hist(rho_vals, bins=40, color="#2196F3", alpha=0.75, edgecolor="white",
             linewidth=0.4)
    ax1.axvline(q50, color="#c0392b", linewidth=1.8, linestyle="-",
                label=f"Median ρ = {q50:.3f}")
    ax1.axvline(q5, color="#c0392b", linewidth=1.2, linestyle="--",
                label=f"5th pct  ρ = {q5:.3f}")
    pct_above95 = (rho_vals >= 0.95).mean() * 100
    ax1.text(0.03, 0.96,
             f"N = {len(rho_vals):,} runs\nPerturbation: ±{int(PERTURB*100)}%\n"
             f"ρ ≥ 0.95: {pct_above95:.1f}%",
             transform=ax1.transAxes, fontsize=11, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax1.set_xlabel("Spearman ρ  (original vs perturbed ranking)", fontsize=11)
    ax1.set_ylabel("Frequency", fontsize=11)
    ax1.set_title("(a) Monte Carlo Weight Perturbation\n"
                  f"({len(rho_vals):,} iterations, ±{int(PERTURB*100)}% uniform)",
                  fontsize=11, fontweight="bold")
    ax1.legend(fontsize=10, loc="lower left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(labelsize=10)
    ax1.set_xlim(max(0.5, rho_vals.min() - 0.02), 1.01)

    # ── Panel (b): Dışlama analizi ────────────────────────────────────────────
    excl_sorted = excl_df.sort_values("rho_drop", ascending=True)
    y_pos  = np.arange(len(excl_sorted))
    colors = [DIM_COLORS[v] for v in excl_sorted["variable"]]
    plot_vals = excl_sorted["rho_drop"].clip(lower=0) * 100
    bars   = ax2.barh(y_pos, plot_vals,
                      color=colors, alpha=0.82, edgecolor="white", height=0.65)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([VAR_LABELS.get(v, v) for v in excl_sorted["variable"]],
                        fontsize=10)
    ax2.set_xlabel("Rank Correlation Drop (Δρ × 100)", fontsize=11)
    ax2.set_title("(b) Variable Exclusion Sensitivity\n"
                  "(higher Δρ = more critical variable)",
                  fontsize=11, fontweight="bold")
    for bar, val in zip(bars, excl_sorted["rho_drop"].clip(lower=0)):
        ax2.text(bar.get_width() + 0.0003, bar.get_y() + bar.get_height()/2,
                 f"{val*100:.2f}", va="center", fontsize=10, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=10)

    legend_patches = [
        mpatches.Patch(color="#2196F3", alpha=0.82, label="Climate (C1–C4)"),
        mpatches.Patch(color="#4CAF50", alpha=0.82, label="Physical (S1–S5)"),
        mpatches.Patch(color="#FF9800", alpha=0.82, label="Network (N1–N5)"),
    ]
    ax2.legend(handles=legend_patches, fontsize=10, loc="lower right")

    # ── Panel (c): Ağırlık vs Δρ scatter ─────────────────────────────────────
    for _, row in excl_df.iterrows():
        ax3.scatter(row["weight_orig"] * 100, max(0, row["rho_drop"]) * 100,
                    color=DIM_COLORS[row["variable"]],
                    s=90, alpha=0.85, edgecolors="white", linewidths=0.5, zorder=3)
        if row["rho_drop"] > 0.005:
            ax3.annotate(row["variable"],
                         xy=(row["weight_orig"] * 100, max(0, row["rho_drop"]) * 100),
                         xytext=(4, 3), textcoords="offset points",
                         fontsize=10, color="#333")
    ax3.set_xlabel("Original Weight (%)", fontsize=11)
    ax3.set_ylabel("Rank Correlation Drop (Δρ × 100)", fontsize=11)
    ax3.set_title("(c) Weight vs. Importance\n(each point = one variable)",
                  fontsize=11, fontweight="bold")
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.tick_params(labelsize=10)
    ax3.grid(alpha=0.25)
    ax3.legend(handles=legend_patches, fontsize=10)

    fig.suptitle(
        "FACVI Sensitivity Analysis — Monte Carlo Weight Perturbation\n"
        f"Reference scenario: SSP2-4.5 / 2050  |  n = 352,349 forest-access cells",
        fontsize=13, fontweight="bold",
    )
    out = OUTPUT_DIR / "Figure 10.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Duyarlılık figürü kaydedildi: {out}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    log.info(f"[YÜKLE] {GRID_FILE}")
    grid = gpd.read_file(GRID_FILE)
    log.info(f"  → {len(grid):,} hücre")

    # NDVI ölçek düzeltmesi (step 05 ile aynı)
    if "ndvi_mean" in grid.columns and grid["ndvi_mean"].max() > 10:
        grid["ndvi_mean"] = grid["ndvi_mean"] / 1e8

    # Global iklim aralıkları (step 05 ile aynı mantık)
    log.info("[GLOBAL RANGE] İklim delta aralıkları...")
    climate_global_ranges = {}
    scenarios_all = ["ssp245_2050", "ssp245_2100", "ssp585_2050", "ssp585_2100"]
    for c in ["C1", "C2", "C3", "C4"]:
        all_abs = []
        for sc in scenarios_all:
            col = f"{c}_{sc}"
            if col in grid.columns:
                arr = np.abs(grid[col].values.astype(float))
                all_abs.append(arr[~np.isnan(arr)])
        if all_abs:
            combined = np.concatenate(all_abs)
            climate_global_ranges[c] = (float(combined.min()), float(combined.max()))
            log.info(f"  {c}: [{climate_global_ranges[c][0]:.4f}, {climate_global_ranges[c][1]:.4f}]")

    # X matrisini oluştur
    log.info(f"\n[MATRİS] {SCENARIO} için X matrisi oluşturuluyor...")
    X, var_order = build_X(grid, SCENARIO, climate_global_ranges)
    log.info(f"  X.shape = {X.shape}  NaN = {np.isnan(X).sum()}")

    # Orijinal ağırlıkları yükle
    log.info(f"\n[AĞIRLIK] {WEIGHTS_FILE} okunuyor...")
    w_df = pd.read_csv(WEIGHTS_FILE)
    w_sc = w_df[w_df["scenario"] == SCENARIO].set_index("variable")["weight"]
    w_orig = np.array([w_sc.get(v, 0.0) for v in var_order])
    w_orig /= w_orig.sum()   # sayısal hata önlemi
    log.info("  Orijinal ağırlıklar:")
    for v, w in zip(var_order, w_orig):
        log.info(f"    {v}: {w*100:.2f}%")

    # Orijinal FACVI
    facvi_orig = X @ w_orig
    log.info(f"\n  FACVI (orijinal): ort={facvi_orig.mean():.4f}  std={facvi_orig.std():.4f}")

    # ── Monte Carlo ──────────────────────────────────────────────────────────
    log.info(f"\n[MONTE CARLO] {N_ITER} koşu, ±{PERTURB*100:.0f}% pertürbasyon...")
    rho_vals = monte_carlo_sensitivity(X, w_orig, N_ITER, PERTURB, RNG_SEED)

    log.info(f"\n── Monte Carlo Özeti ──")
    log.info(f"  Medyan ρ  : {np.median(rho_vals):.4f}")
    log.info(f"  5. persantil ρ: {np.percentile(rho_vals, 5):.4f}")
    log.info(f"  Min ρ     : {rho_vals.min():.4f}")
    log.info(f"  ρ ≥ 0.90  : {(rho_vals >= 0.90).mean()*100:.1f}% koşularda")
    log.info(f"  ρ ≥ 0.95  : {(rho_vals >= 0.95).mean()*100:.1f}% koşularda")

    mc_df = pd.DataFrame({"iteration": np.arange(1, N_ITER+1), "spearman_rho": rho_vals})
    mc_df.to_csv(OUTPUT_DIR / "sensitivity_mc.csv", index=False, encoding="utf-8-sig")
    log.info(f"✓ Monte Carlo sonuçları: outputs/sensitivity_mc.csv")

    # ── Dışlama analizi ──────────────────────────────────────────────────────
    log.info(f"\n[DIŞLAMA] Her değişken sırayla çıkarılıyor...")
    excl_df = exclusion_sensitivity(X, w_orig, var_order)
    excl_df.to_csv(OUTPUT_DIR / "sensitivity_exclusion.csv",
                   index=False, encoding="utf-8-sig")
    log.info(f"✓ Dışlama sonuçları: outputs/sensitivity_exclusion.csv")

    # ── Figür ────────────────────────────────────────────────────────────────
    log.info(f"\n[FİGÜR] Duyarlılık figürü üretiliyor...")
    plot_sensitivity(rho_vals, excl_df, w_orig, var_order)

    log.info(f"\n{'='*60}")
    log.info("Duyarlılık analizi tamamlandı. Çıktılar: outputs/")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
