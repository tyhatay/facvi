"""
RVI Pipeline — Adım 5: Entropi Ağırlıklandırma ve RVI Hesaplama
================================================================
Shannon entropi yöntemi ile değişken ağırlıkları hesaplar,
ardından 4 senaryo için RVI skoru üretir.

Yöntem:
  1. Min-max normalizasyon (tüm değişkenler → [0,1], yüksek = yüksek risk)
  2. Entropi hesabı: E_j = -(1/ln n) × Σ p_ij × ln(p_ij)
  3. Ağırlık: w_j = (1 - E_j) / Σ(1 - E_k)
  4. RVI_i = Σ w_j × x*_ij

Girdi:  data/turkey_grid_climate.gpkg
Çıktı:  data/turkey_rvi_all_scenarios.gpkg
        data/entropy_weights.csv
"""

import os
import geopandas as gpd
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")

# Orman filtreli grid varsa onu kullan, yoksa tam grid
_FOREST_GRID = DATA_DIR / "turkey_grid_forest_climate.gpkg"
_FULL_GRID   = DATA_DIR / "turkey_grid_climate.gpkg"
INPUT_FILE   = _FOREST_GRID if _FOREST_GRID.exists() else _FULL_GRID

OUTPUT_RVI = DATA_DIR / "turkey_rvi_all_scenarios.gpkg"
OUTPUT_W   = DATA_DIR / "entropy_weights.csv"

SCENARIOS  = ["ssp245_2050", "ssp245_2100", "ssp585_2050", "ssp585_2100"]

# Boyut tanımları (14 değişken: C1-C4, S1-S5, N1-N5)
# S5 (kar örtüsü) 10b_modis_snow.py çalıştırıldıktan sonra aktif olur.
DIMENSIONS = {
    "Climate":  ["C1", "C2", "C3", "C4"],
    "Physical": ["S1", "S2", "S3", "S4", "S5"],
    "Network":  ["N1", "N2", "N3", "N4", "N5"],
}

# Literatür destekli boyutsal ağırlıklar
# İklim: Diffenbaugh & Field 2013; O'Brien et al. 2004
# Fiziksel: RUSLE / orman yolu kırılganlığı literatürü
# Ağ: Erişim ve altyapı kırılganlığı çalışmaları
DIM_WEIGHTS = {
    "Climate":  0.40,
    "Physical": 0.35,
    "Network":  0.25,
}

# Değişken → sütun adı eşlemesi (senaryodan bağımsız statik değişkenler)
STATIC_VAR_MAP = {
    "S1": "slope_deg",
    "S2": "twi",
    "S3": "k_factor",
    "S4": "ndvi_mean",          # Risk yönü: düşük NDVI = yüksek risk → ters çevrilecek
    "N1": "road_density_m_km2", # Ters: düşük yoğunluk = yüksek risk
    "N2": "surface_quality",    # Ters: düşük kalite = yüksek risk
    "N3": "dist_stream_m",      # Ters: yakın = yüksek risk (eğer yoksa 0)
}


# ── Yardımcı: Min-max normalizasyon ──────────────────────────────────────────

def minmax_normalize(arr: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """
    [0, 1] aralığına normalize eder.
    epsilon: sıfır bölme ve ln(0) önlemi
    """
    arr = arr.astype(float)
    min_val = np.nanmin(arr)
    max_val = np.nanmax(arr)

    if max_val - min_val < 1e-10:
        # Tüm değerler eşit → bilgi yok → sıfır döndür
        return np.full_like(arr, epsilon)

    normalized = (arr - min_val) / (max_val - min_val)
    return np.clip(normalized + epsilon, epsilon, 1.0)


# ── Entropi ağırlıklandırma ───────────────────────────────────────────────────

def entropy_weights(X: np.ndarray,
                    var_names: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Hibrit entropi ağırlıklandırma: Literatür destekli boyutsal ağırlıklar
    (İklim %40, Fiziksel %35, Ağ %25) × boyut içi Shannon entropisi.

    Bu yaklaşım:
    - Ağ değişkenlerinin %50 sıfır dağılımından kaynaklanan entropi
      çöküntüsünü önler
    - Her boyutun teorik önemi literatürde gerekçelendirilebilir
    - Boyut içi göreceli önem yine veriden gelir (entropi)
    """
    n, p = X.shape
    log.info(f"[ENTROPİ] {n:,} hücre × {p} değişken")

    # Değişken → boyut eşlemesi
    var_to_dim = {
        **{v: "Climate"  for v in ["C1", "C2", "C3", "C4"]},
        **{v: "Physical" for v in ["S1", "S2", "S3", "S4", "S5"]},
        **{v: "Network"  for v in ["N1", "N2", "N3", "N4", "N5"]},
    }

    # Adım 1 — Her değişken için Shannon entropisi
    col_sums = X.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1e-10, col_sums)
    P = X / col_sums

    log_P   = np.where(P > 0, np.log(P), 0.0)
    entropy = -(1.0 / np.log(n)) * np.sum(P * log_P, axis=0)
    entropy = np.clip(entropy, 0.0, 1.0)
    diverge = 1.0 - entropy

    # Adım 2 — Boyut içi ağırlıklar (entropi divergence'tan)
    # Sıfır-enflasyonlu değişkenlerin tek boyuta hâkim olmasını önlemek için
    # boyut içi pay en fazla %50 ile sınırlandırılır (OECD 2008 kılavuzuna uygun).
    MAX_WITHIN_DIM = 0.50

    weights = np.zeros(p)
    dim_summary = {}

    for dim_name, dim_w in DIM_WEIGHTS.items():
        # Bu boyuta ait değişken indeksleri
        idx = [i for i, v in enumerate(var_names) if var_to_dim.get(v) == dim_name]
        if not idx:
            continue

        dim_div = diverge[idx]
        total   = dim_div.sum()

        if total > 0:
            within = dim_div / total          # boyut içi oranlar (toplamı=1)
        else:
            within = np.full(len(idx), 1.0 / len(idx))

        # Boyut içi pay sınırlaması: hiçbir değişken %MAX_WITHIN_DIM'i aşamaz
        if len(idx) > 1 and within.max() > MAX_WITHIN_DIM:
            capped   = np.minimum(within, MAX_WITHIN_DIM)
            overflow = within.sum() - capped.sum()        # taşan pay
            uncapped_mask = within < MAX_WITHIN_DIM
            if uncapped_mask.sum() > 0:
                uncapped_total = within[uncapped_mask].sum()
                if uncapped_total > 0:
                    capped[uncapped_mask] += overflow * (within[uncapped_mask] / uncapped_total)
            within = capped / capped.sum()                # yeniden normalize

        # Nihai ağırlık = boyutsal ağırlık × boyut-içi oran
        for k, i in enumerate(idx):
            weights[i] = dim_w * within[k]

        dim_summary[dim_name] = {
            "dim_weight": dim_w,
            "vars": [var_names[i] for i in idx],
            "within_weights": within,
            "total_weight": weights[idx].sum(),
        }

    # Toplamın 1.0 olduğundan emin ol (yuvarlama hatası)
    if weights.sum() > 0:
        weights = weights / weights.sum()

    # Boyut özeti log
    log.info("\n── Boyutsal Ağırlık Dağılımı ──")
    for dim_name, info in dim_summary.items():
        log.info(f"  [{dim_name}] hedef={info['dim_weight']*100:.0f}%  "
                 f"gerçek={info['total_weight']*100:.1f}%")
        for v, w in zip(info["vars"], info["within_weights"]):
            idx_v = var_names.index(v)
            log.info(f"    {v}: boyut-içi={w*100:.1f}%  "
                     f"nihai={weights[idx_v]*100:.2f}%")

    # Detay tablosu
    df = pd.DataFrame({
        "variable":   var_names,
        "dimension":  [var_to_dim.get(v, "") for v in var_names],
        "entropy":    entropy,
        "divergence": diverge,
        "weight":     weights,
        "weight_pct": weights * 100,
    })
    df = df.sort_values("weight", ascending=False).reset_index(drop=True)

    log.info(f"\n  Ağırlık toplamı: {weights.sum():.6f}")
    return weights, df


# ── RVI hesaplama ─────────────────────────────────────────────────────────────

def compute_rvi(grid: gpd.GeoDataFrame,
                scenario: str,
                climate_global_ranges: dict) -> tuple[np.ndarray, np.ndarray, dict, pd.DataFrame]:
    """
    Tek senaryo için RVI hesaplar.

    climate_global_ranges: {c_code: (global_min_abs, global_max_abs)} — tüm
    senaryolar üzerinden önceden hesaplanan mutlak delta aralıkları.
    Bu sayede senaryo karşılaştırması anlamlı olur (SSP5-8.5/2100'deki
    büyük delta sıkıştırılmadan yüksek risk değeri alır).

    Döndürür:
        rvi         : (n,) RVI skorları
        X_norm      : (n, p) normalize edilmiş değişken matrisi
        var_info    : Değişken meta bilgisi
        weights_df  : Entropi ağırlık tablosu
    """
    log.info(f"\n{'='*60}")
    log.info(f"[RVI] Senaryo: {scenario}")
    log.info(f"{'='*60}")

    n = len(grid)
    variables = {}  # kod → normalize değer dizisi

    # ── İKLİM değişkenleri (senaryoya özgü, global aralık ile normalize) ──
    for c_code in ["C1", "C2", "C3", "C4"]:
        col = f"{c_code}_{scenario}"
        if col not in grid.columns:
            log.warning(f"  [{col}] sütun yok — sıfır atanıyor.")
            variables[c_code] = np.full(n, 1e-8)
            continue

        raw = grid[col].values.astype(float)
        raw_abs = np.abs(raw)

        # Global normalizasyon — tüm senaryolar aynı referans aralığını kullanır.
        # Böylece SSP5-8.5/2100'deki büyük delta değerleri gerçekten yüksek risk
        # skoru alır; senaryo farklılıkları RVI'ya yansır.
        g_min, g_max = climate_global_ranges[c_code]
        epsilon = 1e-8
        if g_max - g_min > 1e-10:
            normalized = (raw_abs - g_min) / (g_max - g_min)
            variables[c_code] = np.clip(normalized + epsilon, epsilon, 1.0)
        else:
            variables[c_code] = np.full(n, epsilon)
        log.info(f"  [{c_code}] global_range=[{g_min:.2f},{g_max:.2f}]  "
                 f"bu senaryo: mean_abs={np.nanmean(raw_abs):.2f}  "
                 f"norm_mean={np.nanmean(variables[c_code]):.3f}")

    # ── FİZİKSEL değişkenler (statik) ──

    # S1 — Eğim (yüksek = risk)
    variables["S1"] = minmax_normalize(grid["slope_deg"].values)

    # S2 — TWI (yüksek = risk)
    variables["S2"] = minmax_normalize(grid["twi"].values)

    # S3 — K faktörü (yüksek = risk)
    variables["S3"] = minmax_normalize(grid["k_factor"].values)

    # S4 — NDVI → 1 - NDVI (düşük NDVI = yüksek risk)
    ndvi_norm = minmax_normalize(grid["ndvi_mean"].values)
    variables["S4"] = 1.0 - ndvi_norm + 1e-8

    # S5 — Kar örtüsü gün sayısı (MODIS MOD10CM) — 10b_modis_snow.py çalıştırıldıktan sonra aktif
    if "snow_days_mean" in grid.columns and grid["snow_days_mean"].notna().sum() > 1000:
        variables["S5"] = minmax_normalize(grid["snow_days_mean"].values)
        log.info("  [S5] snow_days_mean aktif.")
    else:
        log.warning("  [S5] snow_days_mean mevcut değil — S5 devre dışı.")
        variables["S5"] = None  # aşağıda var_order'dan çıkarılır

    # ── AĞ değişkenleri (statik) ──

    # N1 — Yol yoğunluğu → 1/density (düşük yoğunluk = yüksek risk)
    density = grid["road_density_m_km2"].values.astype(float)
    density_norm = minmax_normalize(density)
    variables["N1"] = 1.0 - density_norm + 1e-8

    # N2 — Yüzey kalitesi → 1 - quality (düşük kalite = yüksek risk)
    surface = grid["surface_quality"].values.astype(float)
    surface_norm = minmax_normalize(surface)
    variables["N2"] = 1.0 - surface_norm + 1e-8

    # N3 — HydroRIVERS drenaj ağına uzaklık (yakın = taşkın riski = yüksek risk → ters)
    n3_col = "dist_stream_m"
    if n3_col in grid.columns:
        dist = grid[n3_col].values.astype(float)
        dist_norm = minmax_normalize(dist)
        variables["N3"] = 1.0 - dist_norm + 1e-8
        log.info(f"  [N3] {n3_col} kullanılıyor.")
    else:
        log.warning("  [N3] Drenaj mesafesi sütunu yok — medyan atanıyor.")
        variables["N3"] = np.full(n, 0.5)

    # N4 — Yangın kulesi mesafesi (uzak = zayıf gözetleme = yüksek risk)
    if "dist_yangin_kulesi_m" in grid.columns:
        variables["N4"] = minmax_normalize(grid["dist_yangin_kulesi_m"].values)
        log.info("  [N4] dist_yangin_kulesi_m aktif.")
    else:
        log.warning("  [N4] dist_yangin_kulesi_m yok — N4 devre dışı.")
        variables["N4"] = None

    # N5 — TKE müdahale merkezi mesafesi (uzak = yavaş müdahale = yüksek risk)
    if "dist_tke_m" in grid.columns:
        variables["N5"] = minmax_normalize(grid["dist_tke_m"].values)
        log.info("  [N5] dist_tke_m aktif.")
    else:
        log.warning("  [N5] dist_tke_m yok — N5 devre dışı.")
        variables["N5"] = None

    # ── Matris oluştur (None olan değişkenler otomatik çıkarılır) ──
    all_vars   = ["C1", "C2", "C3", "C4", "S1", "S2", "S3", "S4", "S5",
                  "N1", "N2", "N3", "N4", "N5"]
    var_order  = [v for v in all_vars if variables.get(v) is not None]
    log.info(f"\n  Aktif değişkenler ({len(var_order)}): {var_order}")
    X = np.column_stack([variables[v] for v in var_order])

    log.info(f"\n  Değişken matrisi: {X.shape}")
    nan_total = np.isnan(X).sum()
    log.info(f"  NaN kontrolü: {nan_total:,} adet")

    # Deniz/kapsam dışı hücreler WorldClim verisi olmayabilir → sütun medyanı ile doldur
    if nan_total > 0:
        for j in range(X.shape[1]):
            col_nan = np.isnan(X[:, j])
            if col_nan.any():
                X[col_nan, j] = np.nanmedian(X[:, j])
        log.info(f"  {nan_total:,} NaN → sütun medyanı ile dolduruldu (okyanus/sınır hücreleri)")

    log.info(f"  Değer aralığı: [{X.min():.4f}, {X.max():.4f}]")

    # ── Entropi ağırlıkları ──
    weights, weights_df = entropy_weights(X, var_order)
    weights_df["scenario"] = scenario
    weights_df["dimension"] = weights_df["variable"].map({
        **{v: "Climate"  for v in ["C1","C2","C3","C4"]},
        **{v: "Physical" for v in ["S1","S2","S3","S4","S5"]},
        **{v: "Network"  for v in ["N1","N2","N3","N4","N5"]},
    })

    # ── RVI hesabı ──
    rvi = X @ weights  # (n,) = matris × ağırlık vektörü
    rvi = np.clip(rvi, 0, 1)

    log.info(f"\n  RVI istatistikleri:")
    log.info(f"    Ortalama: {rvi.mean():.4f}")
    log.info(f"    Std:      {rvi.std():.4f}")
    log.info(f"    Min:      {rvi.min():.4f}")
    log.info(f"    Max:      {rvi.max():.4f}")

    # Risk sınıfı (Jenks benzeri quintile)
    percentiles = np.nanpercentile(rvi, [20, 40, 60, 80])
    rvi_class = np.digitize(rvi, percentiles) + 1  # 1–5
    class_labels = {1: "Çok Düşük", 2: "Düşük", 3: "Orta", 4: "Yüksek", 5: "Çok Yüksek"}
    log.info("\n  Risk Sınıfı Dağılımı:")
    for cls in range(1, 6):
        count = (rvi_class == cls).sum()
        log.info(f"    {class_labels[cls]:15s}: {count:,} hücre ({count/n*100:.1f}%)")

    return rvi, rvi_class, var_order, weights_df


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    if OUTPUT_RVI.exists():
        log.info(f"[CACHE] RVI sonuçları mevcut: {OUTPUT_RVI}")
        return gpd.read_file(OUTPUT_RVI)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Önce 04_climate_deltas.py çalıştırın: {INPUT_FILE}")

    log.info(f"[YÜKLE] {INPUT_FILE}")
    grid = gpd.read_file(INPUT_FILE)
    log.info(f"  → {len(grid):,} hücre, {list(grid.columns)[:10]}...")

    # ── NDVI ham değer düzeltmesi (eski scale hatası) ──
    if "ndvi_mean" in grid.columns:
        ndvi_max = grid["ndvi_mean"].max()
        if ndvi_max > 10:  # ölçek hatası: 0-1e8 → 0-1'e çevir
            grid["ndvi_mean"] = grid["ndvi_mean"] / 1e8
            log.info(f"  [NDVI FIX] ndvi_mean 1e8 ölçeği düzeltildi "
                     f"(max: {ndvi_max:.2e} → {grid['ndvi_mean'].max():.4f})")

    # ── İklim değişkenleri için global (senaryo-aşırı) aralık ──
    # Tüm senaryoların |delta| değerlerini birleştirip tek bir min/max hesapla.
    # Bu aralık tüm senaryolarda tutarlı normalizasyon sağlar.
    log.info("\n[GLOBAL RANGE] İklim delta aralıkları hesaplanıyor...")
    climate_global_ranges = {}
    for c_code in ["C1", "C2", "C3", "C4"]:
        all_abs = []
        for sc in SCENARIOS:
            col = f"{c_code}_{sc}"
            if col in grid.columns:
                arr = grid[col].values.astype(float)
                all_abs.append(np.abs(arr[~np.isnan(arr)]))
        if all_abs:
            combined = np.concatenate(all_abs)
            g_min, g_max = float(combined.min()), float(combined.max())
            climate_global_ranges[c_code] = (g_min, g_max)
            log.info(f"  {c_code}: [{g_min:.4f}, {g_max:.4f}]")

    all_weights = []

    for scenario in SCENARIOS:
        rvi, rvi_class, var_order, weights_df = compute_rvi(
            grid, scenario, climate_global_ranges
        )

        col_rvi   = f"RVI_{scenario}"
        col_class = f"RVI_class_{scenario}"
        grid[col_rvi]   = rvi
        grid[col_class] = rvi_class
        all_weights.append(weights_df)

    # Tüm senaryo ağırlıklarını kaydet
    weights_all = pd.concat(all_weights, ignore_index=True)
    weights_all.to_csv(OUTPUT_W, index=False, encoding="utf-8-sig")
    log.info(f"\n✓ Entropi ağırlıkları kaydedildi: {OUTPUT_W}")

    # RVI çıktısını kaydet
    grid.to_file(OUTPUT_RVI, driver="GPKG")
    log.info(f"✓ RVI sonuçları kaydedildi: {OUTPUT_RVI}")

    # Senaryo karşılaştırma özeti
    log.info("\n── Senaryo Karşılaştırması (Ortalama RVI) ──")
    for scenario in SCENARIOS:
        col = f"RVI_{scenario}"
        log.info(f"  {scenario:20s}: {grid[col].mean():.4f} ± {grid[col].std():.4f}")

    return grid


if __name__ == "__main__":
    main()
