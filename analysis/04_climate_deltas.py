"""
RVI Pipeline — Adım 4: WorldClim CMIP6 İklim Delta Değerleri
=============================================================
SSP2-4.5 ve SSP5-8.5 senaryoları için 2050 ve 2100 dönemlerinde
iklim değişim miktarlarını (Δ) hesaplar.

Değişkenler:
  C1 — ΔT_mean    (BIO1 delta, yıllık ortalama sıcaklık, °C)
  C2 — ΔP_annual  (BIO12 delta, mm/yıl)
  C3 — ΔT_max     (BIO5 delta, en sıcak ayın maksimum sıcaklığı, °C)
  (C4 — ΔBIO15, 10_new_variables.py içinde hesaplanır)

WorldClim v2.1 CMIP6 indir:
  https://worldclim.org/data/cmip6/cmip6_clim2.5m.html
  Çözünürlük: 2.5 arc-minute (~4.5 km Türkiye'de)

Girdi:  data/turkey_grid_physical.gpkg
        data/worldclim/baseline/   (BIO1, BIO12, BIO5 — 1970-2000)
        data/worldclim/ssp245_50/  (2041-2060)
        data/worldclim/ssp245_70/  (2061-2080 — 2100 proxy)
        data/worldclim/ssp585_50/
        data/worldclim/ssp585_70/
Çıktı:  data/turkey_grid_climate_{scenario}_{period}.gpkg (4 dosya)
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Ayarlar ──────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
WC_DIR      = DATA_DIR / "worldclim"
INPUT_GRID  = DATA_DIR / "turkey_grid_physical.gpkg"

# Senaryo & dönem kombinasyonları
SCENARIOS = {
    "ssp245_2050": {"ssp": "ssp245", "period": "2050", "folder": "ssp245_50"},
    "ssp245_2100": {"ssp": "ssp245", "period": "2100", "folder": "ssp245_90"},  # 2081-2100
    "ssp585_2050": {"ssp": "ssp585", "period": "2050", "folder": "ssp585_50"},
    "ssp585_2100": {"ssp": "ssp585", "period": "2100", "folder": "ssp585_90"},  # 2081-2100
}

# WorldClim değişken dosya adları (BIO index)
# WorldClim isimlendirmesi: wc2.1_2.5m_bioc_MODEL_SSP_PERIOD.tif
# Burada tek model yerine 4 model ortalaması alınır
MODELS = [
    "BCC-CSM2-MR",
    "CNRM-CM6-1",
    "IPSL-CM6A-LR",
    "MRI-ESM2-0",
]

BIO_VARS = {
    "C1": {"bio": "bio1",  "band":  1, "name": "mean_temp_delta",        "unit": "°C"},
    "C2": {"bio": "bio12", "band": 12, "name": "annual_precip_delta",    "unit": "mm/yıl"},
    "C3": {"bio": "bio5",  "band":  5, "name": "max_month_temp_delta",   "unit": "°C"},
}


# ── WorldClim veri varlığı kontrolü ──────────────────────────────────────────

def check_worldclim_data() -> bool:
    """WorldClim raster dosyalarının mevcut olup olmadığını kontrol eder."""
    baseline_dir = WC_DIR / "baseline"
    if not baseline_dir.exists():
        return False

    # En az bir baseline dosyası var mı?
    tif_files = list(baseline_dir.glob("*.tif"))
    return len(tif_files) > 0


# ── Centroid örnekleme (zonal_stats yerine — WorldClim 4.5km için yeterli) ───

def _get_centroids_wgs84(grid: gpd.GeoDataFrame) -> np.ndarray:
    """Grid centroidlerini WGS84 (lon, lat) olarak döndürür — tek seferlik."""
    geo = grid.to_crs("EPSG:4326")
    cx = geo.geometry.centroid.x.values
    cy = geo.geometry.centroid.y.values
    return np.column_stack([cx, cy])


def sample_raster_at_centroids(raster_path: Path,
                                coords_wgs84: np.ndarray,
                                band: int = 1) -> np.ndarray:
    """
    rasterio.Dataset.sample() ile centroid koordinatlarından piksel değeri okur.
    WorldClim ~4.5km çözünürlükte olduğundan 1km grid için centroid
    örnekleme zonal_stats ile eşdeğer sonuç verir; ~100× daha hızlıdır.
    band: okunacak bant numarası (çok bantlı CMIP6 dosyaları için).
    """
    import rasterio

    with rasterio.open(raster_path) as src:
        # Raster WGS84 değilse koordinatları dönüştür
        if src.crs.to_epsg() != 4326:
            from pyproj import Transformer
            tr = Transformer.from_crs("EPSG:4326", src.crs.to_epsg(), always_xy=True)
            xs, ys = tr.transform(coords_wgs84[:, 0], coords_wgs84[:, 1])
            coords = np.column_stack([xs, ys])
        else:
            coords = coords_wgs84

        nd = src.nodata if src.nodata is not None else -9999
        band_idx = min(band, src.count)   # güvenlik: bant aşımı önle
        vals = np.array([v[0] for v in src.sample(coords, indexes=band_idx)],
                        dtype=np.float64)
        vals = np.where(vals == nd, np.nan, vals)

    return vals


def get_worldclim_variable(grid: gpd.GeoDataFrame,
                           bio_var: str,
                           scenario_folder: str,
                           wc_dir: Path,
                           coords_wgs84: np.ndarray,
                           band: int = 1) -> np.ndarray:
    """
    Belirtilen BIO değişkeni için çoklu model ortalaması hesaplar.
    WorldClim CMIP6 dosyaları 19 bantlı olduğundan band parametresi
    doğrudan BIO indeksine karşılık gelir (bio4→band=4, bio12→band=12).
    coords_wgs84: önceden hesaplanmış centroid koordinatları (lon,lat).
    """
    values = []
    found_models = 0
    scenario_dir = wc_dir / scenario_folder

    for model in MODELS:
        # Önce tam isimle dene
        fname = scenario_dir / f"wc2.1_2.5m_bioc_{model}_{scenario_folder}_{bio_var}.tif"
        if not fname.exists():
            # WorldClim CMIP6 çok bantlı format: *MODEL*ssp*period*.tif
            candidates = list(scenario_dir.glob(f"*{model}*.tif"))
            if candidates:
                fname = candidates[0]
            else:
                log.debug(f"  [{bio_var}] {model}: dosya bulunamadı, atlanıyor.")
                continue

        arr = sample_raster_at_centroids(fname, coords_wgs84, band=band)
        values.append(arr)
        found_models += 1

    if found_models == 0:
        log.warning(f"  [{bio_var}] {scenario_folder}: Hiç model bulunamadı.")
        return None

    log.info(f"  [{bio_var}] {scenario_folder}: {found_models} model ortalaması alındı.")
    return np.nanmean(np.stack(values), axis=0)


def process_scenario(grid: gpd.GeoDataFrame,
                     scenario_key: str,
                     scenario_cfg: dict,
                     use_real: bool,
                     baseline_vals: dict,
                     coords_wgs84: np.ndarray) -> gpd.GeoDataFrame:
    """Tek bir senaryo için C1, C2, C3 delta değerlerini hesaplar."""

    log.info(f"\n[SENARYO] {scenario_key}")

    if use_real and baseline_vals:
        log.info("  Projeksiyon değerleri okunuyor (centroid örnekleme)...")
        all_ok = True
        for code, meta in BIO_VARS.items():
            proj_vals = get_worldclim_variable(
                grid, meta['bio'],
                scenario_cfg['folder'], WC_DIR,
                coords_wgs84,
                band=meta['band'],
            )
            if proj_vals is None:
                all_ok = False
                break

            delta = proj_vals - baseline_vals[code]
            col_name = f"{code}_{scenario_key}"
            grid[col_name] = delta
            log.info(f"  [{code}] delta ort: {np.nanmean(delta):.2f} {meta['unit']}")

        if not all_ok:
            raise FileNotFoundError(f"CMIP6 layers missing for {scenario_key}")
    else:
        raise FileNotFoundError("WorldClim baseline layers are missing")

    return grid


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    output_file = DATA_DIR / "turkey_grid_climate.gpkg"

    if output_file.exists():
        log.info(f"[CACHE] İklim grid mevcut: {output_file}")
        return gpd.read_file(output_file)

    if not INPUT_GRID.exists():
        raise FileNotFoundError(f"Önce 03_physical_variables.py çalıştırın: {INPUT_GRID}")

    log.info(f"[YÜKLE] {INPUT_GRID}")
    grid = gpd.read_file(INPUT_GRID)
    log.info(f"  → {len(grid):,} hücre")

    # WorldClim verisi var mı?
    use_real = check_worldclim_data()
    if use_real:
        log.info("[WORLDCLİM] Gerçek CMIP6 verisi bulundu.")
    else:
        log.warning("[WORLDCLİM] Veri bulunamadı — sentetik delta kullanılacak.")
        log.warning("  İndirme adresi: https://worldclim.org/data/cmip6/cmip6_clim2.5m.html")

    # Centroid koordinatları — tüm senaryolarda paylaşılır
    coords_wgs84 = _get_centroids_wgs84(grid)
    log.info(f"[CENTROİD] {len(coords_wgs84):,} hücre centroidi hazır.")

    # Baseline değerleri — tüm senaryolarda aynı, tek seferlik oku
    baseline_vals = {}
    if use_real:
        log.info("[BASELINE] WorldClim 1970-2000 baseline okunuyor...")
        for code, meta in BIO_VARS.items():
            baseline_path = WC_DIR / "baseline" / f"wc2.1_2.5m_{meta['bio']}.tif"
            if not baseline_path.exists():
                log.warning(f"  Baseline bulunamadı: {baseline_path}")
                use_real = False
                baseline_vals = {}
                break
            baseline_vals[code] = sample_raster_at_centroids(baseline_path, coords_wgs84)
            log.info(f"  [{code}] baseline ort: {np.nanmean(baseline_vals[code]):.2f} {meta['unit']}")

    # Her senaryo için işle
    for scenario_key, scenario_cfg in SCENARIOS.items():
        grid = process_scenario(
            grid, scenario_key, scenario_cfg,
            use_real, baseline_vals, coords_wgs84,
        )

    # Kaydet
    grid.to_file(output_file, driver="GPKG")
    log.info(f"\n✓ İklim değişkenleri kaydedildi: {output_file}")

    return grid


if __name__ == "__main__":
    main()
