"""
RVI Pipeline — Adım 3: Fiziksel Duyarlılık Değişkenleri
=========================================================
Her grid hücresi için S1–S4 değişkenlerini hesaplar:
  S1 — Eğim (Slope, °)          → SRTM 30m
  S2 — TWI                       → SRTM türevi
  S3 — Litolojik erodibilite (K) → SoilGrids EPIC K faktörü
  S4 — 1 − NDVI                  → MODIS MOD13A3

NOT: Bu adım gerçek raster dosyaları gerektiriyor.
     Raster eksikse script hata verir.
     Gerçek analiz için SRTM ve MODIS indirilmeli.

Girdi:  data/turkey_grid_1km.gpkg
        data/rasters/srtm_turkey.tif    (isteğe bağlı)
        data/rasters/ndvi_turkey.tif    (isteğe bağlı)
Çıktı:  data/turkey_grid_physical.gpkg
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
DATA_DIR   = Path("data")
RASTER_DIR = DATA_DIR / "rasters"
RASTER_DIR.mkdir(exist_ok=True, parents=True)

INPUT_GRID   = DATA_DIR / "turkey_grid_1km.gpkg"
OUTPUT_GRID  = DATA_DIR / "turkey_grid_physical.gpkg"
CRS_METRIC   = "EPSG:32636"


# ── MTA Litoloji → K faktörü lookup ──────────────────────────────────────────
# Türkiye MTA 1:500.000 jeoloji haritası litoloji sınıfları
# K değerleri: Wischmeier & Smith (1978) ve Türkiye uyarlamaları
# (Ozcan et al. 2008; Yuksel et al. 2008)
LITHOLOGY_K_FACTOR = {
    # Sınıf adı (MTA)          : K faktörü (t·h·MJ⁻¹·mm⁻¹)
    "alluvium":                   0.038,
    "kil_silt":                   0.055,   # killi-siltli tortul
    "kum_çakıl":                  0.020,
    "kireçtaşı":                  0.018,
    "şeyl_marn":                  0.048,
    "andezit_bazalt":             0.010,
    "granit_gnays":               0.015,
    "fliş":                       0.042,
    "ultramafik":                 0.012,
    "metamorfik":                 0.022,
    "volkanik_tüf":               0.035,
    "unknown":                    0.030,   # varsayılan ortalama
}


# ── Raster örnekleme yardımcı fonksiyonları ──────────────────────────────────

def _get_centroids_wgs84(grid: gpd.GeoDataFrame) -> np.ndarray:
    """Grid centroidlerini WGS84 (lon, lat) olarak döndürür."""
    geo = grid.to_crs("EPSG:4326")
    return np.column_stack([geo.geometry.centroid.x.values,
                            geo.geometry.centroid.y.values])


def _sample_raster(raster_path: Path, coords_wgs84: np.ndarray,
                   tmp_1km: Path = None) -> np.ndarray:
    """
    Centroid koordinatlarından rasterio.sample ile piksel değeri okur.
    Yüksek çözünürlüklü rasterlar için (>0.01° piksel) önce 1km'ye
    GDAL Warp ile indirger, ardından örnekler.
    """
    import rasterio

    with rasterio.open(raster_path) as src:
        res = src.res            # (res_x, res_y) derece
        raster_crs = src.crs.to_epsg()
        nd = src.nodata if src.nodata is not None else -9999

    # 30m raster için önce 1km'ye indir (zonal ortalaması için yeterli proxy)
    if max(res) < 0.005 and tmp_1km is not None:  # <0.5km piksel → indir
        if not tmp_1km.exists():
            from osgeo import gdal as _gdal
            _gdal.UseExceptions()
            _ds = _gdal.Warp(
                str(tmp_1km), str(raster_path),
                xRes=0.009, yRes=0.009,
                resampleAlg=_gdal.GRA_Average,
                dstNodata=nd,
                creationOptions=["COMPRESS=LZW"],
            )
            _ds = None
        read_path = tmp_1km
    else:
        read_path = raster_path

    with rasterio.open(read_path) as src:
        nd = src.nodata if src.nodata is not None else -9999
        # Koordinatları gerekirse dönüştür
        if src.crs.to_epsg() != 4326:
            from pyproj import Transformer
            tr = Transformer.from_crs("EPSG:4326", src.crs.to_epsg(), always_xy=True)
            xs, ys = tr.transform(coords_wgs84[:, 0], coords_wgs84[:, 1])
            coords = np.column_stack([xs, ys])
        else:
            coords = coords_wgs84
        vals = np.array([v[0] for v in src.sample(coords, indexes=1)], dtype=np.float64)

    vals = np.where(vals == nd, np.nan, vals)
    return vals


def zonal_stats_mean(grid: gpd.GeoDataFrame,
                     raster_path: Path,
                     col_name: str,
                     coords_wgs84: np.ndarray = None) -> gpd.GeoDataFrame:
    """
    Raster dosyasından her grid hücresi için ortalama değer hesaplar.
    Yüksek çözünürlüklü rasterlar için önce 1km'ye indirgeyerek centroid
    örnekleme yapar (zonal_stats'tan ~100× hızlı).
    """
    try:
        if coords_wgs84 is None:
            coords_wgs84 = _get_centroids_wgs84(grid)

        log.info(f"  [{col_name}] Centroid örnekleme: {raster_path.name}")

        tmp_1km = RASTER_DIR / f"_{raster_path.stem}_1km_tmp.tif"
        vals = _sample_raster(raster_path, coords_wgs84, tmp_1km=tmp_1km)

        nan_count = int(np.isnan(vals).sum())
        if nan_count > 0:
            median_val = float(np.nanmedian(vals))
            vals = np.where(np.isnan(vals), median_val, vals)
            log.info(f"    {nan_count:,} NaN → medyan ({median_val:.3f}) ile dolduruldu")

        grid[col_name] = vals
        log.info(f"    → Ortalama: {float(np.nanmean(vals)):.3f}, "
                 f"Std: {float(np.nanstd(vals)):.3f}")

        # Geçici 1km dosyasını temizle
        if tmp_1km.exists():
            tmp_1km.unlink()

        return grid

    except Exception as e:
        log.warning(f"  [{col_name}] Raster okunamadı ({e}), okunamadı.")
        return None


# ── Gerçek raster işleme ─────────────────────────────────────────────────────

def process_real_rasters(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Gerçek raster dosyaları varsa işler.
    K faktörü öncelik sırası:
      1. SoilGrids EPIC K faktörü (00_download_data.py ile üretilmiş)
      2. SRTM + diğer rasterlar
    Beklenen dosyalar:
      data/rasters/srtm_slope_turkey.tif  — önceden hesaplanmış eğim
      data/rasters/srtm_twi_turkey.tif    — önceden hesaplanmış TWI
      data/rasters/ndvi_turkey.tif        — MODIS MOD13A3 ortalama NDVI
      data/rasters/k_factor_turkey.tif    — SoilGrids EPIC K faktörü (tercihli)
    """
    # K faktörü: SoilGrids öncelikli, yoksa sentetik
    k_path = RASTER_DIR / "k_factor_turkey.tif"
    if k_path.exists():
        log.info("[K-FAKTÖRÜ] SoilGrids EPIC K faktörü kullanılıyor.")
    else:
        log.warning("[K-FAKTÖRÜ] SoilGrids K faktörü bulunamadı.")
        log.warning("  '00_download_data.py --only soilgrids' ile indirin.")
        log.warning("  S3 için K faktörü rasterı gerekli.")

    raster_map = {
        "slope_deg": RASTER_DIR / "srtm_slope_turkey.tif",
        "twi":       RASTER_DIR / "srtm_twi_turkey.tif",
        "ndvi_mean": RASTER_DIR / "ndvi_turkey.tif",
        "k_factor":  k_path,
    }

    # K faktörü opsiyonel — diğerleri zorunlu
    required_rasters = ["slope_deg", "twi", "ndvi_mean"]
    missing_required = [k for k in required_rasters
                        if not raster_map[k].exists()]

    if missing_required:
        log.warning(f"[RASTER] Zorunlu raster eksik: {missing_required}")
        return None

    log.info("[RASTER] Raster dosyaları işleniyor (centroid örnekleme)...")
    # Centroid koordinatları tek seferlik hesaplanır
    coords_wgs84 = _get_centroids_wgs84(grid)

    for col, path in raster_map.items():
        if not path.exists():
            raise FileNotFoundError(f"Required raster for {col} not found: {path}")
        result = zonal_stats_mean(grid, path, col, coords_wgs84=coords_wgs84)
        if result is None:
            log.warning(f"  [{col}] okunamadı.")
            continue
        grid = result

    return grid


# ── Eğim ve TWI hesaplama (SRTM raw DEM'den, GDAL + numpy) ──────────────────

def compute_slope_twi_from_srtm():
    """
    Ham SRTM mozaiğinden eğim (°) ve yaklaşık TWI hesaplar, dosya olarak kaydeder.
    - Eğim: GDAL DEMProcessing (Horn yöntemi)
    - TWI: ln(A_s / tan(beta)) — A_s: basit akümülasyon tahmini
    """
    srtm_raw  = RASTER_DIR / "srtm_turkey_raw.tif"
    slope_out = RASTER_DIR / "srtm_slope_turkey.tif"
    twi_out   = RASTER_DIR / "srtm_twi_turkey.tif"

    if not srtm_raw.exists():
        log.warning("[SRTM] Ham mozaik bulunamadi: srtm_turkey_raw.tif")
        return

    # Egim (GDAL Horn yontemi)
    if not slope_out.exists():
        log.info("[SRTM] Egim hesaplaniyor (GDAL DEMProcessing)...")
        try:
            from osgeo import gdal
            gdal.UseExceptions()
            opts = gdal.DEMProcessingOptions(
                slopeFormat="degree",
                format="GTiff",
                creationOptions=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=YES"],
            )
            ds = gdal.DEMProcessing(str(slope_out), str(srtm_raw), "slope", options=opts)
            ds = None
            log.info(f"  Egim kaydedildi: {slope_out.name}")
        except Exception as e:
            log.error(f"  Egim hesabi basarisiz: {e}")
            return
    else:
        log.info("[SRTM] Egim mevcut, atlaniyor.")

    # TWI
    if twi_out.exists():
        log.info("[SRTM] TWI mevcut, atlaniyor.")
        return

    log.info("[SRTM] TWI hesaplaniyor (1km çözünürlük)...")
    try:
        import rasterio
        import scipy.ndimage as ndimage
        from osgeo import gdal as _gdal
        _gdal.UseExceptions()

        # 1km'ye indirgeme (Türkiye ~2200×700 px) — tam DEM RAM'e sığmaz
        coarse_path = RASTER_DIR / "_srtm_1km_tmp.tif"
        _ds = _gdal.Warp(
            str(coarse_path), str(srtm_raw),
            xRes=0.009, yRes=0.009,
            resampleAlg=_gdal.GRA_Average,
            dstNodata=-9999,
            creationOptions=["COMPRESS=LZW"],
        )
        _ds = None

        with rasterio.open(coarse_path) as src:
            dem  = src.read(1).astype(np.float64)
            nd   = src.nodata if src.nodata is not None else -9999
            dem  = np.where(dem == nd, np.nan, dem)
            res_x, res_y = src.res
            meta = src.meta.copy()

        coarse_path.unlink(missing_ok=True)

        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * np.cos(np.radians(38.0))
        cell_area = abs(res_x * m_per_deg_lon) * abs(res_y * m_per_deg_lat)

        dy, dx = np.gradient(dem, res_y * m_per_deg_lat, res_x * m_per_deg_lon)
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        slope_rad = np.where(np.isnan(dem), np.nan, np.maximum(slope_rad, 0.001))

        contrib_m2 = ndimage.uniform_filter(
            np.where(np.isnan(dem), 0.0, cell_area), size=9,
        ) * 81

        twi = np.log((contrib_m2 + cell_area) / np.tan(slope_rad))
        twi = np.where(np.isnan(dem), np.nan, twi)

        meta.update({"driver": "GTiff", "dtype": "float32",
                     "nodata": -9999, "compress": "lzw", "count": 1})
        with rasterio.open(twi_out, "w", **meta) as dst:
            dst.write(np.where(np.isnan(twi), -9999, twi).astype("float32"), 1)

        log.info(f"  TWI kaydedildi: {twi_out.name}")
        log.info(f"    TWI aralik: [{np.nanmin(twi):.1f}, {np.nanmax(twi):.1f}]")
        log.warning("  NOT: Yaklasik TWI. Yayin icin SAGA GIS onerilir.")

    except Exception as e:
        log.error(f"  TWI hesabi basarisiz: {e}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    # Ham SRTM varsa önce eğim/TWI üret
    compute_slope_twi_from_srtm()

    if OUTPUT_GRID.exists():
        log.info(f"[CACHE] Fiziksel grid mevcut: {OUTPUT_GRID}")
        return gpd.read_file(OUTPUT_GRID)

    if not INPUT_GRID.exists():
        raise FileNotFoundError(f"Önce 02_grid_density.py çalıştırın: {INPUT_GRID}")

    log.info(f"[YÜKLE] {INPUT_GRID}")
    grid = gpd.read_file(INPUT_GRID)
    log.info(f"  → {len(grid):,} hücre")

    # Önce gerçek raster dene
    grid_with_real = process_real_rasters(grid.copy())

    if grid_with_real is not None:
        grid = grid_with_real
        log.info("[RASTER] Gerçek raster verisi kullanıldı.")
    else:
        raise FileNotFoundError("Terrain, NDVI and K-factor rasters are required")

    # Tüm değişkenler mevcut mu kontrol
    required = ["slope_deg", "twi", "k_factor", "ndvi_mean"]
    for col in required:
        if col not in grid.columns:
            raise ValueError(f"Değişken eksik: {col}")

    # NaN doldurma — medyan ile
    for col in required:
        n_nan = grid[col].isna().sum()
        if n_nan > 0:
            median_val = grid[col].median()
            grid[col]  = grid[col].fillna(median_val)
            log.info(f"  [{col}] {n_nan:,} NaN → medyan ({median_val:.3f}) ile dolduruldu")

    # Kaydet
    grid.to_file(OUTPUT_GRID, driver="GPKG")
    log.info(f"\n✓ Fiziksel değişkenler kaydedildi: {OUTPUT_GRID}")

    # Özet istatistik
    log.info("\n── Fiziksel Değişken Özeti ──")
    for col in required:
        log.info(f"  {col:15s}: ort={grid[col].mean():.3f}, "
                 f"std={grid[col].std():.3f}, "
                 f"min={grid[col].min():.3f}, "
                 f"max={grid[col].max():.3f}")

    return grid


if __name__ == "__main__":
    main()
