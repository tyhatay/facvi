"""
RVI Pipeline — Adım 3b: HydroRIVERS Drenaj Mesafesi
=====================================================
Her grid hücresi için en yakın nehir/dere kanalına mesafeyi hesaplar.
HydroRIVERS v1.0 Avrupa paketi kullanır (Türkiye dahil).

Girdi:  data/turkey_grid_climate.gpkg (veya turkey_grid_physical.gpkg)
        data/rasters/hydrosheds/HydroRIVERS_v10_eu_shp/*.shp
Çıktı:  Mevcut grid dosyasına dist_stream_m sütunu eklenir
"""

import geopandas as gpd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR    = Path("data")
RASTER_DIR  = DATA_DIR / "rasters"
HYDRO_DIR   = RASTER_DIR / "hydrosheds" / "HydroRIVERS_v10_eu_shp"
CRS_METRIC  = "EPSG:32636"

TURKEY_BBOX = (25.5, 35.8, 44.8, 42.2)  # (minlon, minlat, maxlon, maxlat)


def compute_dist_stream(grid_path: Path) -> None:
    """
    grid_path dosyasına dist_stream_m sütununu ekler.
    Zaten varsa güncelleme yapmaz.
    """
    if not grid_path.exists():
        raise FileNotFoundError(f"Grid dosyası bulunamadı: {grid_path}")

    log.info(f"[YÜKLE] {grid_path.name}")
    grid = gpd.read_file(grid_path)
    log.info(f"  → {len(grid):,} hücre")

    if "dist_stream_m" in grid.columns:
        non_null = grid["dist_stream_m"].notna().sum()
        log.info(f"  [CACHE] dist_stream_m zaten mevcut ({non_null:,} değer). Atlaniyor.")
        return

    # HydroRIVERS yükle
    shp_files = list(HYDRO_DIR.glob("*.shp"))
    if not shp_files:
        log.error(f"[HATA] HydroRIVERS shapefile bulunamadı: {HYDRO_DIR}")
        log.info("  Manuel indirme: https://www.hydrosheds.org/products/hydrorivers")
        return

    shp_path = shp_files[0]
    log.info(f"[HYDRO] Yükleniyor: {shp_path.name}")

    # Türkiye bbox ile filtrele (performans için)
    from shapely.geometry import box as shapely_box
    bbox_geom = shapely_box(*TURKEY_BBOX)
    hydro = gpd.read_file(shp_path, bbox=TURKEY_BBOX)
    log.info(f"  → {len(hydro):,} nehir segmenti (Türkiye bbox)")

    if hydro.empty:
        log.error("[HATA] HydroRIVERS'da Türkiye kapsamında veri yok!")
        return

    # Metrik CRS'e geç (32636 = UTM Zone 36N)
    log.info(f"[CRS] Metrik projeksiyon: {CRS_METRIC}")
    grid_m  = grid.to_crs(CRS_METRIC)
    hydro_m = hydro.to_crs(CRS_METRIC)

    # Centroid al
    centroids = grid_m.copy()
    centroids.geometry = grid_m.geometry.centroid

    log.info("[MESAFE] En yakın nehire mesafe hesaplanıyor (sjoin_nearest)...")
    log.info(f"  Centroid: {len(centroids):,}, Nehir seg: {len(hydro_m):,}")

    # geopandas sjoin_nearest — GDAL destekli, hızlı
    joined = centroids[["geometry"]].sjoin_nearest(
        hydro_m[["geometry"]],
        how="left",
        distance_col="dist_stream_m",
    )
    # Eşit mesafeli birden fazla eşleşme olabilir → ilkini tut
    joined = joined[~joined.index.duplicated(keep="first")]

    grid["dist_stream_m"] = joined["dist_stream_m"].values
    nan_count = grid["dist_stream_m"].isna().sum()
    if nan_count > 0:
        median_dist = grid["dist_stream_m"].median()
        grid["dist_stream_m"] = grid["dist_stream_m"].fillna(median_dist)
        log.info(f"  {nan_count:,} NaN → medyan ({median_dist:.0f} m) ile dolduruldu")

    log.info(f"  Ortalama mesafe: {grid['dist_stream_m'].mean():.0f} m")
    log.info(f"  Min: {grid['dist_stream_m'].min():.0f} m, Max: {grid['dist_stream_m'].max():.0f} m")

    # Kaydet (aynı dosyaya üzerine yaz)
    grid.to_file(grid_path, driver="GPKG")
    log.info(f"✓ dist_stream_m eklendi: {grid_path.name}")


def main():
    # Adım 4 çıktısı varsa onu güncelle (daha verimli — adım 4 yeniden çalışmaz)
    climate_grid = DATA_DIR / "turkey_grid_climate.gpkg"
    physical_grid = DATA_DIR / "turkey_grid_physical.gpkg"

    if climate_grid.exists():
        compute_dist_stream(climate_grid)
    elif physical_grid.exists():
        compute_dist_stream(physical_grid)
    else:
        raise FileNotFoundError("Önce pipeline adım 3 veya 4'ü çalıştırın.")


if __name__ == "__main__":
    main()
