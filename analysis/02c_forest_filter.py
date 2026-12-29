"""
Adım 2c: Orman Grid Filtresi
=============================
turkey_grid_climate.gpkg'yi orman maskesi + 2km buffer ile filtreler.
Yalnızca ormanlık alanlardaki (veya 2km içindeki) hücreler tutulur.

Girdi:  data/turkey_grid_climate.gpkg
        data/rasters/forest_mask_1km.tif
Çıktı:  data/turkey_grid_forest_climate.gpkg
"""

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.sample import sample_gen
from shapely.geometry import box
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
RASTER_DIR = DATA_DIR / "rasters"

INPUT_GRID   = DATA_DIR / "turkey_grid_climate.gpkg"
FOREST_MASK  = RASTER_DIR / "forest_mask_1km.tif"
OUTPUT_GRID  = DATA_DIR / "turkey_grid_forest_climate.gpkg"

BUFFER_KM    = 2.0          # orman sınırı etrafında buffer (km)
BUFFER_DEG   = BUFFER_KM / 111.0  # 1 derece ≈ 111 km


def sample_forest_mask(grid: gpd.GeoDataFrame, mask_path: Path) -> np.ndarray:
    """
    Her hücre centroid'inde orman maskesini örnekler.
    2km buffer için: piksel + komşularına bak.
    Döndürür: 0/1 dizisi (1=orman içinde veya buffer'da)
    """
    centroids = grid.geometry.centroid
    coords = list(zip(centroids.x, centroids.y))

    log.info(f"  Orman maskesi örnekleniyor: {len(coords):,} nokta")

    with rasterio.open(mask_path) as src:
        res = src.res[0]  # derece cinsinden piksel boyutu (~0.009)
        buf_pixels = max(1, int(np.ceil(BUFFER_DEG / res)))
        log.info(f"  Buffer: {BUFFER_KM}km ≈ {buf_pixels} piksel (res={res:.4f}°)")

        # Centroid değerleri
        gen = src.sample(coords, indexes=1)
        center_vals = np.array([v[0] for v in gen], dtype=np.uint8)

        # Buffer: komşu pikseller için max değer al
        # Koordinat → piksel indeks → komşuluk penceresi
        rows, cols = zip(*[src.index(x, y) for x, y in coords])
        rows = np.array(rows)
        cols = np.array(cols)

        data = src.read(1)
        h, w = data.shape

        forest_in_buf = np.zeros(len(coords), dtype=np.uint8)

        for offset_r in range(-buf_pixels, buf_pixels + 1):
            for offset_c in range(-buf_pixels, buf_pixels + 1):
                # Dairesel buffer yaklaşımı
                if offset_r**2 + offset_c**2 > buf_pixels**2:
                    continue
                r2 = np.clip(rows + offset_r, 0, h - 1)
                c2 = np.clip(cols + offset_c, 0, w - 1)
                vals = data[r2, c2]
                forest_in_buf = np.maximum(forest_in_buf, (vals == 1).astype(np.uint8))

    log.info(f"  Orman/buffer içi: {forest_in_buf.sum():,} / {len(forest_in_buf):,} "
             f"({forest_in_buf.mean()*100:.1f}%)")
    return forest_in_buf


def main():
    if OUTPUT_GRID.exists():
        log.info(f"[CACHE] Orman grid mevcut: {OUTPUT_GRID}")
        gdf = gpd.read_file(OUTPUT_GRID)
        log.info(f"  {len(gdf):,} orman hücresi")
        return

    if not INPUT_GRID.exists():
        raise FileNotFoundError(f"Önce pipeline adım 4'ü çalıştırın: {INPUT_GRID}")
    if not FOREST_MASK.exists():
        raise FileNotFoundError(f"Önce 00c_forest_mask.py çalıştırın: {FOREST_MASK}")

    log.info(f"[YÜKLE] {INPUT_GRID.name}")
    grid = gpd.read_file(INPUT_GRID)
    n_orig = len(grid)
    log.info(f"  → {n_orig:,} hücre")

    # Orman maskesini örnekle
    forest_flag = sample_forest_mask(grid, FOREST_MASK)

    # Filtrele
    grid_forest = grid[forest_flag == 1].reset_index(drop=True)
    n_forest = len(grid_forest)
    log.info(f"\n  Orman filtresi sonrası: {n_forest:,} hücre "
             f"({n_forest/n_orig*100:.1f}%  →  {n_orig-n_forest:,} hücre kaldırıldı)")

    # Dağılım özeti
    log.info("\n  Filtre sonrası değişken özeti:")
    for col in ["slope_deg", "twi", "ndvi_mean", "road_density_m_km2",
                "surface_quality", "dist_stream_m"]:
        if col in grid_forest.columns:
            arr = grid_forest[col].values.astype(float)
            arr = arr[~np.isnan(arr)]
            log.info(f"    {col:25s}: min={arr.min():.3f}  max={arr.max():.3f}  "
                     f"mean={arr.mean():.3f}")

    zero_density = (grid_forest["road_density_m_km2"] == 0).mean() * 100
    log.info(f"\n  Sıfır yol yoğunluğu: {zero_density:.1f}% "
             f"(tüm grid: 50.0%)")

    # Kaydet
    grid_forest.to_file(OUTPUT_GRID, driver="GPKG")
    log.info(f"\n[KAYDET] {OUTPUT_GRID}")
    log.info(f"  {n_forest:,} orman hücresi kaydedildi.")


if __name__ == "__main__":
    main()
