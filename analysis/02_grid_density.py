"""
RVI Pipeline — Adım 2: 1 km² Grid Oluşturma ve Yol Yoğunluğu
==============================================================
Türkiye sınırları içinde 1 km × 1 km grid hücreleri oluşturur.
Her hücreye OSM yol yoğunluğu (m/km²) ve yüzey kalite oranı atar.

Girdi:  data/osm_forest_roads_turkey.gpkg
Çıktı:  data/turkey_grid_1km.gpkg
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Ayarlar ──────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
INPUT_ROADS = DATA_DIR / "osm_forest_roads_turkey.gpkg"
OUTPUT_GRID = DATA_DIR / "turkey_grid_1km.gpkg"

# Türkiye için UTM Zone 36N (EPSG:32636) — metre cinsinden hesaplama
CRS_METRIC = "EPSG:32636"
CRS_GEO    = "EPSG:4326"

# Grid hücre boyutu (metre)
CELL_SIZE = 1000  # 1 km


# ── Türkiye sınırı ────────────────────────────────────────────────────────────

def get_turkey_boundary() -> gpd.GeoDataFrame:
    """
    OSM'den Türkiye idari sınırını indirir.
    İlk çalıştırmada indirir, sonrasında cache kullanır.
    """
    cache_file = DATA_DIR / "turkey_boundary.gpkg"
    if cache_file.exists():
        log.info("[CACHE] Türkiye sınırı mevcut.")
        return gpd.read_file(cache_file)

    log.info("[OSM] Türkiye sınırı indiriliyor...")
    import osmnx as ox
    boundary = ox.geocode_to_gdf("Turkey")
    boundary = boundary.to_crs(CRS_GEO)
    boundary.to_file(cache_file, driver="GPKG")
    log.info("  → Türkiye sınırı kaydedildi.")
    return boundary


# ── Grid oluşturma ────────────────────────────────────────────────────────────

def create_grid(boundary_gdf: gpd.GeoDataFrame, cell_size: int = CELL_SIZE) -> gpd.GeoDataFrame:
    """
    Türkiye sınırı içinde kalan 1 km² grid hücrelerini oluşturur.
    """
    # Metrik CRS'e çevir
    boundary_proj = boundary_gdf.to_crs(CRS_METRIC)
    bounds = boundary_proj.total_bounds  # (minx, miny, maxx, maxy)

    minx, miny, maxx, maxy = bounds
    log.info(f"[GRİD] Kapsam: {(maxx-minx)/1000:.0f} km × {(maxy-miny)/1000:.0f} km")

    # Grid koordinatları
    x_coords = np.arange(minx, maxx, cell_size)
    y_coords = np.arange(miny, maxy, cell_size)

    log.info(f"[GRİD] Toplam potansiyel hücre: {len(x_coords) * len(y_coords):,}")

    # Hücre geometrileri oluştur
    cells = []
    for x in x_coords:
        for y in y_coords:
            cells.append({
                "geometry": box(x, y, x + cell_size, y + cell_size),
                "cell_id":  f"{int(x)}_{int(y)}",
                "centroid_x": x + cell_size / 2,
                "centroid_y": y + cell_size / 2,
            })

    grid = gpd.GeoDataFrame(cells, crs=CRS_METRIC)

    # Türkiye sınırı içinde kalanları seç (clip)
    log.info("[GRİD] Türkiye sınırına kırpılıyor...")
    turkey_union = boundary_proj.union_all()
    grid = grid[grid.geometry.intersects(turkey_union)].copy()
    grid = grid.reset_index(drop=True)

    log.info(f"[GRİD] Türkiye içinde hücre: {len(grid):,}")
    return grid


# ── Yol yoğunluğu hesaplama ──────────────────────────────────────────────────

def calculate_road_density(grid: gpd.GeoDataFrame,
                           roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Her grid hücresi için:
    - N1: Toplam yol uzunluğu (m/km²)  → road_density_m_km2
    - N2: Ağırlıklı yüzey kalite skoru → surface_quality_score
    """
    log.info("[YOĞUNLUK] Projeksiyon uyumu sağlanıyor...")

    # Her iki katman da metrik CRS'te olmalı
    if roads.crs != CRS_METRIC:
        roads = roads.to_crs(CRS_METRIC)
    if grid.crs != CRS_METRIC:
        grid = grid.to_crs(CRS_METRIC)

    log.info("[YOĞUNLUK] Uzamsal kesişim hesaplanıyor...")

    # Spatial join ile kesişim — yol hangi hücrede?
    # Her yol segmentini hücrelerle kesiştir
    roads_clip = gpd.overlay(roads[["geometry", "surface_score", "length_m"]],
                              grid[["geometry", "cell_id"]],
                              how="intersection")

    # Kesişim sonrası gerçek uzunlukları yeniden hesapla
    roads_clip["seg_length_m"] = roads_clip.geometry.length

    log.info(f"  → Kesişim segmenti: {len(roads_clip):,}")

    # Hücre bazında topla
    agg = roads_clip.groupby("cell_id").agg(
        total_length_m=("seg_length_m", "sum"),
        # Ağırlıklı yüzey skoru: uzunluk × kalite / toplam uzunluk
        weighted_surface=("seg_length_m", lambda x:
            np.average(
                roads_clip.loc[x.index, "surface_score"],
                weights=x
            ) if x.sum() > 0 else np.nan
        ),
    ).reset_index()

    # Grid'e aktar
    grid = grid.merge(agg, on="cell_id", how="left")

    # Yol olmayan hücreler → sıfır yoğunluk
    grid["total_length_m"]  = grid["total_length_m"].fillna(0)
    grid["weighted_surface"] = grid["weighted_surface"].fillna(0)

    # N1: m/km² (hücre 1 km² olduğu için doğrudan = m/hücre)
    grid["road_density_m_km2"] = grid["total_length_m"]  # zaten m/km²

    # N2: Yüzey kalite skoru
    grid["surface_quality"]    = grid["weighted_surface"]

    # İstatistik özeti
    has_roads = grid["road_density_m_km2"] > 0
    log.info(f"[YOĞUNLUK] Yol içeren hücre: {has_roads.sum():,} ({has_roads.mean()*100:.1f}%)")
    log.info(f"  Ortalama yoğunluk (yol olan): {grid.loc[has_roads, 'road_density_m_km2'].mean():.0f} m/km²")
    log.info(f"  Max yoğunluk: {grid['road_density_m_km2'].max():.0f} m/km²")

    return grid


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    if OUTPUT_GRID.exists():
        log.info(f"[CACHE] Grid mevcut: {OUTPUT_GRID}")
        return gpd.read_file(OUTPUT_GRID)

    # 1. Türkiye sınırı
    boundary = get_turkey_boundary()

    # 2. Grid oluştur
    grid = create_grid(boundary)

    # 3. Yol verisi
    if not INPUT_ROADS.exists():
        raise FileNotFoundError(f"Önce 01_osm_download.py çalıştırın: {INPUT_ROADS}")
    log.info(f"[YÜKLE] {INPUT_ROADS}")
    roads = gpd.read_file(INPUT_ROADS)
    log.info(f"  → {len(roads):,} segment")

    # 4. Yoğunluk hesapla
    grid = calculate_road_density(grid, roads)

    # 5. WGS84'e geri dönüştür (harita için)
    grid_geo = grid.to_crs(CRS_GEO)

    # 6. Kaydet
    grid_geo.to_file(OUTPUT_GRID, driver="GPKG")
    log.info(f"\n✓ Grid kaydedildi: {OUTPUT_GRID}")
    log.info(f"  Toplam hücre: {len(grid_geo):,}")

    return grid_geo


if __name__ == "__main__":
    main()
