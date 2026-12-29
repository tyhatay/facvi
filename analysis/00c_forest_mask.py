"""
Adım 0c: Orman Maskesi (ESA WorldCover 2021)
=============================================
ESA WorldCover 2021 verisi kullanarak Türkiye için 1km çözünürlüklü
orman maskesi oluşturur. Veri AWS S3'te COG formatında — authentication yok.

Sınıf 10 = Tree cover (orman eşdeğeri)

URL: https://esa-worldcover.s3.amazonaws.com/v200/2021/map/
     esa_worldcover_10m_2021_v200_N{lat}E{lon}_Map.tif

Çıktı: data/rasters/forest_mask_1km.tif  (1=orman, 0=orman değil)
"""

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.crs import CRS
from affine import Affine
from pathlib import Path
import logging
import os

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
RASTER_DIR = DATA_DIR / "rasters"
RASTER_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT     = RASTER_DIR / "forest_mask_1km.tif"

TURKEY_BBOX  = (25.5, 35.8, 44.8, 42.2)  # minlon, minlat, maxlon, maxlat
TREE_CLASS   = 10                          # ESA WorldCover "Tree cover"
TARGET_RES   = 0.009                       # ~1km derece

# ESA WorldCover 2021 tile URL şablonu
# S3 bucket: s3.eu-central-1.amazonaws.com  /  büyük harf ESA_WorldCover
# Tile adı: N{lat:02d}E{lon:03d} — her tile 3°×3°, lower-left köşe
BASE_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
            "ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif")


def tile_urls_for_bbox(minlon, minlat, maxlon, maxlat):
    """Bounding box'ı kapsayan tüm tile URL'lerini döndürür."""
    urls = []
    # ESA WorldCover tile'ları 3° × 3°, sol-alt köşe koordinatına göre adlandırılmış
    lat_start = (int(minlat) // 3) * 3
    lon_start = (int(minlon) // 3) * 3
    lat_end   = (int(maxlat) // 3) * 3
    lon_end   = (int(maxlon) // 3) * 3

    for lat in range(lat_start, lat_end + 1, 3):
        for lon in range(lon_start, lon_end + 1, 3):
            url = BASE_URL.format(lat=lat, lon=lon)
            urls.append((lat, lon, url))
    return urls


def read_tile_at_1km(url: str) -> tuple[np.ndarray, object] | None:
    """
    COG tile'ını 1km'ye karşılık gelen overview seviyesinden okur.
    10m native → overview 6 ≈ 640m → overview 7 ≈ 1280m
    Biz 1000m istiyoruz: out_shape ile doğrudan örnekleme yaparız.
    """
    try:
        env = rasterio.Env(
            GDAL_HTTP_UNSAFESSL="YES",
            GDAL_HTTP_TIMEOUT="30",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        )
        with env:
            with rasterio.open(f"/vsicurl/{url}") as src:
                # Tile boyutu: 3° × 3° → ~333 × 333 piksel @ 1km
                lon_range = 3.0
                lat_range = 3.0
                n_cols = int(round(lon_range / TARGET_RES))
                n_rows = int(round(lat_range / TARGET_RES))

                data = src.read(
                    1,
                    out_shape=(n_rows, n_cols),
                    resampling=Resampling.mode,  # majority vote
                )
                # Ölçekli transform
                scale_x = src.width  / n_cols
                scale_y = src.height / n_rows
                new_transform = src.transform * src.transform.scale(scale_x, scale_y)

                # Orman maskesi
                forest = (data == TREE_CLASS).astype(np.uint8)
                return forest, new_transform, src.crs

    except Exception as e:
        log.warning(f"  Tile okunamadi: {url.split('/')[-1]}  ({e})")
        return None


def build_mosaic(tile_results: list) -> tuple[np.ndarray, object]:
    """Tile dizilerini birleştirerek Türkiye mozaiğini oluşturur."""
    # Hedef grid boyutu
    lon_min, lat_min, lon_max, lat_max = TURKEY_BBOX
    n_cols = int(round((lon_max - lon_min) / TARGET_RES)) + 1
    n_rows = int(round((lat_max - lat_min) / TARGET_RES)) + 1

    dst_transform = Affine(TARGET_RES, 0, lon_min,
                           0, -TARGET_RES, lat_max)
    dst = np.zeros((n_rows, n_cols), dtype=np.uint8)

    dst_crs = CRS.from_epsg(4326)

    for forest_tile, src_transform, src_crs in tile_results:
        if forest_tile is None:
            continue
        tmp = np.zeros((n_rows, n_cols), dtype=np.uint8)
        reproject(
            source=forest_tile,
            destination=tmp,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.mode,
        )
        dst = np.maximum(dst, tmp)  # OR birleştirme

    return dst, dst_transform


def main():
    if OUTPUT.exists():
        log.info(f"[CACHE] Orman maskesi mevcut: {OUTPUT}")
        with rasterio.open(OUTPUT) as src:
            d = src.read(1)
            log.info(f"  {(d==1).sum():,} orman pikseli ({(d==1).mean()*100:.1f}%)")
        return

    # Türkiye'yi kapsayan tile URL'leri
    tiles = tile_urls_for_bbox(*TURKEY_BBOX)
    log.info(f"[ESA WorldCover] {len(tiles)} tile okunacak...")

    tile_results = []
    ok = 0
    for lat, lon, url in tiles:
        log.info(f"  N{lat:02d}E{lon:03d}: {url.split('/')[-1]}")
        result = read_tile_at_1km(url)
        if result is not None:
            tile_results.append(result)
            ok += 1
        else:
            tile_results.append(None)

    log.info(f"  {ok}/{len(tiles)} tile basariyla okundu")

    if ok == 0:
        log.error("Hic tile okunamadi! Internet baglantisini kontrol edin.")
        raise RuntimeError("ESA WorldCover tile indirme basarisiz")

    log.info("[MOZAİK] Tile'lar birleştiriliyor...")
    forest_mosaic, dst_transform = build_mosaic(
        [r for r in tile_results if r is not None]
    )

    n_rows = forest_mosaic.shape[0]
    n_cols = forest_mosaic.shape[1]
    forest_pct = forest_mosaic.mean() * 100
    log.info(f"  Mozaik: {n_rows}x{n_cols}  Orman: {forest_pct:.1f}%")

    # Kaydet
    profile = {
        "driver":    "GTiff",
        "dtype":     "uint8",
        "width":     n_cols,
        "height":    n_rows,
        "count":     1,
        "crs":       CRS.from_epsg(4326),
        "transform": dst_transform,
        "nodata":    255,
        "compress":  "lzw",
    }
    with rasterio.open(OUTPUT, "w", **profile) as dst:
        dst.write(forest_mosaic, 1)

    log.info(f"\n[TAMAM] {OUTPUT}")
    log.info(f"  {(forest_mosaic==1).sum():,} orman pikseli / {n_rows*n_cols:,} toplam")


if __name__ == "__main__":
    main()
