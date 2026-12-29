"""
Adım 0e: MTA Heyelan Risk Değişkeni (S5)
==========================================
MTA/OGM heyelan poligon veritabanından her 1km grid hücresi için
ağırlıklı heyelan risk skoru (S5) hesaplar.

Risk ağırlıkları (heyelan tipine göre):
  Aktif Heyelan                          → 2.0  (en yüksek risk)
  Alansal Haritalanabilen Aktif Akma     → 1.8
  Kırp, Akma, Kayma vb. Sığ Heyelan     → 1.5
  Alansal Haritalanabilen Eski Akma      → 1.2
  Eski Heyelan                           → 1.0  (tarihsel, daha düşük risk)

Yöntem:
  1. Poligonlara risk ağırlığı ata
  2. 1km (0.009°) çözünürlükte rasterize et (all_touched=True)
  3. Örtüşen heyelanları topla → ham S5 skoru
  4. Grid hücrelerine örnekle (centroid bazlı)
  5. turkey_grid_physical.gpkg'ye S5 sütunu olarak ekle

Girdi:  $FACVI_OGM_DIR/heyelan.gdb (veya HEYELAN.gdb)
        data/turkey_grid_physical.gpkg
Çıktı:  data/rasters/landslide_risk_1km.tif
        data/turkey_grid_physical.gpkg  (S5 sütunu eklenerek güncellenir)
"""

import os
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.enums import MergeAlg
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

HEYELAN_PATH  = Path(os.environ.get("FACVI_OGM_DIR", "data/ogm")) / "heyelan.gdb"
INPUT_GRID    = DATA_DIR / "turkey_grid_forest_climate.gpkg"   # step 05'in okuduğu dosya
OUTPUT_RASTER = RASTER_DIR / "landslide_risk_1km.tif"

TURKEY_BBOX = (25.5, 35.3, 45.0, 42.5)  # lon_min, lat_min, lon_max, lat_max
GRID_RES    = 0.009                       # ~1km derece

# Heyelan tipi → risk ağırlığı
RISK_WEIGHTS = {
    "Aktif Heyelan":                                        2.0,
    "Alansal Haritalanabilen Aktif Akma":                   1.8,
    "Kırp, Akma, Kayma vb. Sığ Heyelan Alanları":          1.5,
    "Alansal Haritalanabilen Eski Akma":                    1.2,
    "Eski Heyelan":                                         1.0,
}
DEFAULT_WEIGHT = 1.0


def load_heyelan(bbox: tuple) -> gpd.GeoDataFrame:
    """MTA heyelan GDB'yi yükler ve Türkiye bbox'ına kırpar."""
    log.info(f"[HEYELAN] Yükleniyor: {HEYELAN_PATH}")
    gdf = gpd.read_file(HEYELAN_PATH)
    log.info(f"  {len(gdf):,} poligon okundu | CRS: {gdf.crs}")

    # CRS WGS84'e dönüştür
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # Bbox'a kırp (hız için)
    lon_min, lat_min, lon_max, lat_max = bbox
    gdf = gdf.cx[lon_min:lon_max, lat_min:lat_max].copy()
    log.info(f"  Türkiye bbox sonrası: {len(gdf):,} poligon")

    # Tip dağılımı
    log.info("\n  Tip dağılımı:")
    for tip, cnt in gdf["tip"].value_counts().items():
        w = RISK_WEIGHTS.get(tip, DEFAULT_WEIGHT)
        log.info(f"    [{w:.1f}] {tip}: {cnt:,}")

    # Risk ağırlığı ata
    gdf["risk_weight"] = gdf["tip"].map(RISK_WEIGHTS).fillna(DEFAULT_WEIGHT)

    # Geçersiz geometrileri temizle
    gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].copy()
    # Z koordinatını kaldır (rasterize için gerekli)
    gdf.geometry = gdf.geometry.force_2d()

    log.info(f"  Geçerli poligon: {len(gdf):,}")
    return gdf


def rasterize_heyelan(gdf: gpd.GeoDataFrame, bbox: tuple) -> tuple[np.ndarray, object]:
    """
    Heyelan poligonlarını 1km grid üzerine rasterize eder.
    Örtüşen poligonların ağırlıkları toplanır (kümülatif risk).
    all_touched=True: küçük heyelanlar bile yakalanır.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    n_cols = int(round((lon_max - lon_min) / GRID_RES)) + 1
    n_rows = int(round((lat_max - lat_min) / GRID_RES)) + 1

    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_cols, n_rows)

    log.info(f"\n[RASTERİZE] {n_rows}×{n_cols} piksel ({GRID_RES}° = ~1km)")
    log.info("  all_touched=True — küçük heyelanlar dahil edildi")

    # Ağırlığa göre büyükten küçüğe sırala (büyük ağırlıklar son yazılır = baskın olur)
    gdf_sorted = gdf.sort_values("risk_weight", ascending=True)

    shapes = [(geom, weight)
              for geom, weight in zip(gdf_sorted.geometry, gdf_sorted.risk_weight)]

    # ADD modunda rasterize: örtüşen ağırlıklar toplanır
    raster = rasterize(
        shapes,
        out_shape=(n_rows, n_cols),
        transform=transform,
        fill=0.0,
        all_touched=True,
        dtype="float32",
        merge_alg=MergeAlg.add,
    )

    n_nonzero = (raster > 0).sum()
    pct_cover = n_nonzero / (n_rows * n_cols) * 100
    log.info(f"  Heyelan kapsama: {n_nonzero:,} piksel ({pct_cover:.1f}%)")
    log.info(f"  Değer aralığı: 0 – {raster.max():.2f}")

    return raster, transform


def save_raster(raster: np.ndarray, transform: object):
    """Heyelan risk rasterını GeoTIFF olarak kaydeder."""
    from rasterio.crs import CRS
    profile = {
        "driver":    "GTiff",
        "dtype":     "float32",
        "width":     raster.shape[1],
        "height":    raster.shape[0],
        "count":     1,
        "crs":       CRS.from_epsg(4326),
        "transform": transform,
        "nodata":    -9999.0,
        "compress":  "lzw",
    }
    with rasterio.open(OUTPUT_RASTER, "w", **profile) as dst:
        dst.write(raster, 1)
    log.info(f"\n[KAYDET] {OUTPUT_RASTER}")


def sample_raster_at_grid(grid: gpd.GeoDataFrame,
                           raster: np.ndarray,
                           transform: object) -> np.ndarray:
    """
    Her grid hücresinin merkezine karşılık gelen raster değerini döndürür.
    Centroid koordinatlarını kullanır (geometry.centroid).
    """
    from rasterio.transform import rowcol

    centroids = grid.geometry.centroid
    lons = centroids.x.values
    lats = centroids.y.values

    rows, cols = rowcol(transform, lons, lats)

    n_rows, n_cols = raster.shape
    rows = np.clip(rows, 0, n_rows - 1)
    cols = np.clip(cols, 0, n_cols - 1)

    return raster[rows, cols]


def main():
    # ── 1. Heyelan poligonlarını yükle ───────────────────────────────────────
    gdf = load_heyelan(TURKEY_BBOX)

    # ── 2. Rasterize et ──────────────────────────────────────────────────────
    if OUTPUT_RASTER.exists():
        log.info(f"\n[CACHE] Heyelan raster mevcut: {OUTPUT_RASTER}")
        with rasterio.open(OUTPUT_RASTER) as src:
            raster    = src.read(1)
            transform = src.transform
        log.info(f"  {(raster > 0).sum():,} heyelan pikseli")
    else:
        raster, transform = rasterize_heyelan(gdf, TURKEY_BBOX)
        save_raster(raster, transform)

    # ── 3. Grid hücrelerine örnekle ──────────────────────────────────────────
    log.info(f"\n[GRID] {INPUT_GRID} yükleniyor...")
    grid = gpd.read_file(INPUT_GRID)
    log.info(f"  {len(grid):,} grid hücresi")

    s5_raw = sample_raster_at_grid(grid, raster, transform)

    n_heyelan  = (s5_raw > 0).sum()
    pct_heyelan = n_heyelan / len(grid) * 100
    log.info(f"\n  Heyelanlı grid hücresi: {n_heyelan:,} ({pct_heyelan:.1f}%)")
    log.info(f"  S5 raw — min={s5_raw.min():.3f}  max={s5_raw.max():.3f}  mean={s5_raw.mean():.4f}")

    grid["landslide_risk"] = s5_raw.astype("float32")

    # ── 4. Güncellemiş grid'i kaydet ─────────────────────────────────────────
    grid.to_file(INPUT_GRID, driver="GPKG")
    log.info(f"\n[GÜNCELLE] {INPUT_GRID} → landslide_risk sütunu eklendi")

    # Özet istatistikler
    log.info("\n── Heyelan Risk İstatistikleri ──")
    bins = [0, 0.001, 0.5, 1.0, 1.5, 2.0, 99]
    labels = ["Yok (0)", "Düşük (0–0.5)", "Orta (0.5–1.0)",
              "Yüksek (1.0–1.5)", "Çok Yüksek (1.5–2.0)", "Kritik (>2.0)"]
    for lo, hi, lbl in zip(bins[:-1], bins[1:], labels):
        mask = (s5_raw >= lo) & (s5_raw < hi) if hi < 99 else (s5_raw >= lo)
        cnt  = mask.sum()
        log.info(f"  {lbl:25s}: {cnt:7,} hücre ({cnt/len(grid)*100:5.1f}%)")


if __name__ == "__main__":
    main()
