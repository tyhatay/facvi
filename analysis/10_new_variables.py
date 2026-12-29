"""
RVI Pipeline — Adım 10: Yeni Değişkenler Hesaplama
====================================================
Mevcut iklim grid'ine 4 yeni değişken sütunu ekler:

  C4  — BIO15 Δ (yağış mevsimselliği değişimi)
          WorldClim CMIP6 band 15 — future vs. baseline
  N3  — OGM Drenaj ağına mesafe  [dist_ogm_drenaj_m]
          HAVZALAR.gdb → Drenaj katmanı (HydroRIVERS yerine)
  N4  — Yangın kulesi mesafesi   [dist_yangin_kulesi_m]
          YANGIN.gdb → YANGIN_KULESI (815 kule)
  N5  — TKE merkezi mesafesi     [dist_tke_m]
          YAYIN_TOPLU_KORUMA.gdb → TKE_MERKEZI (1045 merkez)

Girdi:  data/turkey_grid_forest_climate.gpkg (veya turkey_grid_climate.gpkg)
        data/worldclim/baseline/  (BIO15 yoksa indirilir)
        data/worldclim/ssp*/      (mevcut CMIP6 çok bantlı TIF'ler)
        $FACVI_OGM_DIR/HAVZALAR.gdb
        $FACVI_OGM_DIR/YANGIN.gdb
        $FACVI_OGM_DIR/YAYIN_TOPLU_KORUMA.gdb

Çıktı:  Girdi dosyasına yeni sütunlar eklenir (üzerine yazılır).

Sonraki adım:
  data/turkey_rvi_all_scenarios.gpkg dosyasını sil, ardından:
  python scripts/05_entropy_rvi.py
"""

import os
import geopandas as gpd
import numpy as np
from pathlib import Path
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Yollar ───────────────────────────────────────────────────────────────────

DATA_DIR   = Path("data")
WC_DIR     = DATA_DIR / "worldclim"
CRS_METRIC = "EPSG:32636"   # UTM Zone 36N — Türkiye için metrik CRS

OGM_BASE   = Path(os.environ.get("FACVI_OGM_DIR", "data/ogm"))
GDB_HAVZA  = OGM_BASE / "HAVZALAR.gdb"
GDB_YANGIN = OGM_BASE / "YANGIN.gdb"
GDB_TKE    = OGM_BASE / "YAYIN_TOPLU_KORUMA.gdb"

MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]

SCENARIOS = {
    "ssp245_2050": "ssp245_50",
    "ssp245_2100": "ssp245_90",
    "ssp585_2050": "ssp585_50",
    "ssp585_2100": "ssp585_90",
}


# ── Yardımcı: Centroid koordinatları (WGS84) ─────────────────────────────────

def get_centroids_wgs84(grid: gpd.GeoDataFrame) -> np.ndarray:
    geo = grid.to_crs("EPSG:4326")
    cx  = geo.geometry.centroid.x.values
    cy  = geo.geometry.centroid.y.values
    return np.column_stack([cx, cy])


# ── Yardımcı: Raster centroid örnekleme ──────────────────────────────────────

def sample_raster(raster_path: Path, coords_wgs84: np.ndarray, band: int = 1) -> np.ndarray:
    """WorldClim centroid örnekleme — 04_climate_deltas.py ile aynı yöntem."""
    import rasterio
    with rasterio.open(raster_path) as src:
        if src.crs.to_epsg() != 4326:
            from pyproj import Transformer
            tr     = Transformer.from_crs("EPSG:4326", src.crs.to_epsg(), always_xy=True)
            xs, ys = tr.transform(coords_wgs84[:, 0], coords_wgs84[:, 1])
            coords = np.column_stack([xs, ys])
        else:
            coords = coords_wgs84
        nd   = src.nodata if src.nodata is not None else -9999
        bidx = min(band, src.count)
        vals = np.array([v[0] for v in src.sample(coords, indexes=bidx)], dtype=np.float64)
        vals = np.where(vals == nd, np.nan, vals)
    return vals


# ── C4: BIO15 Δ (yağış mevsimselliği) ───────────────────────────────────────

def get_bio15_baseline(wc_dir: Path):
    """
    Baseline BIO15 TIF dosyasını döndürür; yoksa WorldClim zip'ten indirir.
    Başarısız olursa None döndürür (C4 daha sonra eklenebilir).
    """
    import requests, zipfile, io

    base_dir = wc_dir / "baseline"
    for fname in ["wc2.1_2.5m_bio15.tif", "wc2.1_2.5m_bio_15.tif"]:
        p = base_dir / fname
        if p.exists():
            log.info(f"  [CACHE] BIO15 baseline: {p.name}")
            return p

    base_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_dir / "wc2.1_2.5m_bio15.tif"

    # Önce bireysel dosyayı dene
    direct_urls = [
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio15.tif",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio_15.tif",
    ]
    for url in direct_urls:
        try:
            log.info(f"  [İNDİR] {url}")
            r = requests.get(url, stream=True, timeout=60)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
            if out_path.stat().st_size > 1_000_000:
                log.info(f"  ✓ BIO15 indirildi: {out_path.stat().st_size / 1e6:.1f} MB")
                return out_path
        except Exception as e:
            log.warning(f"  Bireysel URL başarısız: {e}")
            if out_path.exists():
                out_path.unlink()

    # Zip dosyasından bio15'i çıkar
    zip_url = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip"
    try:
        log.info(f"  [İNDİR] Bio zip (tüm değişkenler): {zip_url}")
        r = requests.get(zip_url, stream=True, timeout=300)
        r.raise_for_status()
        content = b"".join(r.iter_content(chunk_size=65536))
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            matches = [n for n in zf.namelist() if "bio_15" in n or "bio15" in n]
            if matches:
                target = matches[0]
                log.info(f"  Zip içinden çıkarılıyor: {target}")
                data = zf.read(target)
                with open(out_path, "wb") as f:
                    f.write(data)
                log.info(f"  ✓ BIO15 zip'ten çıkarıldı: {out_path.stat().st_size / 1e6:.1f} MB")
                return out_path
    except Exception as e:
        log.warning(f"  Zip indirme başarısız: {e}")

    log.warning("  [UYARI] BIO15 baseline indirilemedi — C4 bu çalışmada atlanıyor.")
    log.warning("  Manuel indirme: https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip")
    log.warning(f"  Hedef: {out_path}")
    return None


def compute_c4(grid: gpd.GeoDataFrame, coords: np.ndarray) -> gpd.GeoDataFrame:
    """
    C4 = BIO15_future - BIO15_baseline (yağış mevsimselliği Δ)
    Pozitif delta → yağış daha yoğunlaşıyor → yüksek risk.
    4 senaryo × 4 model ortalaması = 4 sütun: C4_ssp245_2050 vb.
    """
    new_cols = [f"C4_{sc}" for sc in SCENARIOS]
    if all(c in grid.columns for c in new_cols):
        log.info("[C4] Tüm sütunlar mevcut — atlanıyor.")
        return grid

    log.info("\n[C4] BIO15 yağış mevsimselliği delta hesaplanıyor...")

    bio15_path = get_bio15_baseline(WC_DIR)
    if bio15_path is None:
        log.warning("  [C4] Baseline yok — C4 atlanıyor. 10_new_variables.py tekrar çalıştırıldığında eklenecek.")
        return grid
    baseline   = sample_raster(bio15_path, coords, band=1)
    log.info(f"  Baseline BIO15: ort={np.nanmean(baseline):.2f}  "
             f"std={np.nanstd(baseline):.2f}  "
             f"(NaN: {np.isnan(baseline).sum():,})")

    for sc_key, sc_folder in SCENARIOS.items():
        col = f"C4_{sc_key}"
        if col in grid.columns:
            log.info(f"  [CACHE] {col} mevcut.")
            continue

        sc_dir = WC_DIR / sc_folder
        model_vals = []
        for model in MODELS:
            candidates = list(sc_dir.glob(f"*{model}*.tif"))
            if not candidates:
                log.warning(f"  [{sc_key}] {model}: TIF bulunamadı, atlanıyor.")
                continue
            arr = sample_raster(candidates[0], coords, band=15)  # band 15 = BIO15
            model_vals.append(arr)

        if not model_vals:
            log.warning(f"  [{sc_key}] Model verisi yok — sıfır atanıyor.")
            grid[col] = 0.0
            continue

        future   = np.nanmean(np.stack(model_vals), axis=0)
        delta    = future - baseline
        grid[col] = delta

        nan_frac = np.isnan(delta).mean() * 100
        log.info(f"  {col}: {len(model_vals)} model  |  "
                 f"Δort={np.nanmean(delta):.2f}  Δstd={np.nanstd(delta):.2f}  "
                 f"NaN:{nan_frac:.1f}%")

    return grid


# ── Proximity (N3, N4, N5): sjoin_nearest ────────────────────────────────────

def compute_proximity(grid: gpd.GeoDataFrame,
                      features: gpd.GeoDataFrame,
                      col_name: str,
                      label: str,
                      invert_direction: str = "farther") -> gpd.GeoDataFrame:
    """
    Grid centroidlerinden feature'lara en yakın mesafeyi hesaplar (metre).

    invert_direction:
      "farther" → uzak = yüksek risk  (N4, N5: yangın altyapısından uzak)
      "closer"  → yakın = yüksek risk (N3: dere yakınlığı = taşkın riski)
    """
    if col_name in grid.columns and grid[col_name].notna().sum() > 0:
        log.info(f"  [CACHE] {col_name} zaten mevcut — atlanıyor.")
        return grid

    log.info(f"\n[{label}] {col_name} hesaplanıyor (risk yönü: {invert_direction})...")

    grid_m     = grid.to_crs(CRS_METRIC)
    features_m = features.to_crs(CRS_METRIC)

    centroids = grid_m.copy()
    centroids.geometry = grid_m.geometry.centroid

    log.info(f"  {len(centroids):,} centroid → {len(features_m):,} feature")

    joined = centroids[["geometry"]].sjoin_nearest(
        features_m[["geometry"]],
        how="left",
        distance_col=col_name,
    )
    # Birden fazla eşit mesafe olabilir → ilkini tut
    joined = joined[~joined.index.duplicated(keep="first")]

    grid[col_name] = joined[col_name].values

    nan_count = grid[col_name].isna().sum()
    if nan_count > 0:
        med = grid[col_name].median()
        grid[col_name] = grid[col_name].fillna(med)
        log.info(f"  {nan_count:,} NaN → medyan ({med:.0f} m)")

    pct5  = np.percentile(grid[col_name], 5)
    pct95 = np.percentile(grid[col_name], 95)
    log.info(f"  ✓ {col_name}: ort={grid[col_name].mean():.0f}m  "
             f"P5={pct5:.0f}m  P95={pct95:.0f}m  max={grid[col_name].max():.0f}m")
    return grid


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    # Girdi: forest-filtreli grid tercih edilir
    candidates = [
        DATA_DIR / "turkey_grid_forest_climate.gpkg",
        DATA_DIR / "turkey_grid_climate.gpkg",
    ]
    grid_path = next((p for p in candidates if p.exists()), None)
    if grid_path is None:
        raise FileNotFoundError(
            f"Grid bulunamadı. Beklenen: {candidates[0]} veya {candidates[1]}")

    log.info(f"[YÜKLE] {grid_path.name}")
    grid = gpd.read_file(grid_path, engine="pyogrio")
    log.info(f"  → {len(grid):,} hücre | CRS: {grid.crs}")

    mevcut_cols = [c for c in grid.columns if not c.startswith("RVI") and c != "geometry"]
    log.info(f"  Mevcut değişken sütunları: {len(mevcut_cols)}")

    # ── C4: BIO15 Δ ──────────────────────────────────────────────────────────
    coords = get_centroids_wgs84(grid)
    grid   = compute_c4(grid, coords)

    # ── N3: OGM Drenaj mesafesi ───────────────────────────────────────────────
    log.info("\n[YÜKLE] HAVZALAR.gdb → Drenaj")
    drenaj = gpd.read_file(str(GDB_HAVZA), layer="Drenaj", engine="pyogrio")
    log.info(f"  → {len(drenaj):,} drenaj segmenti | CRS: {drenaj.crs}")
    grid = compute_proximity(grid, drenaj, "dist_ogm_drenaj_m", "N3",
                             invert_direction="closer")

    # ── N4: Yangın kulesi mesafesi ────────────────────────────────────────────
    log.info("\n[YÜKLE] YANGIN.gdb → YANGIN_KULESI")
    kulesi = gpd.read_file(str(GDB_YANGIN), layer="YANGIN_KULESI", engine="pyogrio")
    log.info(f"  → {len(kulesi):,} yangın kulesi | CRS: {kulesi.crs}")
    grid = compute_proximity(grid, kulesi, "dist_yangin_kulesi_m", "N4",
                             invert_direction="farther")

    # ── N5: TKE merkezi mesafesi ──────────────────────────────────────────────
    log.info("\n[YÜKLE] YAYIN_TOPLU_KORUMA.gdb → TKE_MERKEZI")
    tke  = gpd.read_file(str(GDB_TKE), layer="TKE_MERKEZI", engine="pyogrio")
    log.info(f"  → {len(tke):,} TKE merkezi | CRS: {tke.crs}")
    grid = compute_proximity(grid, tke, "dist_tke_m", "N5",
                             invert_direction="farther")

    # ── Kaydet ───────────────────────────────────────────────────────────────
    log.info(f"\n[KAYDET] {grid_path.name} — üzerine yazılıyor...")
    grid.to_file(grid_path, driver="GPKG")

    yeni = ["C4_ssp245_2050", "C4_ssp245_2100", "C4_ssp585_2050", "C4_ssp585_2100",
            "dist_ogm_drenaj_m", "dist_yangin_kulesi_m", "dist_tke_m"]
    log.info("✓ Eklenen sütunlar:")
    for col in yeni:
        if col in grid.columns:
            nn = grid[col].notna().sum()
            log.info(f"  {col}: {nn:,} değer ({nn/len(grid)*100:.1f}%)")

    log.info("\n[SONRAKI ADIM]")
    log.info("  1. data/turkey_rvi_all_scenarios.gpkg dosyasını sil")
    log.info("  2. python scripts/05_entropy_rvi.py")


if __name__ == "__main__":
    main()
