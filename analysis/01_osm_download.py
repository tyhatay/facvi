"""
RVI Pipeline — Adım 1: OSM Orman Yolu Ağı İndirme
===================================================
Geofabrik'ten Türkiye OSM PBF dosyasını indirir,
GDAL OGR ile track/unclassified/tertiary yolları çıkarır.

Overpass API kullanmaz — timeout/banlama riski yok.
Çıktı: data/osm_forest_roads_turkey.gpkg
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import logging
import os
import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR    = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = DATA_DIR / "osm_forest_roads_turkey.gpkg"
PBF_FILE    = DATA_DIR / "turkey-latest.osm.pbf"

GEOFABRIK_URL = "https://download.geofabrik.de/europe/turkey-latest.osm.pbf"

HIGHWAY_TYPES = {"track", "unclassified", "tertiary"}


# ── PBF indirme ──────────────────────────────────────────────────────────────

def download_pbf():
    """Geofabrik'ten Türkiye OSM PBF'ini indirir (resume desteğiyle)."""
    if PBF_FILE.exists() and PBF_FILE.stat().st_size > 100_000_000:
        log.info(f"[CACHE] PBF mevcut: {PBF_FILE.stat().st_size/1e6:.0f} MB")
        return

    import requests
    log.info(f"[İNDİR] Geofabrik Turkey PBF indiriliyor...")
    log.info(f"  URL: {GEOFABRIK_URL}")

    # Resume desteği: kısmi dosya varsa Range header gönder
    headers = {}
    mode = "wb"
    existing = PBF_FILE.stat().st_size if PBF_FILE.exists() else 0
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        log.info(f"  Resume: {existing/1e6:.0f} MB'tan devam ediliyor...")

    with requests.get(GEOFABRIK_URL, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + existing
        downloaded = existing
        with open(PBF_FILE, mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    if downloaded % (50 * 1024 * 1024) < 1024 * 1024:
                        log.info(f"  %{pct:.0f} — {downloaded/1e6:.0f}/{total/1e6:.0f} MB")

    log.info(f"  PBF indirildi: {PBF_FILE.stat().st_size/1e6:.0f} MB")


# ── PBF → GeoDataFrame ───────────────────────────────────────────────────────

OGR2OGR = os.environ.get("OGR2OGR", "ogr2ogr")


def read_roads_from_pbf() -> gpd.GeoDataFrame:
    """
    ogr2ogr ile PBF dosyasından yol segmentlerini çıkarır.
    ogr2ogr interleaved reading kullandığından büyük PBF'lerde eksiksiz çalışır.
    """
    import subprocess

    osmconf_path = Path("data") / "osmconf.ini"
    _write_osmconf(osmconf_path)

    tmp_gpkg = DATA_DIR / "_roads_tmp.gpkg"
    tmp_gpkg.unlink(missing_ok=True)

    log.info(f"[ogr2ogr] PBF → GPKG dönüşümü başlıyor...")
    log.info(f"  Girdi: {PBF_FILE.name} ({PBF_FILE.stat().st_size/1e6:.0f} MB)")

    cmd = [
        OGR2OGR,
        "-f", "GPKG",
        str(tmp_gpkg),
        str(PBF_FILE),
        "-oo", f"CONFIG_FILE={osmconf_path.resolve()}",
        "-where", "highway IN ('track', 'unclassified', 'tertiary')",
        "lines",
        "--config", "OSM_MAX_TMPFILE_SIZE", "2000",
        "--config", "OSM_USE_CUSTOM_INDEXING", "NO",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        log.error(f"ogr2ogr hatası: {result.stderr[:500]}")
        raise RuntimeError(f"ogr2ogr başarısız (kod {result.returncode})")

    if result.stderr:
        log.info(f"  ogr2ogr mesajı: {result.stderr[:200]}")

    log.info(f"  ogr2ogr tamamlandı.")

    gdf = gpd.read_file(tmp_gpkg)
    tmp_gpkg.unlink(missing_ok=True)

    if gdf.empty:
        raise RuntimeError("ogr2ogr çıktısı boş.")

    # Sütunları standartlaştır
    col_map = {
        "osm_id": "osmid",
        "OGC_FID": None,
        "other_tags": None,
        "z_order": None,
        "way_area": None,
    }
    for old, new in col_map.items():
        if old in gdf.columns:
            if new:
                gdf = gdf.rename(columns={old: new})
            else:
                gdf = gdf.drop(columns=[old])

    for col in ["highway", "surface", "width", "name", "osmid"]:
        if col not in gdf.columns:
            gdf[col] = ""
        gdf[col] = gdf[col].fillna("").astype(str)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    log.info(f"  Okunan segment: {len(gdf):,}")
    return gdf


def _write_osmconf(path: Path):
    """GDAL OSM driver için osmconf.ini oluşturur."""
    content = """\
[general]
report_all_tags=yes
report_all_nodes=no
report_all_ways=yes
report_all_multipolygons=no

[lines]
osm_id=yes
attributes=highway,surface,width,name,access

[multilinestrings]
osm_id=yes
attributes=highway,surface,width,name

[points]
osm_id=yes
attributes=

[multipolygons]
osm_id=yes
attributes=

[other_relations]
osm_id=yes
attributes=
"""
    path.write_text(content)


# ── Temizleme ve zenginleştirme ───────────────────────────────────────────────

def clean_and_enrich(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()

    surface_quality = {
        "asphalt": 1.0, "concrete": 0.9, "paved": 0.9,
        "compacted": 0.6, "gravel": 0.5, "fine_gravel": 0.5,
        "pebblestone": 0.4, "ground": 0.2, "dirt": 0.2,
        "mud": 0.1, "grass": 0.1, "unpaved": 0.2,
    }
    highway_score = {"tertiary": 0.8, "unclassified": 0.5, "track": 0.3}

    gdf["surface_score"] = (
        gdf["surface"].str.lower().str.strip().map(surface_quality).fillna(0.2)
    )
    gdf["highway_score"] = (
        gdf["highway"].str.lower().map(highway_score).fillna(0.3)
    )

    gdf_proj = gdf.to_crs("EPSG:32636")
    gdf["length_m"] = gdf_proj.geometry.length
    gdf = gdf[gdf["length_m"] >= 10].copy()

    log.info(f"[TEMİZLEME] Geçerli segment: {len(gdf):,}")
    log.info(f"  Yüzey verisi olan: {(gdf['surface_score'] > 0.2).sum():,} "
             f"({(gdf['surface_score'] > 0.2).mean()*100:.1f}%)")
    log.info(f"  Toplam uzunluk: {gdf['length_m'].sum()/1000:,.0f} km")
    return gdf


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    if OUTPUT_FILE.exists():
        log.info(f"[CACHE] OSM yol verisi mevcut: {OUTPUT_FILE}")
        gdf = gpd.read_file(OUTPUT_FILE)
        log.info(f"  → {len(gdf):,} segment yüklendi.")
        return gdf

    log.info("=" * 60)
    log.info("OSM Orman Yolu İndirme — Geofabrik Türkiye PBF")
    log.info("=" * 60)

    download_pbf()
    gdf = read_roads_from_pbf()
    gdf = clean_and_enrich(gdf)

    gdf.to_file(OUTPUT_FILE, driver="GPKG")
    log.info(f"\n✓ Kaydedildi: {OUTPUT_FILE}")
    log.info(f"  Toplam segment: {len(gdf):,}")
    log.info(f"  Toplam uzunluk: {gdf['length_m'].sum()/1000:,.0f} km")

    return gdf


if __name__ == "__main__":
    main()
