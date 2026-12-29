"""
Adım 0d: RESOLVE Ekorejyon Hazırlığı (Dinerstein et al. 2017)
==============================================================
RESOLVE Ecoregions 2017 verisi ArcGIS FeatureServer üzerinden
Türkiye bbox'ına kırpılarak indirilir. Orman gridinle spatial join
için kullanılacak.

Referans:
  Dinerstein E. et al. (2017) An Ecoregion-Based Approach to Protecting
  Half the Terrestrial Realm. BioScience 67(6):534-545.
  https://doi.org/10.1093/biosci/bix014

Çıktı: data/ecoregions_turkey.gpkg
"""

import geopandas as gpd
import requests
import json
import logging
from pathlib import Path
from shapely.geometry import box

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT   = DATA_DIR / "ecoregions_turkey.gpkg"

TURKEY_BBOX = (25.5, 35.5, 45.0, 42.5)  # minlon, minlat, maxlon, maxlat

# ArcGIS Living Atlas — RESOLVE Ecoregions FeatureServer
ARCGIS_URL = (
    "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
    "Resolve_Ecoregions/FeatureServer/0/query"
)

# Yedek kaynak: UNEP-WCMC
UNEP_URL = (
    "https://data-gis.unep-wcmc.org/server/rest/services/Bio-geographicalRegions/"
    "Resolve_Ecoregions/FeatureServer/0/query"
)

# Ekorejyon adları → kısa etiket (figürler için)
ECO_SHORT = {
    "Aegean and Western Turkey sclerophyllous and mixed forests": "Aegean-W. Turkey",
    "Anatolian conifer and deciduous mixed forests":              "Anatolian Mixed",
    "Azerbaijan shrub desert and steppe":                        "Azerbaijan Shrub",
    "Balkan mixed forests":                                      "Balkan Mixed",
    "Caucasus mixed forests":                                    "Caucasus Mixed",
    "Central Anatolian steppe":                                  "C. Anatolian Steppe",
    "Central Anatolian steppe and woodlands":                    "C. Anatolian Steppe-Wood",
    "Cyprus Mediterranean forests":                              "Cyprus Med.",
    "Eastern Anatolian deciduous forests":                       "E. Anatolian Decid.",
    "Eastern Anatolian montane steppe":                          "E. Anatolian Steppe",
    "Eastern Mediterranean conifer-broadleaf forests":           "E. Mediterranean",
    "Euxine-Colchic broadleaf forests":                         "Euxine-Colchic",
    "Mesopotamian shrub desert":                                 "Mesopotamian Desert",
    "Northern Anatolian conifer and deciduous forests":          "N. Anatolian Conifer",
    "Rodope montane mixed forests":                              "Rhodope Mixed",
    "Southern Anatolian montane conifer and deciduous forests":  "S. Anatolian Montane",
    "Syrian xeric grasslands and shrublands":                    "Syrian Xeric",
    "Zagros Mountains forest steppe":                            "Zagros F. Steppe",
}


def query_arcgis(service_url: str, bbox: tuple) -> gpd.GeoDataFrame | None:
    """ArcGIS REST API'den bbox içindeki ekorejyonları GeoJSON olarak çeker."""
    import json as _json
    geo_json = _json.dumps({
        "xmin": bbox[0], "ymin": bbox[1],
        "xmax": bbox[2], "ymax": bbox[3],
        "spatialReference": {"wkid": 4326},
    })
    params = {
        "where":             "1=1",
        "geometry":          geo_json,
        "geometryType":      "esriGeometryEnvelope",
        "spatialRel":        "esriSpatialRelIntersects",
        "outFields":         "ECO_NAME,BIOME_NAME,BIOME_NUM,REALM,ECO_NUM",
        "returnGeometry":    "true",
        "resultRecordCount": "200",
        "f":                 "geojson",
    }
    try:
        log.info(f"  Sorgu: {service_url.split('/arcgis')[0]}...")
        r = requests.get(service_url, params=params, timeout=90)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise ValueError(data["error"].get("message", str(data["error"])))
        features = data.get("features", [])
        if not features:
            log.warning("  Sorgu sonucu boş.")
            return None
        gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        log.info(f"  {len(gdf)} ekorejyon alındı.")
        return gdf
    except Exception as e:
        log.warning(f"  Hata: {e}")
        return None


def try_hub_download(bbox: tuple) -> gpd.GeoDataFrame | None:
    """ArcGIS Hub GeoJSON export endpoint — tüm ekorejyonları indir, bbox'a kırp."""
    # ESRI Living Atlas — RESOLVE Ecoregions dataset id
    HUB_URL = (
        "https://opendata.arcgis.com/datasets/"
        "eea3d740b0e74f05a9e0b3a2f7e8f0e9_0.geojson"
    )
    try:
        log.info(f"  ArcGIS Hub GeoJSON deneniyor...")
        r = requests.get(HUB_URL, timeout=120, stream=True)
        r.raise_for_status()
        gdf = gpd.read_file(r.content)
        turkey_box = box(*bbox)
        gdf = gpd.clip(gdf, turkey_box)
        if len(gdf) > 0:
            log.info(f"  Hub'dan {len(gdf)} ekorejyon alındı.")
            return gdf
    except Exception as e:
        log.warning(f"  Hub hatası: {e}")
    return None


def try_local_shapefile(bbox: tuple) -> gpd.GeoDataFrame | None:
    """
    Kullanıcı tarafından elle indirilen RESOLVE 2017 shapefile'ını okur.
    Beklenen konumlar:
      data/Ecoregions2017.shp
      data/resolve_ecoregions/Ecoregions2017.shp
    """
    candidates = [
        Path("data") / "Ecoregions2017.shp",
        Path("data") / "Ecoregions2017" / "Ecoregions2017.shp",
        Path("data") / "resolve_ecoregions" / "Ecoregions2017.shp",
        Path("data") / "ecoregions" / "Ecoregions2017.shp",
    ]
    for p in candidates:
        if p.exists():
            log.info(f"  Yerel dosya bulundu: {p}")
            gdf = gpd.read_file(p, bbox=bbox)
            log.info(f"  {len(gdf)} ekorejyon okundu.")
            return gdf
    return None


def main():
    if OUTPUT.exists():
        log.info(f"[CACHE] Ekorejyon verisi mevcut: {OUTPUT}")
        gdf = gpd.read_file(OUTPUT)
        log.info(f"  {len(gdf)} ekorejyon, alanlar:")
        for _, row in gdf.iterrows():
            log.info(f"    {row['ECO_NAME']}")
        return

    log.info("[RESOLVE] Türkiye ekorejyonları indiriliyor...")

    # Kaynak sırası: ArcGIS → UNEP → Hub → yerel dosya
    gdf = query_arcgis(ARCGIS_URL, TURKEY_BBOX)
    if gdf is None:
        log.info("  ArcGIS başarısız, UNEP-WCMC deneniyor...")
        gdf = query_arcgis(UNEP_URL, TURKEY_BBOX)
    if gdf is None:
        log.info("  UNEP başarısız, ArcGIS Hub deneniyor...")
        gdf = try_hub_download(TURKEY_BBOX)
    if gdf is None:
        log.info("  Hub başarısız, yerel shapefile aranıyor...")
        gdf = try_local_shapefile(TURKEY_BBOX)
    if gdf is None:
        raise RuntimeError(
            "Ekorejyon verisi indirilemedi.\n\n"
            "Lütfen şu adımı uygulayın:\n"
            "  1. https://ecoregions.appspot.com/ adresine gidin\n"
            "  2. 'Shapefile Download' butonuna tıklayın (~150MB)\n"
            "  3. ZIP içindeki tüm dosyaları data/ klasörüne çıkartın\n"
            "  4. Bu scripti tekrar çalıştırın.\n"
        )

    # CRS kontrol
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # Türkiye bbox ile kırp
    turkey_box = box(*TURKEY_BBOX)
    gdf = gpd.clip(gdf, turkey_box)
    gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)

    # Kısa etiket sütunu ekle
    gdf["ECO_SHORT"] = gdf["ECO_NAME"].map(ECO_SHORT).fillna(
        gdf["ECO_NAME"].str[:25]  # bilinmeyen adlar için ilk 25 karakter
    )

    log.info(f"\n  Türkiye'deki ekorejyonlar ({len(gdf)} adet):")
    for _, row in gdf.sort_values("ECO_NAME").iterrows():
        log.info(f"    [{row.get('BIOME_NUM','?'):>2}] {row['ECO_NAME']}")

    gdf.to_file(OUTPUT, driver="GPKG")
    log.info(f"\n[KAYDET] {OUTPUT}")

    # Kısa ad eşleşmelerini göster
    log.info("\n  Ad kısaltmaları (figürler için):")
    for _, row in gdf.iterrows():
        log.info(f"    {row['ECO_NAME'][:45]:45s} → {row['ECO_SHORT']}")


if __name__ == "__main__":
    main()
