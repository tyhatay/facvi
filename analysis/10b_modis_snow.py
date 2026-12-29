"""
RVI Pipeline — Adım 10b: MODIS Kar Örtüsü (S5)
================================================
MOD10CM v6.1 aylık kar örtüsü verisinden yıllık ortalama kar örtüsü
gün sayısını hesaplar ve grid'e S5 sütunu olarak ekler.

Ürün: MOD10CM.061 — Monthly CMG Snow Cover (0.05°, ~5km)
Kayıt: 2001–2023 (23 yıl × 12 ay = 276 granül)
Katman: Snow_Cover_Monthly_CMG (% zaman kar örtülü, 0–100)

Türkiye bbox: lon 26–45, lat 36–42

Kimlik bilgileri:
  NASA Earthdata kullanıcı adı/şifresi environment variable olarak verilmeli:
    EARTHDATA_USER=...
    EARTHDATA_PASS=...
  veya script çalışırken terminal'de sorulur.
  KESİNLİKLE bu dosyaya yazmayın.

Çıktı: snow_days_mean sütunu (S5) girdi grid dosyasına eklenir.
       data/modis_cache/  ara HDF dosyaları burada saklanır.
"""

import os
import sys
import geopandas as gpd
import numpy as np
from pathlib import Path
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
CACHE_DIR  = DATA_DIR / "modis_cache"
CRS_METRIC = "EPSG:32636"

# Türkiye bbox (WGS84)
TUR_LON_MIN, TUR_LON_MAX = 26.0, 45.0
TUR_LAT_MIN, TUR_LAT_MAX = 36.0, 42.5

# 2001–2023 = 23 yıl
YEAR_START, YEAR_END = 2001, 2023

# Ay başı Julian günleri (2001 gibi normal yıl için)
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_START_DOY = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]


# ── Kimlik bilgisi ────────────────────────────────────────────────────────────

def get_credentials() -> tuple[str, str]:
    """
    Earthdata kimlik bilgilerini environment variable'lardan okur.
    Bulunamazsa terminal'de sorar.
    KESİNLİKLE bu fonksiyon dışında saklamayın.
    """
    user = os.environ.get("EARTHDATA_USER", "")
    pwd  = os.environ.get("EARTHDATA_PASS", "")

    if not user:
        user = input("NASA Earthdata kullanıcı adı: ").strip()
    if not pwd:
        import getpass
        pwd = getpass.getpass("NASA Earthdata şifre: ")

    if not user or not pwd:
        raise RuntimeError("Earthdata kimlik bilgileri gerekli.")
    return user, pwd


# ── Earthdata HTTPS oturumu (Bearer token) ───────────────────────────────────

def earthdata_session(user: str, pwd: str):
    """
    NASA Earthdata Bearer token ile kimlik doğrulamalı session döndürür.
    LAADS DAAC HTTPBasicAuth ile çalışmaz; NSIDC Earthdata Cloud Bearer ile çalışır.
    """
    import requests
    from requests.auth import HTTPBasicAuth

    # Mevcut token'ı al veya yeni oluştur
    token_url = "https://urs.earthdata.nasa.gov/api/users/tokens"
    r = requests.get(token_url, auth=HTTPBasicAuth(user, pwd), timeout=20)
    r.raise_for_status()
    tokens = r.json()

    if tokens:
        token = tokens[0]["access_token"]
        log.info(f"  Mevcut Bearer token kullanılıyor.")
    else:
        r2 = requests.post("https://urs.earthdata.nasa.gov/api/users/token",
                           auth=HTTPBasicAuth(user, pwd), timeout=20)
        r2.raise_for_status()
        token = r2.json()["access_token"]
        log.info(f"  Yeni Bearer token oluşturuldu.")

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})
    log.info(f"  Earthdata oturumu hazır.")
    return session


# ── Granül URL listesi (CMR API) ──────────────────────────────────────────────

def get_granule_urls(year: int, month: int, session) -> list[str]:
    """
    MOD10CM global ürün (ayda 1 granül, tüm dünya).
    CMR API: version ve bounding_box YOK — global ürün bbox/version filtresinden kaçar.
    NSIDC Earthdata Cloud URL'lerini döndürür (Bearer token ile çalışır).
    """
    date_start = f"{year}-{month:02d}-01T00:00:00Z"
    date_end   = (f"{year}-{month+1:02d}-01T00:00:00Z" if month < 12
                  else f"{year+1}-01-01T00:00:00Z")

    try:
        r = session.get(
            "https://cmr.earthdata.nasa.gov/search/granules.json",
            params={"short_name": "MOD10CM",
                    "temporal[]": f"{date_start},{date_end}",
                    "page_size":  5},
            timeout=30,
        )
        r.raise_for_status()
        entries = r.json().get("feed", {}).get("entry", [])
        urls = []
        for e in entries:
            for link in e.get("links", []):
                rel  = link.get("rel",  "")
                href = link.get("href", "")
                # ESIP fedsearch data link (NSIDC Earthdata Cloud)
                if "data#" in rel and href.endswith(".hdf"):
                    urls.append(href)
            # fallback: any .hdf link
            if not urls:
                for link in e.get("links", []):
                    if link.get("href", "").endswith(".hdf"):
                        urls.append(link["href"])
        return list(dict.fromkeys(urls))  # deduplicate, preserve order
    except Exception as ex:
        log.warning(f"  CMR sorgu hatası ({year}-{month:02d}): {ex}")
        return []


# ── HDF4 kar örtüsü katmanı okuma (pyhdf ile) ────────────────────────────────

def read_snow_cover_hdf(hdf_path: Path) -> np.ndarray | None:
    """
    MOD10CM HDF4 dosyasından Snow_Cover_Monthly_CMG SDS'ini okur.
    pyhdf kullanır (GDAL HDF4 driver gerekmez).

    MOD10CM CMG grid:
      3600 satır (lat: 90 → -90)  × 7200 sütun (lon: -180 → 180)
      Piksel boyutu: 0.05° (≈ 5.5 km)
      Değer: 0–100 = % kar örtüsü  | 255 = fill/boş

    Döner: (3600, 7200) float32 array, geçersiz → NaN
    """
    try:
        from pyhdf.SD import SD, SDC
        hdf  = SD(str(hdf_path), SDC.READ)
        ds   = hdf.select("Snow_Cover_Monthly_CMG")
        data = ds[:].astype(np.float32)
        attrs   = ds.attributes()
        fill    = float(attrs.get("_FillValue", 255))
        hdf.end()

        data[data == fill] = np.nan
        data[data > 100]   = np.nan
        data[data < 0]     = np.nan
        return data

    except Exception as e:
        log.warning(f"  HDF4 okuma hatası ({hdf_path.name}): {e}")
        return None


# ── CMG grid koordinat dönüşümü ───────────────────────────────────────────────

def lonlat_to_cmg_rowcol(lons: np.ndarray, lats: np.ndarray,
                          n_rows: int = 3600, n_cols: int = 7200):
    """
    WGS84 (lon, lat) → MOD10CM CMG piksel (row, col).
    CMG: UL=(-180, 90), piksel merkezi = 0.025° offset.
    """
    pixel_size = 180.0 / n_rows  # 0.05°
    cols = np.clip(((lons + 180.0) / pixel_size).astype(int), 0, n_cols - 1)
    rows = np.clip(((90.0 - lats)  / pixel_size).astype(int), 0, n_rows - 1)
    return rows, cols


# ── Grid örnekleme ───────────────────────────────────────────────────────────

def snow_to_grid_cells(snow_arr: np.ndarray,
                       lons_wgs84: np.ndarray,
                       lats_wgs84: np.ndarray) -> np.ndarray:
    """
    (3600×7200) snow cover array'inden grid centroid değerlerini örnekler.
    Döner: % kar örtüsü (0–100 veya NaN), uzunluk = n_grid_cells.
    """
    rows, cols = lonlat_to_cmg_rowcol(lons_wgs84, lats_wgs84,
                                       snow_arr.shape[0], snow_arr.shape[1])
    return snow_arr[rows, cols]


# ── İndirme + işleme ─────────────────────────────────────────────────────────

def download_granule(url: str, out_path: Path, session) -> bool:
    """Tek granülü indir. Zaten varsa atla."""
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        return True
    try:
        log.info(f"  [İNDİR] {out_path.name}")
        r = session.get(url, stream=True, timeout=300)
        r.raise_for_status()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        size_mb = out_path.stat().st_size / 1e6
        log.info(f"  ✓ {out_path.name} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        log.warning(f"  İndirme başarısız ({out_path.name}): {e}")
        if out_path.exists():
            out_path.unlink()
        return False


# ── Ana hesaplama ─────────────────────────────────────────────────────────────

def compute_s5(grid: gpd.GeoDataFrame, session) -> gpd.GeoDataFrame:
    """
    23 yıllık MOD10CM verisinden her grid hücresi için yıllık ortalama
    kar örtüsü gün sayısını hesaplar → snow_days_mean (S5).
    pyhdf ile HDF4 okuma — GDAL HDF4 driver gerekmez.
    """
    if "snow_days_mean" in grid.columns and grid["snow_days_mean"].notna().sum() > 10000:
        log.info("[S5] snow_days_mean mevcut — atlanıyor.")
        return grid

    n = len(grid)

    # Grid centroid WGS84 koordinatları — tüm yıllarda aynı
    grid_wgs84 = grid.to_crs("EPSG:4326")
    lons = grid_wgs84.geometry.centroid.x.values
    lats = grid_wgs84.geometry.centroid.y.values
    log.info(f"  Grid centroid aralığı: lon [{lons.min():.1f}, {lons.max():.1f}]  "
             f"lat [{lats.min():.1f}, {lats.max():.1f}]")

    annual_totals = []

    for year in range(YEAR_START, YEAR_END + 1):
        log.info(f"\n[MODİS] {year}...")
        yearly_snow_days = np.zeros(n, dtype=np.float32)
        months_ok = 0

        for month in range(1, 13):
            cache_fname = CACHE_DIR / f"MOD10CM_{year}_{month:02d}.hdf"

            if not cache_fname.exists():
                urls = get_granule_urls(year, month, session)
                if not urls:
                    log.warning(f"  {year}-{month:02d}: granül bulunamadı.")
                    continue
                ok = download_granule(urls[0], cache_fname, session)
                if not ok:
                    continue

            snow_arr = read_snow_cover_hdf(cache_fname)
            if snow_arr is None:
                continue

            # % → gün sayısına çevir
            days_in_month = MONTH_DAYS[month - 1]
            if month == 2 and year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
                days_in_month = 29

            pct_vals = snow_to_grid_cells(snow_arr, lons, lats)
            month_snow_days = np.where(np.isnan(pct_vals), 0.0,
                                       pct_vals * days_in_month / 100.0)
            yearly_snow_days += month_snow_days
            months_ok += 1

        if months_ok > 0:
            if months_ok < 12:
                yearly_snow_days *= (12.0 / months_ok)
            annual_totals.append(yearly_snow_days)
            log.info(f"  {year}: {months_ok}/12 ay  |  "
                     f"ort. yıllık kar günü = {yearly_snow_days.mean():.1f}")
        else:
            log.warning(f"  {year}: hiç veri yok, yıl atlandı.")

    if not annual_totals:
        raise RuntimeError("Hiç MOD10CM verisi işlenemedi.")

    snow_mean = np.mean(np.stack(annual_totals), axis=0)
    grid["snow_days_mean"] = snow_mean

    log.info(f"\n[S5] snow_days_mean hesaplandı ({len(annual_totals)} yıl):")
    log.info(f"  Ort. = {snow_mean.mean():.1f}  Max = {snow_mean.max():.1f}  "
             f"P95={np.percentile(snow_mean, 95):.1f} gün/yıl")
    log.info(f"  Sıfır hücre: {(snow_mean == 0).sum():,} "
             f"(%{(snow_mean == 0).mean()*100:.1f})")
    return grid


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    # Girdi grid
    candidates = [
        DATA_DIR / "turkey_grid_forest_climate.gpkg",
        DATA_DIR / "turkey_grid_climate.gpkg",
    ]
    grid_path = next((p for p in candidates if p.exists()), None)
    if grid_path is None:
        raise FileNotFoundError("Grid bulunamadı. Önce 10_new_variables.py çalıştırın.")

    log.info(f"[YÜKLE] {grid_path.name}")
    grid = gpd.read_file(grid_path, engine="pyogrio")
    log.info(f"  → {len(grid):,} hücre")

    # Kimlik bilgileri — DOSYAYA YAZILMAZ
    log.info("\n[AUTH] NASA Earthdata kimlik bilgileri gerekli.")
    log.info("  (EARTHDATA_USER / EARTHDATA_PASS env var'ları ile de verilebilir)")
    user, pwd = get_credentials()

    session = earthdata_session(user, pwd)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log.info(f"  HDF cache dizini: {CACHE_DIR}")

    # S5 hesapla
    grid = compute_s5(grid, session)

    # Kaydet
    log.info(f"\n[KAYDET] {grid_path.name}")
    grid.to_file(grid_path, driver="GPKG")
    log.info("✓ snow_days_mean (S5) eklendi.")

    log.info("\n[SONRAKI ADIM]")
    log.info("  1. data/turkey_rvi_all_scenarios.gpkg dosyasını sil")
    log.info("  2. python scripts/05_entropy_rvi.py")


if __name__ == "__main__":
    main()
