"""
FRCVI Pipeline — Veri İndirme Scripti
======================================
Tüm gerekli verileri otomatik indirir:

  [1] WorldClim v2.1 Baseline  (BIO1, BIO5, BIO12, BIO15) — login yok
  [2] WorldClim CMIP6 SSP      (4 senaryo × 4 model × 3 değişken) — login yok
  [3] SRTM 30m DEM             (Türkiye tile'ları) — NASA Earthdata login
  [4] HydroSHEDS               (drenaj ağı, level 12) — login yok
  [5] MODIS MOD13A3 NDVI       (2015-2020) — NASA Earthdata login
  [6] SoilGrids v2.0           (kil, silt, kum, SOC → K faktörü) — login yok

NASA Earthdata hesabı (ücretsiz):
  https://urs.earthdata.nasa.gov/users/new

Kullanım:
  python 00_download_data.py                  # Hepsini indir
  python 00_download_data.py --skip-nasa      # NASA gerektirenleri atla
  python 00_download_data.py --only worldclim # Sadece WorldClim
  python 00_download_data.py --check          # Mevcut dosyaları kontrol et
"""

import os
import sys
import time
import shutil
import zipfile
import argparse
import hashlib
import logging
import requests
from pathlib import Path
from tqdm import tqdm

# Log dosyası: script çalışma dizinine göre belirlenir
_LOG_FILE = Path(__file__).parent.parent / "logs" / "download.log"
_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_LOG_FILE, encoding="utf-8"),
    ]
)
log = logging.getLogger(__name__)

# ── Dizin yapısı ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent  # rvi_project/
DATA_DIR   = BASE_DIR / "data"
RASTER_DIR = DATA_DIR / "rasters"
WC_DIR     = DATA_DIR / "worldclim"
LOG_DIR    = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── Türkiye bbox ──────────────────────────────────────────────────────────────
TURKEY = {"W": 25.5, "S": 35.8, "E": 44.9, "N": 42.2}

# ── WorldClim yapılandırması ──────────────────────────────────────────────────
WC_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1"

# ── SRTM tile listesi (Türkiye) ───────────────────────────────────────────────
# SRTM 1-arc-second (30m) tiles — NASA LP DAAC
SRTM_TILES = [
    f"N{lat:02d}E0{lon:03d}"
    for lat in range(36, 43)       # N36 → N42
    for lon in range(26, 45)       # E026 → E044
]

# ── HydroSHEDS ───────────────────────────────────────────────────────────────
# HydroRIVERS v1.0 — Avrupa & Orta Doğu paketi (Türkiye dahil)
HYDRORIVERS_URL = (
    "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_eu_shp.zip"
)


# ── Genel indirme fonksiyonu ──────────────────────────────────────────────────

def download_file(url: str,
                  dest_path: Path,
                  desc: str = "",
                  chunk_size: int = 1024 * 1024,
                  auth=None,
                  timeout: int = 60) -> bool:
    """
    URL'den dosya indirir. Resume (kısmi indirme devam) desteği var.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Zaten tam indirilmiş mi?
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        log.info(f"  [CACHE] {dest_path.name} mevcut, atlanıyor.")
        return True

    # Kısmi indirme kontrolü
    temp_path  = dest_path.with_suffix(dest_path.suffix + ".part")
    downloaded = temp_path.stat().st_size if temp_path.exists() else 0

    headers = {}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
        log.info(f"  [RESUME] {downloaded/1024/1024:.1f} MB'dan devam ediliyor...")

    try:
        response = requests.get(
            url, stream=True, headers=headers,
            auth=auth, timeout=timeout,
            allow_redirects=True
        )

        if response.status_code == 416:
            # Dosya zaten tam indirilmiş (range hatası)
            temp_path.rename(dest_path)
            return True

        if response.status_code not in (200, 206):
            log.error(f"  HTTP {response.status_code}: {url}")
            return False

        total = int(response.headers.get("content-length", 0)) + downloaded
        mode  = "ab" if downloaded > 0 else "wb"

        with open(temp_path, mode) as f, tqdm(
            total=total,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            desc=desc[:40] if desc else dest_path.name[:40],
            leave=False,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

        temp_path.rename(dest_path)
        log.info(f"  ✓ {dest_path.name} ({dest_path.stat().st_size/1024/1024:.1f} MB)")
        return True

    except requests.exceptions.Timeout:
        log.error(f"  Zaman aşımı: {url}")
        return False
    except requests.exceptions.ConnectionError as e:
        log.error(f"  Bağlantı hatası: {e}")
        return False
    except Exception as e:
        log.error(f"  İndirme hatası: {e}")
        return False


def extract_zip(zip_path: Path, extract_to: Path, remove_zip: bool = True):
    """ZIP dosyasını çıkarır."""
    log.info(f"  [ZIP] Çıkarılıyor: {zip_path.name} → {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    if remove_zip:
        zip_path.unlink()
    log.info(f"  ✓ Çıkarma tamamlandı.")


# ── 1. WorldClim Baseline ────────────────────────────────────────────────────

def download_worldclim_baseline() -> bool:
    """WorldClim v2.1 baseline BIO değişkenlerini indirir."""
    log.info("\n[1/5] WorldClim v2.1 Baseline (1970-2000)")
    log.info("─" * 50)

    out_dir = WC_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = {f"wc2.1_2.5m_bio_{v}.tif": f"wc2.1_2.5m_bio{v}.tif" for v in (1, 5, 12, 15)}
    if all((out_dir / name).exists() for name in wanted.values()):
        log.info("  [CACHE] Baseline TIF dosyaları mevcut, atlanıyor.")
        return True

    zip_url  = f"{WC_BASE_URL}/base/wc2.1_2.5m_bio.zip"
    zip_path = out_dir / "wc2.1_2.5m_bio.zip"
    if not download_file(zip_url, zip_path, "WorldClim Baseline BIO"):
        return False

    # Extract by exact member name: "bio_1" must not match bio_10 ... bio_19
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member, target in wanted.items():
            with zf.open(member) as src, open(out_dir / target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            log.info(f"    → {target}")
    zip_path.unlink()

    log.info("✓ WorldClim Baseline tamamlandı.")
    return True


# ── 2. WorldClim CMIP6 ───────────────────────────────────────────────────────

def download_worldclim_cmip6() -> bool:
    """CMIP6 layers (2041-2060, 2081-2100) are fetched by 00f_worldclim_cmip6.py."""
    import subprocess
    script = Path(__file__).with_name("00f_worldclim_cmip6.py")
    return subprocess.run([sys.executable, str(script)]).returncode == 0


# ── 3. SRTM DEM (NASA Earthdata) ─────────────────────────────────────────────

def get_nasa_credentials() -> tuple[str, str] | None:
    """NASA Earthdata kullanıcı adı ve şifresini alır."""
    # Önce ortam değişkenlerini dene
    user = os.environ.get("EARTHDATA_USER", "").strip()
    pw   = os.environ.get("EARTHDATA_PASS", "").strip()

    if user and pw:
        log.info("  [NASA] Ortam değişkenlerinden kimlik bilgisi alındı.")
        return user, pw

    # .netrc dosyasını dene
    netrc_path = Path.home() / ".netrc"
    if netrc_path.exists():
        content = netrc_path.read_text()
        if "urs.earthdata.nasa.gov" in content:
            log.info("  [NASA] .netrc dosyasından kimlik bilgisi alındı.")
            # earthaccess kütüphanesi .netrc'yi otomatik okur
            return "netrc", "netrc"

    # Kullanıcıdan sor
    print("\n" + "="*55)
    print("NASA Earthdata Girişi Gerekli")
    print("Ücretsiz hesap: https://urs.earthdata.nasa.gov/users/new")
    print("="*55)
    print("İpucu: Tekrar sormamak için ortam değişkeni tanımlayın:")
    print("  export EARTHDATA_USER=kullanici_adi")
    print("  export EARTHDATA_PASS=sifre\n")

    user = input("NASA Earthdata kullanıcı adı (boş bırak = NASA'yı atla): ").strip()
    if not user:
        return None
    import getpass
    pw = getpass.getpass("Şifre: ")
    return user, pw


def _earthaccess_login():
    """
    earthaccess girişi yapar.
    Önce EARTHDATA_USERNAME/PASSWORD, sonra EARTHDATA_USER/PASS değişkenlerini dener.
    """
    import earthaccess

    # earthaccess'in beklediği değişken adları
    user = (os.environ.get("EARTHDATA_USERNAME") or
            os.environ.get("EARTHDATA_USER", "")).strip()
    pw   = (os.environ.get("EARTHDATA_PASSWORD") or
            os.environ.get("EARTHDATA_PASS", "")).strip()

    if user and pw:
        os.environ["EARTHDATA_USERNAME"] = user
        os.environ["EARTHDATA_PASSWORD"] = pw
        return earthaccess.login(strategy="environment")

    return earthaccess.login(strategy="interactive")


def download_srtm() -> bool:
    """SRTM 30m DEM tile'larını indirir ve Türkiye için mozaik oluşturur."""
    log.info("\n[3/5] SRTM 30m DEM (NASA LP DAAC)")
    log.info("─" * 50)

    srtm_dir = RASTER_DIR / "srtm_tiles"
    srtm_dir.mkdir(parents=True, exist_ok=True)

    try:
        import earthaccess
        auth = _earthaccess_login()
    except Exception as e:
        log.warning(f"  earthaccess giriş hatası: {e}")
        log.info("  SRTM manuel indirme: https://dwtkns.com/srtm30m/")
        return False

    # Türkiye bbox ile SRTM arama
    try:
        results = earthaccess.search_data(
            short_name="SRTMGL1",
            version="003",
            bounding_box=(TURKEY["W"], TURKEY["S"], TURKEY["E"], TURKEY["N"]),
        )
        log.info(f"  {len(results)} SRTM tile bulundu.")

        # İndir
        downloaded = earthaccess.download(results, srtm_dir)
        log.info(f"  {len(downloaded)} tile indirildi.")

        # Tile'ları mozaik haline getir
        _merge_srtm_tiles(srtm_dir)
        return True

    except Exception as e:
        log.error(f"  SRTM indirme hatası: {e}")
        log.info("  Manuel indirme: https://dwtkns.com/srtm30m/")
        return False


def _merge_srtm_tiles(srtm_dir: Path):
    """SRTM tile'larını birleştirip Türkiye mozaiği oluşturur."""
    try:
        import rasterio
        from rasterio.merge import merge
        from rasterio.warp import calculate_default_transform, reproject, Resampling

        # Önce zip dosyalarını aç
        zip_files = list(srtm_dir.glob("*.zip"))
        if zip_files:
            log.info(f"  {len(zip_files)} ZIP açılıyor...")
            for zp in zip_files:
                try:
                    with zipfile.ZipFile(zp, "r") as zf:
                        zf.extractall(srtm_dir)
                    zp.unlink()
                except Exception as e:
                    log.warning(f"    ZIP açılamadı {zp.name}: {e}")

        tif_files = list(srtm_dir.glob("*.hgt")) + list(srtm_dir.glob("*.tif"))
        if not tif_files:
            log.warning("  Tile dosyası bulunamadı, mozaik atlanıyor.")
            return

        log.info(f"  {len(tif_files)} tile birleştiriliyor...")
        datasets = [rasterio.open(f) for f in tif_files]
        mosaic, transform = merge(datasets)

        meta = datasets[0].meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width":  mosaic.shape[2],
            "transform": transform,
            "crs": "EPSG:4326",
            "compress": "lzw",
        })

        out_path = RASTER_DIR / "srtm_turkey_raw.tif"
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(mosaic)

        for ds in datasets:
            ds.close()

        log.info(f"  ✓ Mozaik oluşturuldu: {out_path}")
        log.info("  ⚠ Eğim ve TWI hesabı için SAGA GIS kullanın:")
        log.info("    Terrain Analysis → Morphometry → Slope")
        log.info("    Terrain Analysis → Hydrology → SAGA Wetness Index")
        log.info("  Çıktıları şuraya kaydedin:")
        log.info(f"    {RASTER_DIR}/srtm_slope_turkey.tif")
        log.info(f"    {RASTER_DIR}/srtm_twi_turkey.tif")

    except Exception as e:
        log.error(f"  Mozaik hatası: {e}")


# ── 4. HydroSHEDS ────────────────────────────────────────────────────────────

def download_hydrosheds() -> bool:
    """HydroRIVERS Avrupa+Orta Doğu paketini indirir (Türkiye dahil)."""
    log.info("\n[4/5] HydroRIVERS v1.0 (Türkiye dahil)")
    log.info("─" * 50)

    hydro_dir = RASTER_DIR / "hydrosheds"
    hydro_dir.mkdir(parents=True, exist_ok=True)

    # Zaten indirilmiş mi?
    shp_files = list(hydro_dir.glob("*.shp"))
    if shp_files:
        log.info(f"  [CACHE] HydroRIVERS mevcut ({len(shp_files)} shapefile), atlanıyor.")
        return True

    zip_path = hydro_dir / "HydroRIVERS_v10_eu_shp.zip"

    # HydroSHEDS Erişim Şartları — kullanıcıyı bilgilendir
    log.info("  HydroSHEDS kullanım şartları için: https://www.hydrosheds.org/page/license")

    success = download_file(
        HYDRORIVERS_URL, zip_path,
        "HydroRIVERS EU+ME",
        timeout=120
    )

    if not success:
        # Alternatif: HydroSHEDS bazen farklı mirror kullanır
        alt_url = (
            "https://figshare.com/ndownloader/files/20087486"
        )
        log.info("  Ana sunucu başarısız, alternatif deneniyor...")
        success = download_file(alt_url, zip_path, "HydroRIVERS (alt)", timeout=120)

    if not success:
        log.warning("  HydroRIVERS indirilemedi.")
        log.info("  Manuel indirme: https://www.hydrosheds.org/products/hydrorivers")
        log.info(f"  İndirin ve buraya koyun: {hydro_dir}/")
        return False

    extract_zip(zip_path, hydro_dir, remove_zip=False)
    zip_path.unlink(missing_ok=True)

    log.info(f"✓ HydroRIVERS indirildi: {hydro_dir}")
    log.info("  Pipeline otomatik olarak bu şeypfayl kullanacak (N3 değişkeni).")
    return True


# ── 5. MODIS NDVI ────────────────────────────────────────────────────────────

def download_modis_ndvi() -> bool:
    """
    MODIS MOD13A3 (1km aylık NDVI) indirir.
    2015-2020 arası Türkiye için, sonra yıllık ortalama alır.
    """
    log.info("\n[5/5] MODIS MOD13A3 NDVI (2015-2020)")
    log.info("─" * 50)

    ndvi_dir = RASTER_DIR / "modis_ndvi"
    ndvi_dir.mkdir(parents=True, exist_ok=True)

    try:
        import earthaccess
        auth = _earthaccess_login()
    except Exception as e:
        log.warning(f"  earthaccess giriş hatası: {e}")
        return False

    try:
        # Türkiye için MOD13A3 arama
        results = earthaccess.search_data(
            short_name="MOD13A3",
            version="061",
            bounding_box=(TURKEY["W"], TURKEY["S"], TURKEY["E"], TURKEY["N"]),
            temporal=("2015-01-01", "2020-12-31"),
        )
        log.info(f"  {len(results)} MODIS granül bulundu.")

        if len(results) > 200:
            # Çok fazla — örnekle (yıllık 12 tile, 5 yıl = 60 beklenir)
            log.info(f"  İlk 120 granül indiriliyor...")
            results = results[:120]

        downloaded = earthaccess.download(results, ndvi_dir)
        log.info(f"  {len(downloaded)} dosya indirildi.")

        # Ortalama NDVI oluştur
        _compute_mean_ndvi(ndvi_dir)
        return True

    except Exception as e:
        log.error(f"  MODIS indirme hatası: {e}")
        log.info("  Alternatif: NASA Worldview veya AppEEARS kullanın")
        log.info("    https://appeears.earthdatacloud.nasa.gov/")
        return False


def _read_modis_hdf_ndvi(hdf_path: Path):
    """
    MODIS HDF4 dosyasından NDVI dizisini ve dönüşüm bilgilerini okur.
    Önce pyhdf (HDF4 native), başarısız olursa GDAL subdataset dener.
    Döndürür: (ndvi_array, transform_dict) veya (None, None)
    """
    import numpy as np

    # ── Yöntem 1: pyhdf ──────────────────────────────────────────────────────
    try:
        from pyhdf.SD import SD, SDC
        from pyhdf.HDF import HDF, HC

        sd = SD(str(hdf_path), SDC.READ)
        ndvi_ds = sd.select("1 km monthly NDVI")
        ndvi_raw = ndvi_ds[:].astype(float)
        attrs = ndvi_ds.attributes()
        scale  = attrs.get("scale_factor", 0.0001)
        fill   = attrs.get("_FillValue", -28672)
        offset = attrs.get("add_offset", 0.0)
        sd.end()

        ndvi = np.where(ndvi_raw == fill, np.nan,
                        ndvi_raw / scale + offset)
        ndvi = np.where(ndvi < -1, np.nan, ndvi)

        # Grid metadata — MOD13A3 sinusoidal projeksiyon
        hdf4 = HDF(str(hdf_path), HC.READ)
        vs   = hdf4.vstart()
        # Basit tile bilgisi — transform daha sonra tile adından çıkarılır
        hdf4.close()

        return ndvi, {"file": str(hdf_path)}

    except Exception:
        pass

    # ── Yöntem 2: GDAL subdataset (HDF4 plugin gerekli) ──────────────────────
    try:
        import rasterio
        subdataset = (
            f"HDF4_EOS:EOS_GRID:{hdf_path}:"
            "MOD_Grid_monthly_1km_VI:1 km monthly NDVI"
        )
        with rasterio.open(subdataset) as src:
            arr = src.read(1).astype(float)
            arr = np.where(arr > -3000, arr * 0.0001, np.nan)
            return arr, {"meta": src.meta, "transform": src.transform, "crs": src.crs}
    except Exception:
        pass

    return None, None


def _compute_mean_ndvi(ndvi_dir: Path):
    """
    MODIS HDF dosyalarından pyhdf ile NDVI okur.
    Tile (h,v) no'sundan sinüzoidal geotransform hesaplar → GeoTIFF → EPSG:4326 mozaik.
    """
    import re
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from osgeo import gdal
    gdal.UseExceptions()

    # MODIS sinüzoidal projeksiyon sabitleri
    TILE_SIZE = 1200
    PIX_SIZE  = 926.625433055833        # metre/piksel
    TILE_M    = TILE_SIZE * PIX_SIZE    # ~1 111 950.5 m/tile
    X0 = -20015109.354
    Y0 =  10007554.677
    SINU_PROJ4 = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +a=6371007.181 +b=6371007.181 +units=m +no_defs"
    crs_sinu = CRS.from_proj4(SINU_PROJ4)

    hdf_files = sorted(
        list(ndvi_dir.glob("*.hdf")) + list(ndvi_dir.glob("*.HDF"))
    )
    if not hdf_files:
        log.warning("  HDF dosyası bulunamadı.")
        return

    log.info(f"  {len(hdf_files)} HDF dosyasından NDVI işleniyor...")

    try:
        from pyhdf.SD import SD, SDC
    except ImportError:
        log.error("  pyhdf kurulu değil. Kurun: pip install pyhdf")
        return

    # Tile bazında gruplama: {(h,v): [ndvi_arr, ...]}
    tiles: dict = {}
    ok = 0
    for hdf in hdf_files:
        m = re.search(r"h(\d{2})v(\d{2})", hdf.stem)
        if not m:
            continue
        h, v = int(m.group(1)), int(m.group(2))
        try:
            sd = SD(str(hdf), SDC.READ)
            ndvi_ds  = sd.select("1 km monthly NDVI")
            ndvi_raw = ndvi_ds[:].astype(float)
            attrs    = ndvi_ds.attributes()
            scale    = float(attrs.get("scale_factor",  0.0001))
            fill     = float(attrs.get("_FillValue",   -28672))
            offset   = float(attrs.get("add_offset",    0.0))
            sd.end()
        except Exception as e:
            log.debug(f"  pyhdf okuma hatası {hdf.name}: {e}")
            continue

        ndvi = np.where(ndvi_raw == fill, np.nan, ndvi_raw / scale + offset)
        ndvi = np.where(ndvi < -1, np.nan, ndvi)
        tiles.setdefault((h, v), []).append(ndvi)
        ok += 1

    if not tiles:
        log.warning("  Hiç NDVI verisi okunamadı (pyhdf başarısız).")
        return

    log.info(f"  {ok} dosya okundu, {len(tiles)} benzersiz tile bulundu.")

    # Her tile → zamansal ortalama → GeoTIFF (sinüzoidal)
    tmp_tifs = []
    for (h, v), arrays in tiles.items():
        mean_ndvi = np.nanmean(np.stack(arrays, axis=0), axis=0).astype("float32")
        x_min = X0 + h * TILE_M
        y_max = Y0 - v * TILE_M
        transform = from_origin(x_min, y_max, PIX_SIZE, PIX_SIZE)

        tmp_path = ndvi_dir / f"_tmp_tile_h{h:02d}v{v:02d}.tif"
        with rasterio.open(tmp_path, "w",
                           driver="GTiff", dtype="float32",
                           count=1, crs=crs_sinu, transform=transform,
                           height=TILE_SIZE, width=TILE_SIZE,
                           nodata=-9999, compress="lzw") as dst:
            dst.write(np.where(np.isnan(mean_ndvi), -9999, mean_ndvi), 1)
        tmp_tifs.append(tmp_path)

    log.info(f"  {len(tmp_tifs)} tile GeoTIFF → EPSG:4326 mozaik yapılıyor...")

    # Mozaik + reproject + Türkiye bbox
    out_path = RASTER_DIR / "ndvi_turkey.tif"
    warp_opts = gdal.WarpOptions(
        format="GTiff",
        dstSRS="EPSG:4326",
        outputBounds=(TURKEY["W"], TURKEY["S"], TURKEY["E"], TURKEY["N"]),
        outputBoundsSRS="EPSG:4326",
        xRes=0.009009,
        yRes=0.009009,
        resampleAlg=gdal.GRA_Average,
        srcNodata=-9999,
        dstNodata=-9999,
        creationOptions=["COMPRESS=LZW"],
    )
    gdal.Warp(str(out_path), [str(p) for p in tmp_tifs], options=warp_opts)

    for p in tmp_tifs:
        p.unlink(missing_ok=True)

    if out_path.exists():
        with rasterio.open(out_path) as src:
            arr = src.read(1, masked=True)
        log.info(f"  NDVI kaydedildi: {out_path.name}")
        log.info(f"    NDVI aralik: [{float(arr.min()):.3f}, {float(arr.max()):.3f}]")
        log.info(f"    Boyut: {out_path.stat().st_size/1024/1024:.1f} MB")
    else:
        log.error("  ndvi_turkey.tif oluşturulamadı (gdal.Warp başarısız).")


# ── 6. SoilGrids → K Faktörü ─────────────────────────────────────────────────

# SoilGrids WCS (Web Coverage Service) endpoint
# ISRIC SoilGrids v2.0 — 250m çözünürlük, global
# WCS 2.0.1: her değişken için ayrı endpoint
SOILGRIDS_WCS_BASE = "https://maps.isric.org/mapproxy/{var}.wcs"

# İndirilecek toprak değişkenleri ve SoilGrids katman adları
# Derinlik: 0-30 cm (sl1=0-5, sl2=5-15, sl3=15-30 cm → ağırlıklı ort.)
SOILGRIDS_LAYERS = {
    "clay": {
        "layer":  "clay_0-30cm_mean",
        "unit":   "g/kg",
        "scale":  0.1,      # g/kg → %
        "desc":   "Kil içeriği (0-30cm, %)"
    },
    "silt": {
        "layer":  "silt_0-30cm_mean",
        "unit":   "g/kg",
        "scale":  0.1,
        "desc":   "Silt içeriği (0-30cm, %)"
    },
    "sand": {
        "layer":  "sand_0-30cm_mean",
        "unit":   "g/kg",
        "scale":  0.1,
        "desc":   "Kum içeriği (0-30cm, %)"
    },
    "soc": {
        "layer":  "soc_0-30cm_mean",
        "unit":   "dg/kg",
        "scale":  0.01,     # dg/kg → %
        "desc":   "Organik karbon (0-30cm, %)"
    },
}

# Türkiye bbox — SoilGrids EPSG:4326
TURKEY_WCS_BBOX = f"{TURKEY['W']},{TURKEY['S']},{TURKEY['E']},{TURKEY['N']}"


def download_soilgrids() -> bool:
    """
    SoilGrids v2.0 VRT dosyaları üzerinden toprak değişkenlerini indirir.
    GDAL /vsicurl/ ile uzak VRT'yi okur, EPSG:4326'ya kırpar ve kaydeder.
    3 derinlik katmanı (0-5, 5-15, 15-30 cm) ağırlıklı ortalaması = 0-30 cm.

    Kaynak: https://files.isric.org/soilgrids/latest/data/
    """
    log.info("\n[6/6] SoilGrids v2.0 — Toprak Değişkenleri (K Faktörü)")
    log.info("─" * 50)

    k_out = RASTER_DIR / "k_factor_turkey.tif"
    if k_out.exists() and k_out.stat().st_size > 100_000:
        log.info("  [CACHE] K faktörü mevcut, atlanıyor.")
        return True

    log.info("  Kaynak: ISRIC files.isric.org — VRT/COG, 250m")

    try:
        from osgeo import gdal
        import rasterio
        import numpy as np
        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", "120")
        gdal.SetConfigOption("CPL_VSIL_CURL_CACHE_SIZE", "128000000")
    except ImportError as e:
        log.error(f"  GDAL veya rasterio bulunamadı: {e}")
        return False

    soil_dir = RASTER_DIR / "soilgrids"
    soil_dir.mkdir(parents=True, exist_ok=True)

    ISRIC_BASE = "https://files.isric.org/soilgrids/latest/data"
    # (derinlik, kalınlık_cm) — ağırlıklı ortalama için
    DEPTHS = [("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15)]
    TOTAL_W = 30

    downloaded = {}

    for var_name, cfg in SOILGRIDS_LAYERS.items():
        out_path = soil_dir / f"soilgrids_{var_name}_turkey.tif"

        if out_path.exists() and out_path.stat().st_size > 10_000:
            log.info(f"  [CACHE] {var_name} mevcut.")
            downloaded[var_name] = out_path
            continue

        log.info(f"  [{var_name}] İndiriliyor: {cfg['desc']}")

        depth_arrays = []
        meta = None

        for depth, weight in DEPTHS:
            vrt_url = f"/vsicurl/{ISRIC_BASE}/{var_name}/{var_name}_{depth}_mean.vrt"
            tmp_path = str(soil_dir / f"_{var_name}_{depth}.tif")

            log.info(f"    [{depth}] Kırpılıyor...")
            try:
                ds = gdal.Warp(
                    tmp_path,
                    vrt_url,
                    format="GTiff",
                    dstSRS="EPSG:4326",
                    outputBounds=(TURKEY["W"], TURKEY["S"],
                                  TURKEY["E"], TURKEY["N"]),
                    outputBoundsSRS="EPSG:4326",
                    xRes=0.002083333,
                    yRes=0.002083333,
                    resampleAlg=gdal.GRA_Bilinear,
                    creationOptions=["COMPRESS=LZW", "TILED=YES"],
                )
                ds = None  # flush

                with rasterio.open(tmp_path) as src:
                    arr = src.read(1).astype(float)
                    nd  = src.nodata if src.nodata is not None else -32768
                    arr = np.where(arr == nd, np.nan, arr)
                    depth_arrays.append(arr * weight)
                    if meta is None:
                        meta = src.meta.copy()

                Path(tmp_path).unlink(missing_ok=True)
                log.info(f"    [{depth}] OK")

            except Exception as e:
                log.error(f"    [{depth}] Hata: {e}")
                Path(tmp_path).unlink(missing_ok=True)

        if len(depth_arrays) == 0:
            log.warning(f"  [{var_name}] Hiç derinlik katmanı indirilemedi.")
            continue

        # Ağırlıklı ortalama — scale _compute_k_factor'da uygulanır, burada ham değer
        actual_w = sum(w for _, w in DEPTHS[:len(depth_arrays)])
        mean_arr = np.nansum(depth_arrays, axis=0) / actual_w

        meta.update({
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": -9999,
            "compress": "lzw",
        })
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(np.where(np.isnan(mean_arr), -9999, mean_arr).astype("float32"), 1)

        size_mb = out_path.stat().st_size / 1024 / 1024
        log.info(f"  ✓ {var_name}: {size_mb:.1f} MB  "
                 f"(ort={np.nanmean(mean_arr):.2f} {cfg['unit']})")
        downloaded[var_name] = out_path

    if len(downloaded) < 4:
        missing = [v for v in SOILGRIDS_LAYERS if v not in downloaded]
        log.warning(f"  Eksik değişkenler: {missing} — sentetik K kullanılacak.")

    if downloaded:
        _compute_k_factor(downloaded, soil_dir)
        return True

    return False


def _compute_k_factor(downloaded: dict, soil_dir: Path):
    """
    EPIC formülü ile K faktörü hesaplar.

    Williams (1990) EPIC modeli:
      K = f1 × f2 × f3 × f4

    Burada:
      f1 = kum ve organik madde etkisi
      f2 = kil/silt oranı etkisi
      f3 = organik karbon etkisi
      f4 = permeabilite sınıfı (sabit 3 → orta)

    Referanslar:
      - Williams et al. (1990) EPIC model
      - Renard et al. (1997) RUSLE handbook
      - Torri et al. (1997) — Avrupa uyarlaması
    """
    log.info("\n  [K-FAKTÖRÜ] EPIC formülü ile hesaplanıyor...")
    log.info("  Yöntem: Williams (1990) EPIC model")

    try:
        import rasterio
        import numpy as np
        from rasterio.warp import reproject, Resampling

        # Referans raster (clay kullan)
        ref_var = next(iter(downloaded))
        with rasterio.open(downloaded[ref_var]) as ref:
            meta   = ref.meta.copy()
            shape  = (ref.height, ref.width)
            transform = ref.transform
            crs    = ref.crs

        # Her değişkeni oku ve referans grid'e hizala
        arrays = {}
        for var_name, path in downloaded.items():
            with rasterio.open(path) as src:
                arr = src.read(1).astype(float)
                nodata = src.nodata if src.nodata else -32768

                # Nodata maskele
                arr = np.where(arr == nodata, np.nan, arr)

                # Scale uygula
                scale = SOILGRIDS_LAYERS[var_name]["scale"]
                arr = arr * scale

                # Boyut uyumsuzluğu varsa yeniden örnekle
                if arr.shape != shape:
                    arr_resampled = np.full(shape, np.nan, dtype=float)
                    reproject(
                        source=arr,
                        destination=arr_resampled,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=crs,
                        resampling=Resampling.bilinear,
                    )
                    arr = arr_resampled

                arrays[var_name] = arr
                log.info(f"    {var_name}: ort={np.nanmean(arr):.2f}, "
                         f"std={np.nanstd(arr):.2f} {SOILGRIDS_LAYERS[var_name]['unit']}")

        # Eksik değişkenler için Türkiye ortalama değerleri kullan
        defaults = {"clay": 25.0, "silt": 30.0, "sand": 45.0, "soc": 1.2}
        for var in ["clay", "silt", "sand", "soc"]:
            if var not in arrays:
                log.warning(f"  [{var}] eksik — varsayılan değer: {defaults[var]}")
                arrays[var] = np.full(shape, defaults[var], dtype=float)

        clay = arrays["clay"]
        silt = arrays["silt"]
        sand = arrays["sand"]
        soc  = arrays["soc"]

        # ── EPIC K faktörü formülü ──────────────────────────────────────
        # SN1 = kum fraksiyonu (100 - sand%) / 100
        SN1 = (100 - sand) / 100

        # f1: kum ve organik madde
        f1 = 0.2 + 0.3 * np.exp(-0.0256 * sand * (1 - silt / 100))

        # f2: silt / (kil + silt) oranı
        denom_f2 = clay + silt
        denom_f2 = np.where(denom_f2 == 0, 0.001, denom_f2)
        f2 = (silt / denom_f2) ** 0.3

        # f3: organik karbon azaltma faktörü
        f3 = 1 - (0.25 * soc) / (soc + np.exp(3.72 - 2.95 * soc))

        # f4: permeabilite (sınıf 3 = orta → sabit 0.7)
        f4 = 1 - (0.7 * SN1) / (SN1 + np.exp(-5.51 + 22.9 * SN1))

        K = f1 * f2 * f3 * f4

        # Fiziksel sınırlar: K ∈ [0.01, 0.65] t·h·MJ⁻¹·mm⁻¹
        K = np.clip(K, 0.01, 0.65)

        # Nodata maske — herhangi bir girdi NaN ise çıktı da NaN
        nan_mask = np.isnan(clay) | np.isnan(silt) | np.isnan(sand) | np.isnan(soc)
        K = np.where(nan_mask, np.nan, K)

        log.info(f"\n  K faktörü istatistikleri:")
        log.info(f"    Ortalama : {np.nanmean(K):.4f} t·h·MJ⁻¹·mm⁻¹")
        log.info(f"    Std      : {np.nanstd(K):.4f}")
        log.info(f"    Min      : {np.nanmin(K):.4f}")
        log.info(f"    Max      : {np.nanmax(K):.4f}")
        log.info(f"    NaN      : {np.isnan(K).sum():,} piksel")

        # Kaydet
        out_path = RASTER_DIR / "k_factor_turkey.tif"
        meta.update({
            "driver":  "GTiff",
            "dtype":   "float32",
            "count":   1,
            "nodata":  -9999,
            "compress": "lzw",
        })

        with rasterio.open(out_path, "w", **meta) as dst:
            out_arr = np.where(np.isnan(K), -9999, K).astype("float32")
            dst.write(out_arr, 1)

        log.info(f"\n  ✓ K faktörü rasterı kaydedildi: {out_path}")
        log.info(f"    Boyut: {out_path.stat().st_size/1024/1024:.1f} MB")
        log.info(f"    Çözünürlük: ~250m (SoilGrids)")
        log.info(f"    Pipeline'da otomatik kullanılacak (S3 değişkeni)")

    except ImportError:
        log.error("  rasterio kurulu değil: pip install rasterio")
    except Exception as e:
        log.error(f"  K faktörü hesaplama hatası: {e}")
        import traceback
        log.error(traceback.format_exc())


# ── Durum kontrolü ────────────────────────────────────────────────────────────

def check_data_status():
    """Mevcut veri durumunu raporlar."""
    print("\n" + "="*60)
    print("VERİ DURUM RAPORU")
    print("="*60)

    checks = [
        # (açıklama, dosya yolu, zorunlu mu)
        ("WorldClim Baseline BIO1",    WC_DIR / "baseline/wc2.1_2.5m_bio1.tif",  True),
        ("WorldClim Baseline BIO5",    WC_DIR / "baseline/wc2.1_2.5m_bio5.tif",  True),
        ("WorldClim Baseline BIO12",   WC_DIR / "baseline/wc2.1_2.5m_bio12.tif", True),
        ("WorldClim Baseline BIO15",   WC_DIR / "baseline/wc2.1_2.5m_bio15.tif", True),
        ("WorldClim SSP245/2050", WC_DIR / "ssp245_50", True),
        ("WorldClim SSP585/2100", WC_DIR / "ssp585_90", True),
        ("SRTM Eğim",     RASTER_DIR / "srtm_slope_turkey.tif", False),
        ("SRTM TWI",      RASTER_DIR / "srtm_twi_turkey.tif",   False),
        ("MODIS NDVI",    RASTER_DIR / "ndvi_turkey.tif",        False),
        ("HydroRIVERS",   RASTER_DIR / "hydrosheds",             False),
        ("SoilGrids Kil", RASTER_DIR / "soilgrids/soilgrids_clay_turkey.tif", False),
        ("K Faktörü",     RASTER_DIR / "k_factor_turkey.tif",   False),
    ]

    ready = 0
    total = len(checks)

    for desc, path, required in checks:
        if path.exists():
            if path.is_dir():
                n_files = len(list(path.glob("*.tif"))) + len(list(path.glob("*.shp")))
                status = f"✅  {n_files} dosya"
            else:
                size_mb = path.stat().st_size / 1024 / 1024
                status = f"✅  {size_mb:.1f} MB"
            ready += 1
        else:
            status = "❌  EKSİK" + (" (zorunlu)" if required else " (opsiyonel→sentetik)")

        print(f"  {'[Z]' if required else '[O]'} {desc:40s} {status}")

    print(f"\n  Hazır: {ready}/{total}")
    req_missing = sum(1 for d, p, r in checks if r and not p.exists())
    if req_missing > 0:
        print(f"  ⚠ {req_missing} zorunlu veri eksik — sentetik veriyle çalışılacak.")
    else:
        print("  ✓ Tüm zorunlu veriler mevcut.")
    print()


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FRCVI Pipeline — Veri İndirme"
    )
    parser.add_argument("--skip-nasa", action="store_true",
                        help="NASA Earthdata gerektiren verileri atla (SRTM, MODIS)")
    parser.add_argument("--only", choices=["worldclim", "srtm", "hydrosheds", "modis", "soilgrids"],
                        help="Sadece belirtilen veriyi indir")
    parser.add_argument("--check", action="store_true",
                        help="Mevcut veri durumunu göster ve çık")
    args = parser.parse_args()

    if args.check:
        check_data_status()
        return

    log.info("=" * 60)
    log.info("FRCVI Veri İndirme — Başlıyor")
    log.info("=" * 60)
    check_data_status()

    results = {}

    if args.only == "worldclim" or args.only is None:
        results["WorldClim Baseline"] = download_worldclim_baseline()
        results["WorldClim CMIP6"]    = download_worldclim_cmip6()

    if args.only == "hydrosheds" or args.only is None:
        results["HydroRIVERS"] = download_hydrosheds()

    if args.only == "soilgrids" or args.only is None:
        results["SoilGrids + K Faktörü"] = download_soilgrids()

    if not args.skip_nasa:
        if args.only == "srtm" or args.only is None:
            results["SRTM"] = download_srtm()
        if args.only == "modis" or args.only is None:
            results["MODIS NDVI"] = download_modis_ndvi()
    else:
        log.info("\n[NASA] --skip-nasa aktif: SRTM ve MODIS atlanıyor.")
        log.info("  Sentetik verilerle çalışılacak (test modu).")

    # Özet
    log.info("\n" + "="*60)
    log.info("İNDİRME ÖZETİ")
    log.info("="*60)
    for name, success in results.items():
        status = "✓ BAŞARILI" if success else "✗ BAŞARISIZ / ATLANILDI"
        log.info(f"  {name:30s}: {status}")

    check_data_status()
    log.info("İndirme tamamlandı. Şimdi pipeline çalıştırabilirsiniz:")
    log.info("  see README.md for the run order")


if __name__ == "__main__":
    main()
