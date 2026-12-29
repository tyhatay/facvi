"""
TWI Hesaplama - pysheds D8 algoritması (metrik CRS)
====================================================
1. _srtm_250m.tif (WGS84) → _srtm_250m_utm.tif (EPSG:32636, 250m)
2. pysheds ile akış yönü + birikimi hesapla
3. TWI = ln(SCA / tan_slope) — metrik birimler
4. 1km WGS84'e yeniden örnekle → srtm_twi_turkey.tif
"""

import sys
import os
import subprocess
import numpy as np
from pathlib import Path
import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from pysheds.grid import Grid

RASTER_DIR = Path("data") / "rasters"
DEM_GEO    = RASTER_DIR / "_srtm_250m.tif"        # WGS84 giriş
DEM_UTM    = RASTER_DIR / "_srtm_250m_utm.tif"    # EPSG:32636 ara ürün
TWI_UTM    = RASTER_DIR / "_twi_250m_utm.tif"     # TWI metrik
TWI_1KM    = RASTER_DIR / "srtm_twi_turkey.tif"   # Son çıktı 1km WGS84

GDAL_WARP = os.environ.get("GDALWARP", "gdalwarp")

# SAGA vs pysheds: pysheds cell_slopes coğrafi CRS'de mesafeyi derece
# cinsinden böldüğünden yanlış sonuç verir. Çözüm: önce UTM'ye yansıt.


def warp_to_utm():
    if not DEM_GEO.exists():
        raw = RASTER_DIR / "srtm_turkey_raw.tif"
        subprocess.run([GDAL_WARP, "-tr", "0.00225", "0.00225", "-r", "average",
                        "-co", "COMPRESS=LZW", "-co", "BIGTIFF=YES", "-dstnodata", "-9999",
                        str(raw), str(DEM_GEO)], check=True)
    if DEM_UTM.exists():
        print(f"[1/5] UTM DEM zaten mevcut: {DEM_UTM}")
        return
    print("[1/5] DEM → UTM (EPSG:32636, 250m)...")
    cmd = [
        GDAL_WARP,
        "-t_srs", "EPSG:32636",
        "-tr", "250", "250",
        "-r", "bilinear",
        "-co", "COMPRESS=LZW",
        "-co", "TILED=YES",
        "-co", "BLOCKXSIZE=256",
        "-co", "BLOCKYSIZE=256",
        "-dstnodata", "-9999",
        str(DEM_GEO),
        str(DEM_UTM),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gdalwarp hatası: {r.stderr}")
    size_mb = DEM_UTM.stat().st_size / 1e6
    print(f"  UTM DEM oluşturuldu: {size_mb:.1f}MB")

    with rasterio.open(DEM_UTM) as src:
        print(f"  Shape: {src.shape}, CRS: {src.crs}")


def compute_twi():
    print(f"\n[2/5] TWI hesaplanıyor (pysheds D8)...")
    grid = Grid.from_raster(str(DEM_UTM))
    dem  = grid.read_raster(str(DEM_UTM))

    print("[3/5] Çukur doldurma...")
    pit_filled = grid.fill_pits(dem)
    flooded    = grid.fill_depressions(pit_filled)

    print("[4/5] Akış yönü ve birikimi...")
    fdir = grid.flowdir(flooded)
    acc  = grid.accumulation(fdir)

    print("[5/5] Eğim ve TWI...")
    slope_mm = grid.cell_slopes(flooded, fdir)  # m/m (metrik CRS'de doğru)

    with rasterio.open(DEM_UTM) as src:
        res_m = abs(src.transform.a)  # 250m
        profile = src.profile.copy()
        profile.update(
            dtype="float32", nodata=-9999.0, count=1,
            compress="LZW", tiled=True, blockxsize=256, blockysize=256
        )

    print(f"  Cell size: {res_m:.1f}m")

    # Specific catchment area: SCA = acc * cell_area / cell_width
    cell_area = res_m * res_m           # m²
    sca = acc.astype(np.float64) * cell_area / res_m  # m

    # slope floor: 0.001 m/m (≈ 0.057°) — önler log(0)
    slope_safe = np.where(slope_mm < 0.001, 0.001, slope_mm.astype(np.float64))

    # TWI = ln(SCA / tan(slope)) — slope_mm ≈ tan(slope) for m/m
    twi = np.log(sca / slope_safe)

    # Geçerli maske: sonlu + pozitif birikim
    valid_mask = np.isfinite(twi) & (np.asarray(acc) > 0)

    valid = twi[valid_mask]
    print(f"  Geçerli piksel: {valid_mask.sum():,}")
    print(f"  TWI aralığı: {valid.min():.2f} – {valid.max():.2f}")
    print(f"  Ortalama: {valid.mean():.2f}, Std: {valid.std():.2f}")
    pcts = np.percentile(valid, [5, 25, 50, 75, 95])
    print(f"  P5/P25/P50/P75/P95: {pcts[0]:.2f}/{pcts[1]:.2f}/{pcts[2]:.2f}/{pcts[3]:.2f}/{pcts[4]:.2f}")

    twi_out = np.where(valid_mask, twi, -9999.0).astype(np.float32)

    with rasterio.open(TWI_UTM, "w", **profile) as dst:
        dst.write(twi_out, 1)
    print(f"  UTM TWI kaydedildi: {TWI_UTM} ({TWI_UTM.stat().st_size/1e6:.1f}MB)")
    return valid


def resample_to_1km():
    print(f"\n[+] UTM 250m TWI → WGS84 1km...")
    dst_crs = CRS.from_epsg(4326)
    res_deg  = 0.008983          # ~1km at equator

    with rasterio.open(TWI_UTM) as src:
        bounds_src = src.bounds
        transform_src = src.transform
        src_crs = src.crs

        # Compute output grid in WGS84
        transform_dst, width, height = calculate_default_transform(
            src_crs, dst_crs,
            src.width, src.height,
            left=bounds_src.left, bottom=bounds_src.bottom,
            right=bounds_src.right, top=bounds_src.top,
            resolution=res_deg,
        )

        out_data = np.empty((height, width), dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=out_data,
            src_transform=transform_src,
            src_crs=src_crs,
            dst_transform=transform_dst,
            dst_crs=dst_crs,
            resampling=Resampling.average,
            src_nodata=-9999.0,
            dst_nodata=-9999.0,
        )

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": -9999.0,
        "width": width,
        "height": height,
        "count": 1,
        "crs": dst_crs,
        "transform": transform_dst,
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(TWI_1KM, "w", **profile) as dst:
        dst.write(out_data, 1)

    valid = out_data[out_data != -9999.0]
    valid = valid[np.isfinite(valid)]
    print(f"  1km TWI shape: {height}×{width}")
    print(f"  1km TWI aralığı: {valid.min():.2f} – {valid.max():.2f}")
    pcts = np.percentile(valid, [5, 25, 50, 75, 95])
    print(f"  P5/P25/P50/P75/P95: {pcts[0]:.2f}/{pcts[1]:.2f}/{pcts[2]:.2f}/{pcts[3]:.2f}/{pcts[4]:.2f}")
    print(f"  Kaydedildi: {TWI_1KM} ({TWI_1KM.stat().st_size/1e6:.1f}MB)")


def main():
    print("=" * 60)
    print("TWI Hesaplama — pysheds D8 (metrik UTM)")
    print("=" * 60)

    if not DEM_GEO.exists():
        print(f"HATA: {DEM_GEO} bulunamadı!")
        sys.exit(1)

    warp_to_utm()
    compute_twi()
    resample_to_1km()
    print("\nTWI başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
