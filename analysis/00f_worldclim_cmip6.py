"""
Adım 0f: WorldClim v2.1 CMIP6 — 2081-2100 Dönemi İndirme
===========================================================
"2100 senaryosu" için şu an 2061-2080 kullanılıyordu.
Bu script 2081-2100 dönemini (gerçek 2100 proxisi) indirir.

Kaynak: https://geodata.ucdavis.edu/cmip6/2.5m/
Modeller: BCC-CSM2-MR, CNRM-CM6-1, IPSL-CM6A-LR, MRI-ESM2-0
SSP'ler: ssp245, ssp585
Dönem: 2081-2100
Değişkenler: tüm biyoiklim (19 band, bio4/bio12/bio13 kullanılacak)

Her dosya ~150MB, toplam 8 dosya (~1.2GB).

Çıktı: data/worldclim/ssp245_90/
        data/worldclim/ssp585_90/
"""

import requests
import logging
from pathlib import Path
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path("data")
WC_DIR   = DATA_DIR / "worldclim"

MODELS = [
    "BCC-CSM2-MR",
    "CNRM-CM6-1",
    "IPSL-CM6A-LR",
    "MRI-ESM2-0",
]

SSPS = ["ssp245", "ssp585"]
PERIODS = {"2041-2060": "50", "2081-2100": "90"}

# UC Davis WorldClim URL
BASE_URL = "https://geodata.ucdavis.edu/cmip6/2.5m/{model}/{ssp}/wc2.1_2.5m_bioc_{model}_{ssp}_{period}.tif"


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    """Dosyayı streaming olarak indirir, ilerlemeyi loglar."""
    if dest.exists():
        size_mb = dest.stat().st_size / 1e6
        log.info(f"  [MEVCUT] {dest.name} ({size_mb:.0f} MB)")
        return True

    for attempt in range(1, retries + 1):
        try:
            log.info(f"  [{attempt}/{retries}] İndiriliyor: {url}")
            r = requests.get(url, stream=True, timeout=120,
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 404:
                log.warning(f"  404 — dosya bulunamadı: {url}")
                return False
            r.raise_for_status()

            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1MB chunk
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded / total * 100
                        if downloaded % (20 * 1024 * 1024) < 1024 * 1024:  # her 20MB'da bir log
                            log.info(f"    {pct:.0f}% — {downloaded/1e6:.0f}/{total/1e6:.0f} MB")

            size_mb = dest.stat().st_size / 1e6
            log.info(f"  ✓ Tamamlandı: {dest.name} ({size_mb:.0f} MB)")
            return True

        except Exception as e:
            log.warning(f"  Deneme {attempt} başarısız: {e}")
            if dest.exists():
                dest.unlink()
            if attempt < retries:
                time.sleep(5)

    return False


def main():
    failed = []
    for period, suffix in PERIODS.items():
        for ssp in SSPS:
            dest_dir = WC_DIR / f"{ssp}_{suffix}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            for model in MODELS:
                url = BASE_URL.format(model=model, ssp=ssp, period=period)
                dest = dest_dir / f"wc2.1_2.5m_bioc_{model}_{ssp}_{period}.tif"
                log.info(f"{model} / {ssp} / {period}")
                if not download_file(url, dest):
                    failed.append(dest.name)

    if failed:
        raise SystemExit(f"Missing CMIP6 files: {failed}")
    log.info("All CMIP6 files are in place.")


if __name__ == "__main__":
    main()
