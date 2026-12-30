"""Download a ~1 km tree-cover mask for Sweden and Finland from ESA WorldCover 2021."""
import os, sys
import rasterio, geopandas as gpd
from rasterio.enums import Resampling
from shapely.geometry import box
w = gpd.read_file(os.environ.get("COUNTRIES_SHP", "data/naturalearth/ne_10m_admin_0_countries.shp"))
area = w[w.ADMIN.isin(["Sweden", "Finland"])].geometry.union_all()
out = sys.argv[1] if len(sys.argv) > 1 else "data/nordic_inputs/worldcover"
os.makedirs(out, exist_ok=True)
url = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{:02d}E{:03d}_Map.tif"
done = missing = 0
for lat in range(54, 70, 3):
    for lon in range(9, 34, 3):
        if not area.intersects(box(lon, lat, lon + 3, lat + 3)):
            continue
        name = f"forest_N{lat:02d}E{lon:03d}.tif"
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="3"):
                with rasterio.open("/vsicurl/" + url.format(lat, lon)) as src:
                    n = 333
                    a = src.read(1, out_shape=(n, n), resampling=Resampling.mode)
                    tr = src.transform * src.transform.scale(src.width / n, src.height / n)
                    prof = dict(driver="GTiff", height=n, width=n, count=1, dtype="uint8", crs=src.crs, transform=tr, compress="deflate")
        except rasterio.errors.RasterioIOError as e:
            print("no tile", lat, lon, str(e)[:120]); missing += 1; continue
        with rasterio.open(f"{out}/{name}", "w", **prof) as dst:
            dst.write((a == 10).astype(np.uint8), 1)
        done += 1
        print(name, "tree share %.2f" % (a == 10).mean(), flush=True)
print("tiles", done, "missing", missing)
