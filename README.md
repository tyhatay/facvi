# FACVI — Forest Access Climate Vulnerability Index

## Current analysis: climate vulnerability of forest access (30 December 2026)

The manuscript (not yet published) now reads two things side by side instead of summing them into one score:

- a **present-day access constraint**: a 10-variable index (S1-S5, N1-N5) compared with wildfire first-response times;
- **projected climate exposure**: change in snow-covered days, warmest-month maximum temperature and warmest-quarter precipitation.

Run from the repository root, after the data preparation steps below (up to and including `06_spatial_analysis.py`):

```bash
python analysis/16_access_index_v2.py           # index, response time, sensitivity, landslides, snow projection
python analysis/17_vulnerability_by_region.py   # exposure by class and ecoregion, LISA
python analysis/18_robustness_of_exposure.py    # model-by-model check
python analysis/19_vulnerability_figures.py     # figures, written to outputs/v2/paper/
python analysis/21_open_data_index.py           # open-data version: Turkiye, and a preliminary trial in Portugal
python analysis/22_station_distance.py          # response time by distance to the nearest mapped fire station
```

`21` expects the Portugal inputs under `data/portugal_inputs/`: `osm/portugal-latest.osm.pbf` (Geofabrik), `dem/*.tif` (Copernicus GLO-30), `worldcover/*.tif` (ESA WorldCover 2021) and `soil/{clay,silt,sand,soc}_{0-5cm,5-15cm,15-30cm}.tif` (SoilGrids 2.0), plus `data/portugal_sgif/FOGOS.csv` (Portuguese Rural Fire Database, https://doi.org/10.5281/zenodo.24064308, CC BY 4.0). `20` and `21` need the Natural Earth 1:10m country shapefile; set `COUNTRIES_SHP` to its path.

`20a_nordic_forest_mask.py` and `20_exposure_other_countries.py` (Sweden, Finland, Portugal) are exploratory and are not part of the manuscript.

These scripts were run from the author's project folder. The copies here differ in file paths and in the added fire-station extraction step; of the copies, only `22_station_distance.py` was rerun.

## Earlier version (FACVI)

The rest of this file describes the earlier formulation, a composite of 14 variables. The images in `figures/` belong to it, not to the current manuscript.

## Variables

FACVI combines 14 variables across three dimensions:

| Dimension | Code | Variable | Source |
|-----------|------|----------|--------|
| Climate (40%) | C1 | Delta mean annual temperature | WorldClim v2.1 CMIP6 |
| | C2 | Delta annual precipitation | WorldClim v2.1 CMIP6 |
| | C3 | Delta max-month temperature | WorldClim v2.1 CMIP6 |
| | C4 | Delta precipitation seasonality | WorldClim v2.1 CMIP6 |
| Physical (35%) | S1 | Terrain slope | SRTM 30m |
| | S2 | Topographic Wetness Index | SRTM 30m (pysheds D8) |
| | S3 | Soil erodibility K-factor | SoilGrids v2.0 |
| | S4 | Vegetation cover / NDVI (inv.) | MODIS MOD13A3 |
| | S5 | Snow cover days | MODIS MOD10CM v6.1 |
| Network (25%) | N1 | Road density (inv.) | OpenStreetMap |
| | N2 | Road surface quality (inv.) | OpenStreetMap |
| | N3 | Stream proximity (inv.) | HydroRIVERS v1.0 |
| | N4 | Watchtower distance | National fire agency (optional) |
| | N5 | Fire management centre distance | National fire agency (optional) |

Weights are computed via Shannon entropy with dimension-level priors (OECD 2008). Four CMIP6 scenarios are processed: SSP2-4.5 and SSP5-8.5 at 2050 and 2100.

## Reproducing the Türkiye analysis (`analysis/`)

Run every script from the repository root. Inputs and outputs are written to `data/` and `outputs/`, which are not tracked.

```bash
python analysis/00_download_data.py          # WorldClim baseline, SRTM, HydroRIVERS, NDVI, SoilGrids
python analysis/00f_worldclim_cmip6.py       # CMIP6 layers, 2041-2060 and 2081-2100
python analysis/00c_forest_mask.py           # ESA WorldCover 2021 tree cover
python analysis/00d_ecoregion_prep.py        # RESOLVE Ecoregions 2017
python analysis/compute_twi_pysheds.py       # TWI (pysheds D8, EPSG:32636, 250 m)
python analysis/01_osm_download.py
python analysis/02_grid_density.py
python analysis/03_physical_variables.py
python analysis/04_climate_deltas.py
python analysis/02c_forest_filter.py
python analysis/00e_landslide_prep.py        # needs the MTA landslide inventory
python analysis/03b_dist_stream.py
python analysis/10_new_variables.py          # BIO15, fire watchtower and centre distances
python analysis/10b_modis_snow.py
python analysis/05_entropy_rvi.py            # weights and FACVI scores
python analysis/06_spatial_analysis.py
python analysis/07_sensitivity_analysis.py
python analysis/08_fire_validation.py        # needs GDF fire records
python analysis/09_compound_hazard.py        # needs the MTA landslide inventory
python analysis/12_ml_comparison.py
python analysis/15_no_fire_infrastructure.py # FACVI without N4 and N5
python analysis/00_study_area_figure.py      # Figure 1
python analysis/14_pipeline_figure.py        # Figure 2
```

Scripts `05` and `15` were rerun from this folder on the processed grid and reproduced the stored results. The full chain has not been rerun end to end from a clean download.

### Data that is not included

Grid data, GDF fire records, GDF fire watchtower and fire management centre locations, and the MTA landslide inventory are not redistributed here. Point `FACVI_OGM_DIR` to a folder holding your own copies of the institutional geodatabases. If `ogr2ogr` or `gdalwarp` is not on `PATH`, set `OGR2OGR` or `GDALWARP`.

MODIS downloads need a free NASA Earthdata account. Credentials are read from environment variables (`EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`; `10b_modis_snow.py` uses `EARTHDATA_USER` / `EARTHDATA_PASS`) and must never be stored in a file.

### Role of the fire-infrastructure variables

N4 and N5 carry 24.25% of the reference-scenario weight, while N1 to N3 together carry 0.74%. Without N4 and N5 the Network dimension keeps its 25% share, which is then distributed over N1 to N3. In the Türkiye data the rank correlation between this reduced index and the full index is 0.795, and its correlation with wildfire response time is 0.310 (full index: 0.367).

## Generalized pipeline (repository root)

### Country adaptation

All country-specific settings live in `config.py`. To run the pipeline for a different country, change only these fields:

```python
COUNTRY_NAME = "Germany"     # English name used by osmnx
COUNTRY_CODE = "deu"         # ISO 3166 alpha-3 (lowercase)
BBOX = {"west": 6.0, "south": 47.3, "east": 15.0, "north": 55.1}
CRS_METRIC   = "EPSG:32632"  # UTM zone for the study area
GEOFABRIK_URL = "https://download.geofabrik.de/europe/germany-latest.osm.pbf"
HYDRORIVERS_REGION = "eu"
SRTM_LAT_RANGE = (47, 56)
SRTM_LON_RANGE = (6, 16)
```

Country-specific paths derive from these settings. Output filenames are derived from `COUNTRY_CODE` automatically.

### Installation

Conda is recommended (handles GDAL binary builds):

```bash
conda create -n facvi python=3.11
conda activate facvi
conda install -c conda-forge gdal pyproj rasterio geopandas shapely pysheds \
    libpysal esda osmnx scikit-learn matplotlib numpy pandas pyhdf pyogrio
pip install shap
```

Or with pip (requires GDAL already installed on the system):

```bash
pip install -r requirements.txt
```

`ogr2ogr` (GDAL CLI) must be discoverable on `PATH`, or set the environment variable:

```bash
export GDAL_OGR2OGR=/path/to/ogr2ogr   # Linux/macOS
set GDAL_OGR2OGR=C:\path\to\ogr2ogr.exe  # Windows
```

### MODIS credentials

Steps 01 and 08 download MODIS data from NASA Earthdata. Credentials are read from environment variables only and must never be stored in any file:

```bash
export EARTHDATA_USERNAME=your_username
export EARTHDATA_PASSWORD=your_password
```

Register for a free account at https://urs.earthdata.nasa.gov/

### Pipeline steps

```
facvi/
  config.py                  Country settings and methodology parameters
  01_download_data.py        Download WorldClim, SRTM, HydroRIVERS, NDVI, SoilGrids
  02_forest_domain.py        ESA WorldCover forest mask, 1km grid creation
  03_auxiliary_data.py       RESOLVE Ecoregions 2017
  04_osm_roads.py            OSM road download and surface scoring
  05_road_grid.py            Road density per 1km cell (N1, N2)
  06_physical_variables.py   Slope, TWI (pysheds D8), K-factor, NDVI (S1-S4)
  07_stream_distance.py      HydroRIVERS stream distance (N3)
  08_snow_cover.py           MODIS snow cover days (S5)
  09_climate_deltas.py       WorldClim CMIP6 climate deltas (C1-C4)
  10_facvi.py                Shannon entropy weights and FACVI scores
  11_spatial_analysis.py     Moran's I, LISA, scenario comparison maps
  12_sensitivity.py          Monte Carlo and leave-one-out sensitivity
  13_fire_validation.py *    FACVI validation against fire records
  14_compound_hazard.py *    Compound hazard: high FACVI x landslide inventory
  15_ml_comparison.py *      Random Forest + SHAP vs. entropy weights
  run_pipeline.py            Orchestrator
```

`*` Steps 13-15 require external validation data (see below).

### Run the full pipeline

```bash
# Full run
python run_pipeline.py

# From step 09 onwards (if earlier outputs exist)
python run_pipeline.py --from-step 09

# With validation data
python run_pipeline.py \
  --fire-data data/fire_inventory.gpkg \
  --landslide data/landslide_inventory.gpkg

# Stop on first failure
python run_pipeline.py --stop-on-error
```

### Validation data formats

### Fire inventory (steps 13 and 15)

GeoPackage or CSV with columns:

| Column | Type | Description |
|--------|------|-------------|
| geometry | Point | Fire location (any CRS) |
| year | int | Calendar year |
| burned_area_ha | float | Total burned area (ha) |
| response_time_min | float | First response time in minutes (optional) |

Public sources:
- EFFIS (Europe): https://effis.jrc.ec.europa.eu/
- NASA FIRMS: https://firms.modaps.eosdis.nasa.gov/
- GWIS: https://gwis.jrc.ec.europa.eu/

### Landslide inventory (step 14)

GeoPackage or Shapefile with geometry (Point or Polygon, any CRS). No other columns required. Presence of a record within a grid cell is treated as hazard signal.

Public sources:
- NASA Global Landslide Catalog: https://gpm.nasa.gov/landslides/
- Froude & Petley (2018): https://doi.org/10.5194/nhess-18-2161-2018

### Outputs

After a full run, outputs are in:

```
data/
  {cc}_grid_1km.gpkg           1km grid with road density
  {cc}_grid_physical.gpkg      + slope, TWI, K-factor, NDVI, snow, stream dist.
  {cc}_grid_climate.gpkg       + climate deltas (C1-C4, all scenarios)
  {cc}_grid_forest_climate.gpkg  forest-filtered grid
  {cc}_rvi_all_scenarios.gpkg  + FACVI scores and classes
  entropy_weights.csv

outputs/
  fig_facvi_maps.png
  fig_entropy_weights.png
  fig_scenario_comparison.png
  fig_lisa_*.png
  fig_sensitivity.png
  moran_results.csv
  sensitivity_mc.csv
  sensitivity_exclusion.csv
  (validation outputs if steps 13-15 were run)
```

### Data directory structure

Create the following before running:

```
data/
  worldclim/
    baseline/        wc2.1_2.5m_bio01.tif ... bio19.tif
    ssp245_50/       wc2.1_2.5m_bioc_{MODEL}_ssp245_2041-2060.tif
    ssp245_90/
    ssp585_50/
    ssp585_90/
  rasters/           (auto-populated by 01_download_data.py)
```

If WorldClim files are absent, steps 09 and 10 fall back to spatially structured synthetic deltas (suitable for testing, not for publication).

## Methodology reference

Shannon entropy weighting:
> E_j = -(1/ln n) * sum(p_ij * ln(p_ij))

Hybrid weights:
> w_j = DIM_WEIGHT[dim(j)] * (within-dim entropy weight of j)
> capped at DIM_CAP=50% within each dimension

FACVI score:
> FACVI_i = sum(w_j * x*_ij)   where x* is min-max normalised to [0,1]

Risk classes: quintile-based (1 = Very Low, 5 = Very High).

## License

Code: MIT License.
Data: each source dataset carries its own license (WorldClim CC BY 4.0, OpenStreetMap ODbL, HydroRIVERS CC BY 4.0, MODIS and SRTM public domain via NASA).
