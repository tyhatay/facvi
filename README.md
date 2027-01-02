# Forest access constraints and projected climate exposure in Türkiye

Analysis code for a manuscript of the same title (not yet published).

The study reads two things side by side on a 1 km grid, without summing them into one score:

- **present-day access constraint**: an index of ten terrain and access variables (S1-S5, N1-N5), compared with the first-response times of forest fires;
- **projected climate exposure**: snow-covered days, and frozen, soft (unfrozen and humid) and dry ground month by month. Summer temperature and precipitation are reported as supplementary results.

Some file and column names still carry the labels `facvi` and `rvi` from an earlier formulation.

## Data

No data are stored in this repository.

Public inputs are downloaded by the scripts in step 1, or by hand into these folders:

- `data/climate_hist_download/`: the nine archives `wc2.1_cruts4.09_2.5m_{tmin,tmax,prec}_{2000-2009,2010-2019,2020-2024}.zip` (about 9.5 GB) from https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.09/
- `data/cmip6_monthly_download/`: `wc2.1_2.5m_{tmin,prec}_{BCC-CSM2-MR,CNRM-CM6-1,IPSL-CM6A-LR,MRI-ESM2-0}_ssp245_2041-2060.tif` (about 1.6 GB) from https://geodata.ucdavis.edu/cmip6/2.5m/
- `data/cmip6_tmax_download/`: the four matching `tmax` files (about 1 GB) from the same source

MODIS downloads need a free NASA Earthdata account. Credentials are read from environment variables (`EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`; `10b_modis_snow.py` uses `EARTHDATA_USER` / `EARTHDATA_PASS`) and must never be stored in a file.

**Not redistributed:** grid data, the forest fire records and the fire watchtower and fire management centre locations of the General Directorate of Forestry, and the MTA landslide inventory. Point `FACVI_OGM_DIR` to a folder holding your own copies of the institutional geodatabases. If `ogr2ogr` or `gdalwarp` is not on `PATH`, set `OGR2OGR` or `GDALWARP`.

Install the Python packages with `pip install -r requirements.txt` (GDAL is easiest through conda).

## How to run

Run every script from the repository root. Inputs and outputs go to `data/` and `outputs/`, which are not tracked.

### 1. Data preparation

```bash
python analysis/00_download_data.py          # WorldClim baseline, SRTM, HydroRIVERS, NDVI, SoilGrids
python analysis/00f_worldclim_cmip6.py       # CMIP6 layers, 2041-2060 and 2081-2100
python analysis/00c_forest_mask.py           # ESA WorldCover 2021 tree cover
python analysis/00d_ecoregion_prep.py        # RESOLVE Ecoregions 2017
python analysis/compute_twi_pysheds.py       # topographic wetness index
python analysis/01_osm_download.py
python analysis/02_grid_density.py
python analysis/03_physical_variables.py
python analysis/04_climate_deltas.py
python analysis/02c_forest_filter.py
python analysis/00e_landslide_prep.py        # needs the MTA landslide inventory
python analysis/03b_dist_stream.py
python analysis/10_new_variables.py          # fire watchtower and centre distances
python analysis/10b_modis_snow.py
python analysis/05_entropy_rvi.py            # variable preparation; also loaded by 16 and 21
python analysis/06_spatial_analysis.py       # also loaded by 16
```

### 2. Index, evaluation and figures

```bash
python analysis/23_climate_observed.py          # observed 2001-2023 bioclimatic variables
python analysis/28_fire_records.py              # evaluation records: forest fires only, duplicates removed
python analysis/16_access_index_v2.py           # index, response time, sensitivity, landslides, snow projection
python analysis/29_late_arrivals.py             # share of fires reached after more than 20 min, by class
python analysis/17_vulnerability_by_region.py   # exposure by class and ecoregion, LISA
python analysis/24_snow_temporal.py             # snow method: fit on 2001-2012, test on 2013-2023
python analysis/25_robustness.py                # summer contrast, elevation bands, alternative index constructions
python analysis/18_robustness_of_exposure.py    # model-by-model check
python analysis/26_article_figures.py           # result figures
python analysis/00_study_area_figure.py          # study area map
python analysis/27_workflow_figure.py           # workflow figure
python analysis/21_open_data_index.py           # open-data version: Turkiye, and a preliminary trial in Portugal
python analysis/22_station_distance.py          # response time by distance to the nearest mapped fire station
```

### 3. Monthly ground conditions and further checks

```bash
python analysis/30_revision_checks.py A        # evaluation without the fire-facility distances
python analysis/30_revision_checks.py B        # spatial dependence
python analysis/30_revision_checks.py C        # uncertainty of projected snow cover
python analysis/31_soft_season.py validate     # monthly snow model against observations
python analysis/31_soft_season.py project      # frozen, soft and dry ground by month, 2041-2060
python analysis/20a_nordic_forest_mask.py      # forest masks used by the Finnish comparison
python analysis/32_finland_test.py             # the monthly proxy applied to Finnish forest
python analysis/33_monthly_uncertainty.py      # intervals for the monthly results
python analysis/34_operations_by_region.py     # change in soft ground by ecoregion (article Table 4)
python analysis/35_overlap_and_thresholds.py   # long-snow forest against other forest, other time limits
python analysis/36_monthly_figure.py           # monthly snow and soft ground figure
```

The checks write to `outputs/checks/`.

## Figures

| In the article | Script | File it writes |
|---|---|---|
| Figure 1 | `00_study_area_figure.py` | `outputs/Figure 1.png` |
| Figure 2 | `27_workflow_figure.py` | `Figure_workflow.png` |
| Figures 3-5 | `26_article_figures.py` | `Figure 4`, `Figure 6`, `Figure 9` |
| Figure 6 | `36_monthly_figure.py` | `monthly_snow_and_soft_ground.png` |
| Figures S1-S3 | `26_article_figures.py` | `Figure 5`, `Figure 7`, `Figure 8` |
| Figure S4 | `26_article_figures.py` | `Figure 12` |

The numbers in the tables come from the files these scripts write; the tables themselves are not stored here.

## Notes

- `28` reads `YANGIN.gdb` from the folder in `FACVI_OGM_DIR`. It keeps record type `0` (field `YANGIN_TURU`), removes duplicate entries for the same place, date and hour, and drops records without a burned area. The meaning of the type codes was inferred from the record notes and from annual counts; it is not documented in the geodatabase.
- Snow-covered and frozen ground are climatic proxies, not measurements of soil frost or moisture.
- The Finnish comparison did not meet one of the criteria set for it in advance and is not a validation.
- `21` takes its cell definition, snow days and country outline from `20_exposure_other_countries.py`. It expects the Portugal inputs under `data/portugal_inputs/`: `osm/portugal-latest.osm.pbf` (Geofabrik), `dem/*.tif` (Copernicus GLO-30), `worldcover/*.tif` (ESA WorldCover 2021) and `soil/{clay,silt,sand,soc}_{0-5cm,5-15cm,15-30cm}.tif` (SoilGrids 2.0), plus `data/portugal_sgif/FOGOS.csv` (Portuguese Rural Fire Database, https://doi.org/10.5281/zenodo.24064308, CC BY 4.0).
- `20`, `20a` and `21` need the Natural Earth 1:10m country shapefile; set `COUNTRIES_SHP` to its path.
- These scripts were run from the author's project folder. The copies here differ in file paths and in the added fire-station extraction step in `21`. Of the copies, `05`, `16`, `17`, `18` and `22`-`29` were rerun from this folder. The full chain has not been rerun end to end from a clean download.

## License

Code: MIT License. Each source dataset carries its own licence (for example WorldClim CC BY 4.0, OpenStreetMap ODbL, HydroRIVERS CC BY 4.0; MODIS and SRTM are public domain through NASA).
