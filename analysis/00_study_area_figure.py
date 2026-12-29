"""
00_study_area_figure.py
Study area figure (Figure 1) for the FACVI manuscript.
Layout:
  - Main map (left ~69%): RESOLVE ecoregions + forest boundary + cities
                          + fire watchtowers (N4) + fire management centres (N5)
  - Inset (top-right): regional context, top-aligned with main map
  - Legend (bottom-right): all map elements, bottom-aligned with main map
Output: outputs/fig_study_area.png  (300 dpi)
"""

import os
import warnings
warnings.filterwarnings("ignore")
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import natural_earth, Reader

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

ROOT   = Path(__file__).parent.parent
ECO_F  = ROOT / "data" / "ecoregions_turkey.gpkg"
GRID_F = ROOT / "data" / "turkey_grid_forest_climate.gpkg"
OUT    = ROOT / "outputs" / "Figure 1.png"

OGM_BASE   = Path(os.environ.get("FACVI_OGM_DIR", "data/ogm"))
GDB_YANGIN = OGM_BASE / "YANGIN.gdb"
GDB_TKE    = OGM_BASE / "YAYIN_TOPLU_KORUMA.gdb"

CRS          = ccrs.PlateCarree()
EXTENT       = [25.5, 45.0, 35.5, 43.0]   # Turkey map extent
INSET_EXTENT = [18,   68,   22,   58]      # regional inset extent

# ── City labels (lon, lat, label, offset_lon, offset_lat) ────────────────────
CITIES = [
    (28.98, 41.01, "İstanbul",   0.15,  0.25),
    (32.86, 39.93, "Ankara",     0.20,  0.25),
    (27.14, 38.42, "İzmir",      0.22, -0.40),
    (30.70, 36.90, "Antalya",    0.20,  0.25),
    (39.73, 41.00, "Trabzon",    0.20,  0.25),
    (41.28, 39.90, "Erzurum",    0.20,  0.25),
    (40.23, 37.91, "Diyarbakır", 0.20, -0.38),
    (43.33, 38.50, "Van",        0.20,  0.25),
    (36.18, 37.00, "Adana",      0.20,  0.25),
    (29.06, 40.18, "Bursa",      0.20,  0.25),
    (38.68, 39.92, "Elazığ",     0.20,  0.25),
]

# ── Forest-containing ecoregions ──────────────────────────────────────────────
FOREST_ECOS = {
    "Eastern Mediterranean conifer-broadleaf forests",
    "Eastern Anatolian deciduous forests",
    "Northern Anatolian conifer and deciduous forests",
    "Caucasus mixed forests",
    "Southern Anatolian montane conifer and deciduous forests",
    "Aegean and Western Turkey sclerophyllous and mixed forests",
    "Central Anatolian steppe and woodlands",
    "Anatolian conifer and deciduous mixed forests",
    "Euxine-Colchic broadleaf forests",
    "Eastern Anatolian montane steppe",
    "Zagros Mountains forest steppe",
    "Balkan mixed forests",
}

# ── Override similar reds so ecoregions are visually distinct ─────────────────
COLOR_OVERRIDE = {
    # Aegean-W Turkey: was #FF7F7C (pinkish-red) → warm amber
    "Aegean and Western Turkey sclerophyllous and mixed forests": "#E8973A",
    # Anatolian Mixed: was #A80000 (same dark red as S.Anatolian) → olive-green
    "Anatolian conifer and deciduous mixed forests": "#5C8A2A",
    # Cyprus Med: was #A80000 → light brown (barely appears)
    "Cyprus Mediterranean forests": "#C8A87A",
}


def get_natural_earth(resolution, category, name):
    return natural_earth(resolution=resolution, category=category, name=name)


def load_turkey(resolution="10m"):
    shp = get_natural_earth(resolution, "cultural", "admin_0_countries")
    geoms = [r.geometry for r in Reader(shp).records()
             if r.attributes.get("NAME_EN", "") in ("Turkey", "Türkiye")
             or r.attributes.get("NAME", "") in ("Turkey", "Türkiye")]
    return gpd.GeoDataFrame(geometry=geoms, crs=4326) if geoms else None


def north_arrow(ax, x=0.964, y0=0.07, y1=0.14):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black",
                                lw=1.5, mutation_scale=10))
    ax.text(x, y1 + 0.015, "N", ha="center", va="bottom",
            transform=ax.transAxes, fontsize=10,
            fontweight="bold", color="black")


def scalebar_outside(ax_sb, length_m=200_000):
    """Draw scale bar in a plain axes below the main map (figure coords)."""
    # ax_sb spans [0,1]×[0,1] in its own frame
    # Place bar left-of-centre, vertically centred
    bar_frac = 0.22     # bar width as fraction of ax_sb width
    x0, x1  = 0.05, 0.05 + bar_frac
    yc       = 0.52     # vertical centre
    tick_h   = 0.25     # tick half-height in axes fraction

    # Main bar
    ax_sb.plot([x0, x1], [yc, yc], color="black", lw=2.5,
               solid_capstyle="butt", transform=ax_sb.transAxes, clip_on=False)
    # End ticks
    for xp in [x0, x1]:
        ax_sb.plot([xp, xp], [yc - tick_h, yc + tick_h],
                   color="black", lw=1.8,
                   transform=ax_sb.transAxes, clip_on=False)
    # Mid-point tick (100 km)
    xm = (x0 + x1) / 2
    ax_sb.plot([xm, xm], [yc - tick_h * 0.6, yc + tick_h * 0.6],
               color="black", lw=1.4,
               transform=ax_sb.transAxes, clip_on=False)

    # Labels
    for xp, lbl in [(x0, "0"), (xm, "100"), (x1, "200 km")]:
        ax_sb.text(xp, yc - tick_h - 0.05, lbl,
                   ha="center", va="top", fontsize=9.5,
                   transform=ax_sb.transAxes)


def main():
    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("[LOAD] Ecoregions...")
    eco = gpd.read_file(ECO_F).to_crs(4326)

    log.info("[LOAD] Grid geometry...")
    grid = gpd.read_file(GRID_F, columns=["geometry"]).to_crs(4326)

    log.info("[LOAD] Fire watchtowers (N4)...")
    watchtowers = gpd.read_file(str(GDB_YANGIN), layer="YANGIN_KULESI",
                                engine="pyogrio").to_crs(4326)
    log.info(f"  → {len(watchtowers):,} fire watchtowers")

    log.info("[LOAD] Fire management centres (N5)...")
    tke = gpd.read_file(str(GDB_TKE), layer="TKE_MERKEZI",
                        engine="pyogrio").to_crs(4326)
    log.info(f"  → {len(tke):,} fire management centres")

    log.info("[DISSOLVE] Forest boundary (~60 s)...")
    forest_bound = grid.dissolve()

    log.info("[LOAD] Turkey boundary (Natural Earth)...")
    turkey = load_turkey()

    # ── Figure geometry ───────────────────────────────────────────────────────
    # All fractions are [left, bottom, width, height]
    FIG_W, FIG_H = 10.0, 5.2

    L0, T0   = 0.01, 0.97          # main map left / top
    B0_MAP   = 0.10                 # main map bottom (leaves room for scalebar)
    SB_B     = 0.02                 # scalebar strip bottom
    SB_T     = 0.08                 # scalebar strip top
    MAIN_W   = 0.67
    RC_L     = L0 + MAIN_W + 0.015
    RC_W     = 1.0 - RC_L - 0.01

    TOTAL_H  = T0 - B0_MAP                # main map height
    INS_H    = TOTAL_H * 0.42
    INS_B    = T0 - INS_H                 # top-aligned with main map
    GAP      = 0.012
    LEG_T    = INS_B - GAP
    LEG_H    = LEG_T - B0_MAP             # bottom-aligned with main map

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    fig.patch.set_facecolor("white")

    ax     = fig.add_axes([L0,   B0_MAP, MAIN_W, TOTAL_H], projection=CRS)
    ax_ins = fig.add_axes([RC_L, INS_B,  RC_W,   INS_H],   projection=CRS)
    ax_leg = fig.add_axes([RC_L, B0_MAP, RC_W,   LEG_H])
    ax_leg.set_axis_off()

    # Scalebar axes — below main map, outside cartopy frame
    ax_sb  = fig.add_axes([L0, SB_B, MAIN_W, SB_T - SB_B])
    ax_sb.set_axis_off()

    # ── Main map ──────────────────────────────────────────────────────────────
    ax.set_extent(EXTENT, crs=CRS)

    ax.add_feature(cfeature.OCEAN.with_scale("10m"),
                   facecolor="#BFD9EC", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("10m"),
                   facecolor="#EDEAE4", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("10m"),
                   facecolor="#BFD9EC", edgecolor="none", zorder=2)
    ax.add_feature(cfeature.RIVERS.with_scale("10m"),
                   linewidth=0.35, edgecolor="#7BAABF", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"),
                   linewidth=0.5, edgecolor="#C0B090", zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),
                   linewidth=0.7, edgecolor="#7A7A7A", zorder=5)

    # Ecoregion polygons
    legend_patches = []
    for _, row in eco.iterrows():
        is_forest = row["ECO_NAME"] in FOREST_ECOS
        color = COLOR_OVERRIDE.get(row["ECO_NAME"], row["COLOR"] or "#C0C0C0")
        alpha = 0.90 if is_forest else 0.28
        lw    = 0.25
        gpd.GeoDataFrame([row], geometry="geometry", crs=eco.crs).plot(
            ax=ax, facecolor=color, edgecolor="white", linewidth=lw,
            alpha=alpha, transform=CRS, zorder=6
        )
        if is_forest:
            legend_patches.append(
                mpatches.Patch(facecolor=color, edgecolor="white",
                               linewidth=0.4, alpha=0.90,
                               label=row["ECO_SHORT"])
            )

    # Forest study area boundary
    forest_bound.boundary.plot(
        ax=ax, color="#1A6E1A", linewidth=1.2,
        transform=CRS, zorder=7
    )

    # Turkey border
    if turkey is not None:
        turkey.boundary.plot(ax=ax, color="#2A2A2A",
                             linewidth=1.5, transform=CRS, zorder=8)

    # City labels
    for lon, lat, label, dx, dy in CITIES:
        ax.plot(lon, lat, "o", color="black", ms=3.5, zorder=9,
                transform=CRS, markeredgewidth=0.4,
                markeredgecolor="white")
        ax.text(lon + dx, lat + dy, label, fontsize=10,
                color="#111111", transform=CRS, zorder=12,
                path_effects=[pe.withStroke(linewidth=2.2,
                                            foreground="white")])

    # Fire management centres (N5) — filled square, dark red
    ax.scatter(tke.geometry.x, tke.geometry.y,
               marker='s', s=7, color='#C1121F', alpha=0.75,
               transform=CRS, zorder=10,
               linewidths=0.3, edgecolors='white')

    # Fire watchtowers (N4) — filled triangle, amber
    ax.scatter(watchtowers.geometry.x, watchtowers.geometry.y,
               marker='^', s=8, color='#E07A00', alpha=0.75,
               transform=CRS, zorder=10,
               linewidths=0.3, edgecolors='white')

    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray",
                      alpha=0.5, linestyle="--", zorder=11)
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 10, "color": "#444444"}
    gl.ylabel_style = {"size": 10, "color": "#444444"}

    scalebar_outside(ax_sb)
    north_arrow(ax)


    # ── Regional inset ────────────────────────────────────────────────────────
    ax_ins.set_extent(INSET_EXTENT, crs=CRS)
    ax_ins.add_feature(cfeature.OCEAN.with_scale("50m"),
                       facecolor="#BFD9EC", zorder=0)
    ax_ins.add_feature(cfeature.LAND.with_scale("50m"),
                       facecolor="#E0DDD8", zorder=1)
    ax_ins.add_feature(cfeature.BORDERS.with_scale("50m"),
                       linewidth=0.35, edgecolor="#BBBBBB", zorder=2)
    ax_ins.add_feature(cfeature.COASTLINE.with_scale("50m"),
                       linewidth=0.4, edgecolor="#888888", zorder=3)

    # Turkey highlight
    if turkey is not None:
        turkey.plot(ax=ax_ins, facecolor="#E05C2A", edgecolor="#2A2A2A",
                    linewidth=0.7, transform=CRS, zorder=4)

    # Study area bounding box on inset
    rect = Rectangle(
        (EXTENT[0], EXTENT[2]),
        EXTENT[1] - EXTENT[0], EXTENT[3] - EXTENT[2],
        linewidth=1.5, edgecolor="#1A6E1A", facecolor="none",
        transform=CRS, zorder=5
    )
    ax_ins.add_patch(rect)

    # Thin border for inset
    for spine in ax_ins.spines.values():
        spine.set_linewidth(0.7)
        spine.set_edgecolor("#555555")

    # ── Legend ────────────────────────────────────────────────────────────────
    infra_handles = [
        Line2D([0], [0], color="#1A6E1A", linewidth=1.8,
               label="Forest study area boundary"),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#C1121F',
               markersize=6, markeredgecolor='white', markeredgewidth=0.3,
               label=f"Fire Management Centre (N5, n={len(tke):,})"),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#E07A00',
               markersize=6.5, markeredgecolor='white', markeredgewidth=0.3,
               label=f"Fire Watchtower (N4, n={len(watchtowers):,})"),
    ]
    legend_all = infra_handles + legend_patches

    leg = ax_leg.legend(
        handles=legend_all,
        title="Legend",
        title_fontsize=10.5,
        loc="upper left",
        fontsize=9.5,
        frameon=True, framealpha=0.95,
        edgecolor="#CCCCCC", ncol=1,
        handlelength=1.4, handleheight=0.9,
        borderpad=0.6, labelspacing=0.42,
        bbox_to_anchor=(0.0, 1.0)
    )
    leg.get_title().set_fontweight("bold")

    # ── Save ──────────────────────────────────────────────────────────────────
    log.info(f"[SAVE] {OUT}")
    plt.savefig(OUT, dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    log.info(f"✓ Saved: {OUT}")


if __name__ == "__main__":
    main()
