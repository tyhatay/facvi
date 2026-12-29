"""
Figure 2: FACVI construction pipeline.

Redraws the layout of FACVI.drawio with matplotlib, with SRTM feeding the
Physical block and HydroRIVERS / ESA WorldCover listed as data sources.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parents[1] / "outputs" / "Figure 2.png"

PURPLE = ("#e1d5e7", "#9673a6")
BLUE = ("#dae8fc", "#6c8ebf")
GREEN = ("#d5e8d4", "#82b366")
RED = ("#f8cecc", "#b85450")
YELLOW = ("#fff2cc", "#d6b656")
ORANGE = ("#ffe6cc", "#d79b00")
TEAL = ("#b0e3e6", "#0e8088")
GREY = ("#bac8d3", "#23445d")

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
fig = plt.figure(figsize=(10.6, 6.6), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(48, 1108)
ax.set_ylim(696, 36)
ax.axis("off")


def box(x, y, w, h, text, colors, size=8.2, bold=True, rotation=0, align="center", radius=6):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=fc, ec=ec, lw=0.9, zorder=3))
    tx = x + 9 if align == "left" else x + w / 2
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size, rotation=rotation,
            fontweight="bold" if bold else "normal", zorder=4, linespacing=1.25)


def arrow(points, color):
    """Smooth elbow connector through drawio-style waypoints."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    mid = points[1][1] if len(points) > 2 else (y0 + y1) / 2
    verts = [(x0, y0), (x0, mid), ((x0 + x1) / 2, mid), (x1, mid), (x1, y1)]
    codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3]
    if abs(x1 - x0) < 2:
        verts, codes = [(x0, y0), (x1, y1)], [MPath.MOVETO, MPath.LINETO]
    ax.add_patch(FancyArrowPatch(path=MPath(verts, codes), arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=0.9, zorder=2, shrinkA=0, shrinkB=0))


def bracket(y0, y1, label, color="black"):
    ax.plot([184, 160, 160, 184], [y0, y0, y1, y1], color=color, lw=1.5, zorder=3)
    ax.plot([137, 160], [(y0 + y1) / 2] * 2, color=color, lw=1.5, zorder=3)
    ax.text(100, (y0 + y1) / 2, label, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=color, linespacing=1.3)


# Data sources
sources = ["WorldClim 2.1\nCMIP6", "SRTM 30 m\n(NASA)", "SoilGrids v2.0",
           "MODIS NDVI\n(MOD13A3)", "MODIS Snow\n(MOD10CM)", "OpenStreetMap\n(osmnx)",
           "HydroRIVERS\nv1.0", "GDF\nInfrastructure"]
sx = [200 + i * 113.7 for i in range(8)]
for x, label in zip(sx, sources):
    box(x, 40, 106, 60, label, PURPLE)

arrow([(sx[0] + 53, 100), (334, 130)], BLUE[1])
for i in (1, 2, 3, 4):
    arrow([(sx[i] + 53, 100), (652, 116), (652, 130)], GREEN[1])
for i in (5, 6, 7):
    arrow([(sx[i] + 53, 100), (974, 116), (974, 130)], RED[1])

# Variables
for i, t in enumerate(["C1 - |Δ| Mean temperature", "C2 - |Δ| Annual precipitation",
                       "C3 - |Δ| Max-month temperature", "C4 - |Δ| Precipitation seasonality"]):
    box(230, 130 + 40 * i, 208, 30, t, BLUE, align="left", radius=4)
for i, t in enumerate(["S1 - Slope (°)", "S2 - Topographic Wetness Index",
                       "S3 - Soil erodibility (K-factor)", "S4 - NDVI (inverted)",
                       "S5 - Snow cover days yr$^{-1}$"]):
    box(548, 130 + 40 * i, 208, 30, t, GREEN, align="left", radius=4)
for i, t in enumerate(["N1 - Road density (inv.)", "N2 - Road surface quality (inv.)",
                       "N3 - Drainage proximity", "N4 - Distance to fire watchtower",
                       "N5 - Distance to fire mgmt. centre"]):
    box(870, 130 + 40 * i, 208, 30, t, RED, align="left", radius=4)
box(195, 130, 30, 150, "Climate Exposure (C)", BLUE, rotation=90, radius=4)
box(515, 130, 30, 190, "Physical Sensitivity (S)", GREEN, rotation=90, radius=4)
box(837, 130, 30, 190, "Network Accessibility (N)", RED, rotation=90, radius=4)

# Entropy weighting
arrow([(334, 280), (334, 340), (640, 361)], BLUE[1])
arrow([(652, 320), (640, 361)], GREEN[1])
arrow([(974, 320), (974, 340), (640, 361)], RED[1])
box(390, 361, 500, 36, "Shannon entropy weighting (50% within-dimension cap; OECD 2008)",
    YELLOW, radius=0)

# Dimension scores
arrow([(640, 397), (319, 430)], BLUE[1])
arrow([(640, 397), (640, 430)], GREEN[1])
arrow([(640, 397), (959, 430)], RED[1])
box(200, 430, 238, 30, "Climate Score (C)\nw = 40% | n = 4 variables", BLUE)
box(522, 430, 236, 30, "Physical Score (S)\nw = 35% | n = 5 variables", GREEN)
box(840, 430, 238, 30, "Network Score (N)\nw = 25% | n = 5 variables", RED)

# Composite
arrow([(319, 460), (640, 500)], BLUE[1])
arrow([(640, 460), (640, 500)], GREEN[1])
arrow([(959, 460), (640, 500)], RED[1])
box(370, 500, 540, 60,
    "FACVI Composite Score (per 1 km$^2$ grid cell, n = 352,349)\n"
    "Grid: ESA WorldCover 2021 tree cover with adjacency buffer\n"
    "Five classes: Very Low → Low → Moderate → High → Very High", ORANGE)

# Scenarios and outputs
box(220, 609, 270, 60, "4 scenario-horizon combinations\nSSP2-4.5 and SSP5-8.5 for 2050 and 2100", TEAL)
arrow([(355, 609), (505, 560)], GREY[1])
for x, t in zip([536, 676, 816, 958], ["Spatial &\necoregion\nanalysis", "Scenario\ncomparison",
                                       "GDF response-\ntime evaluation", "Sensitivity\nanalysis"]):
    box(x, 609, 120, 60, t, GREY)
    arrow([(640, 560), (x + 60, 609)], GREY[1])

bracket(40, 100, "Data\nSources")
bracket(130, 320, "Variables\n(14 total)")
bracket(361, 397, "Entropy\nweights")
bracket(427, 463, "Dimension\nScore")
bracket(500, 560, "FACVI\nIndex", color="#a50040")
bracket(598, 690, "Scenarios\n&\nOutputs")

fig.savefig(OUT, dpi=300)
plt.close(fig)
print("saved", OUT)
