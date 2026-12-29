"""
Step 09: Ekorejyon İçi Heyelan Analizi + Bileşik Risk Haritası
===============================================================
İki analiz:

A) Ekorejyon içi FACVI × heyelan korelasyonu
   - Ulusal ölçekte AUC=0.389 (coğrafi tamamlayıcılık)
   - Ekorejyon içinde FACVI ve heyelan aynı tercihleri paylaşıyor mu?
   - Euxine-Colchic (Karadeniz), Southern Anatolian Montane vb.

B) Bileşik risk haritası (Compound Hazard)
   - High FACVI (Sınıf ≥ 4)  ×  landslide_risk = 1
   - Bu iki katmanın örtüşen alanları = en öncelikli koruma bölgeleri
"""

import os
import matplotlib
matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")

RVI_FILE = DATA_DIR / "turkey_rvi_all_scenarios.gpkg"
ECO_FILE = DATA_DIR / "ecoregions_turkey.gpkg"

MIN_CELLS   = 2_000   # ekorejyon içi analiz için minimum hücre sayısı
FACVI_HIGH  = 4       # sınıf ≥ 4 → "yüksek FACVI"
SCENARIO    = "ssp245_2050"


# ── Yardımcı: ekorejyon ataması ───────────────────────────────────────────────

def assign_ecoregions(grid: gpd.GeoDataFrame,
                       eco: gpd.GeoDataFrame) -> pd.Series:
    """Her grid hücresine ECO_NAME atar (spatial join + NN fallback)."""
    if eco.crs != grid.crs:
        eco = eco.to_crs(grid.crs)

    centroids = grid.copy()
    centroids["geometry"] = grid.geometry.centroid

    joined = gpd.sjoin(
        centroids[["geometry"]],
        eco[["ECO_NAME", "geometry"]],
        how="left", predicate="within"
    )
    eco_names = joined["ECO_NAME"].copy()

    # NN fallback — sınırda kalan hücreler
    unmatched = eco_names.isna()
    if unmatched.sum() > 0:
        nn = gpd.sjoin_nearest(
            centroids[unmatched][["geometry"]],
            eco[["ECO_NAME", "geometry"]],
            how="left"
        )
        eco_names.loc[unmatched] = nn["ECO_NAME"].values

    return eco_names


# ─────────────────────────────────────────────────────────────────────────────
# A) EKOREJYon içi analiz
# ─────────────────────────────────────────────────────────────────────────────

def ecoregion_landslide_analysis(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Her ekorejyon için:
      - n_cells, landslide_rate (%)
      - Spearman ρ (FACVI vs landslide_risk)
      - ROC-AUC
      - Sınıf bazlı heyelan oranları
    """
    rvi_col = f"RVI_{SCENARIO}"
    cls_col = f"RVI_class_{SCENARIO}"
    ls_col  = "landslide_risk"

    rows = []
    eco_names = sorted(grid["ECO_NAME"].dropna().unique())

    for eco_name in eco_names:
        sub = grid[grid["ECO_NAME"] == eco_name]
        n   = len(sub)
        if n < MIN_CELLS:
            continue

        facvi  = sub[rvi_col].values
        ls     = (sub[ls_col].values > 0).astype(int)   # binary: herhangi heyelan varlığı
        n_ls   = ls.sum()

        if n_ls < 50 or n_ls > n - 50:  # degenerate: too few or too many
            continue

        rho, pval = spearmanr(facvi, ls)
        try:
            auc = roc_auc_score(ls, facvi)
        except Exception:
            auc = np.nan

        # Sınıf bazlı heyelan oranı
        cls_arr = sub[cls_col].values
        class_rates = {}
        for cls in [1, 2, 3, 4, 5]:
            m = (cls_arr == cls)
            class_rates[cls] = ls[m].mean() * 100 if m.sum() > 0 else np.nan

        rows.append({
            "ecoregion":    eco_name,
            "n_cells":      n,
            "ls_rate_pct":  n_ls / n * 100,
            "n_landslide":  n_ls,
            "spearman_rho": rho,
            "spearman_p":   pval,
            "roc_auc":      auc,
            **{f"ls_rate_cls{c}": class_rates[c] for c in [1,2,3,4,5]},
        })

    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# B) Bileşik risk
# ─────────────────────────────────────────────────────────────────────────────

def compound_hazard_stats(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """Her ekorejyon için bileşik risk istatistikleri."""
    cls_col = f"RVI_class_{SCENARIO}"
    ls_col  = "landslide_risk"

    grid = grid.copy()
    grid["ls_binary"]    = (grid[ls_col] > 0).astype(int)
    grid["high_facvi"]   = (grid[cls_col] >= FACVI_HIGH).astype(int)
    grid["compound"]     = ((grid[cls_col] >= FACVI_HIGH) &
                            (grid["ls_binary"] == 1)).astype(int)

    n_tot      = len(grid)
    n_hfacvi   = grid["high_facvi"].sum()
    n_ls       = grid["ls_binary"].sum()
    n_compound = grid["compound"].sum()

    log.info(f"\n  Ulusal Bileşik Risk:")
    log.info(f"    Yüksek FACVI (Sınıf ≥{FACVI_HIGH})  : {n_hfacvi:,} ({n_hfacvi/n_tot*100:.1f}%)")
    log.info(f"    Heyelan riski                        : {n_ls:,} ({n_ls/n_tot*100:.1f}%)")
    log.info(f"    Bileşik (her ikisi)                  : {n_compound:,} ({n_compound/n_tot*100:.1f}%)")
    log.info(f"    Beklenen (bağımsız varsayım)         : {n_hfacvi*n_ls/n_tot:.0f}")

    # Ekorejyon bazlı
    eco_rows = []
    for eco_name, sub in grid.groupby("ECO_NAME"):
        if len(sub) < 500:
            continue
        n  = len(sub)
        nc = sub["compound"].sum()
        nh = sub["high_facvi"].sum()
        nl = sub["ls_binary"].sum()
        eco_rows.append({
            "ecoregion":       eco_name,
            "n_cells":         n,
            "n_high_facvi":    nh,
            "n_landslide":     nl,
            "n_compound":      nc,
            "compound_pct":    nc / n * 100,
            "pct_of_highfacvi_with_ls": nc / nh * 100 if nh > 0 else 0,
        })

    return (pd.DataFrame(eco_rows)
            .sort_values("n_compound", ascending=False))


# ─────────────────────────────────────────────────────────────────────────────
# Figürler
# ─────────────────────────────────────────────────────────────────────────────

# Kısa ekorejyon isimleri
ECO_SHORT = {
    "Southern Anatolian montane conifer and deciduous forests": "S. Anatolian Montane",
    "Eastern Mediterranean conifer-broadleaf forests":          "E. Mediterranean",
    "Aegean and Western Turkey sclerophyllous and mixed forests":"Aegean & W. Turkey",
    "Anatolian conifer and deciduous mixed forests":             "Anatolian Mixed",
    "Euxine-Colchic broadleaf forests":                         "Euxine-Colchic",
    "Northern Anatolian conifer and deciduous forests":          "N. Anatolian",
    "Eastern Anatolian deciduous forests":                       "E. Anatolian Decid.",
    "Caucasus mixed forests":                                    "Caucasus",
    "Central Anatolian steppe and woodlands":                    "C. Anatolian Steppe",
    "Zagros Mountains forest steppe":                            "Zagros",
    "Eastern Anatolian montane steppe":                          "E. Anatolian Montane",
    "Balkan mixed forests":                                      "Balkan",
}


def fig_ecoregion_analysis(eco_df: pd.DataFrame):
    """
    Panel (a): Ekorejyon × ROC-AUC bar chart
    Panel (b): Seçili ekorejyon sınıf bazlı heyelan oranı
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── (a) ROC-AUC per ecoregion ─────────────────────────────────────────────
    order  = eco_df.sort_values("roc_auc", ascending=True)
    labels = [ECO_SHORT.get(e, e[:20]) for e in order["ecoregion"]]
    aucs   = order["roc_auc"].values
    n_eco  = len(order)
    colors = ["#c0392b" if a >= 0.5 else "#2980b9" for a in aucs]

    bars = ax1.barh(range(n_eco), aucs, color=colors,
                    edgecolor="white", linewidth=0.6, height=0.7)
    ax1.axvline(0.5, color="#333", linewidth=1.4, linestyle="--",
                label="Random (AUC = 0.50)")
    for i, (bar, auc, rho, p) in enumerate(zip(
            bars, aucs, order["spearman_rho"], order["spearman_p"])):
        p_s  = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        sign = "+" if rho >= 0 else "−"
        ax1.text(max(auc, 0.5) + 0.003, i,
                 f"AUC={auc:.3f}  ρ={sign}{abs(rho):.3f}{p_s}",
                 va="center", ha="left", fontsize=9, color="#222")

    ax1.set_yticks(range(n_eco))
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlabel("ROC-AUC (FACVI → Landslide Inventory Presence)", fontsize=11)
    ax1.set_title("(a) Within-Ecoregion FACVI vs. MTA Landslide Inventory\n"
                  "SSP2-4.5 / 2050",
                  fontsize=12, fontweight="bold")
    ax1.set_xlim(0.30, 0.75)
    ax1.spines[["top","right"]].set_visible(False)

    red_p   = mpatches.Patch(color="#c0392b", label="AUC ≥ 0.50 (positive association)")
    blue_p  = mpatches.Patch(color="#2980b9", label="AUC < 0.50 (inverse association)")
    ax1.legend(handles=[red_p, blue_p], fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)

    # ── (b) Sınıf bazlı heyelan oranı — seçili ekorejyonlar ──────────────────
    HIGHLIGHT = [
        "Euxine-Colchic broadleaf forests",
        "Southern Anatolian montane conifer and deciduous forests",
        "Anatolian conifer and deciduous mixed forests",
        "Aegean and Western Turkey sclerophyllous and mixed forests",
    ]
    palette = ["#1a6faf", "#c0392b", "#27ae60", "#8e44ad"]
    cls_cols = [f"ls_rate_cls{c}" for c in [1,2,3,4,5]]
    x = np.arange(5)
    w = 0.18

    for i, (eco_name, color) in enumerate(zip(HIGHLIGHT, palette)):
        row = eco_df[eco_df["ecoregion"] == eco_name]
        if row.empty:
            continue
        rates = row[cls_cols].values.flatten()
        short = ECO_SHORT.get(eco_name, eco_name[:15])
        offset = (i - 1.5) * w
        ax2.bar(x + offset, rates, width=w, color=color,
                alpha=0.85, label=short, edgecolor="white", linewidth=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Very Low", "Low", "Medium", "High", "Very High"], fontsize=10)
    ax2.set_xlabel("FACVI Class (SSP2-4.5 / 2050)", fontsize=11)
    ax2.set_ylabel("Landslide Occurrence Rate (%)", fontsize=11)
    ax2.set_title("(b) Landslide Rate by FACVI Class — Selected Ecoregions\n"
                  "(positive slope = positive FACVI–landslide association within ecoregion)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9, loc="upper right")
    ax2.spines[["top","right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.5)

    plt.tight_layout()
    out = OUTPUT_DIR / "Figure S2.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Figür: {out}")


def fig_compound_map(grid: gpd.GeoDataFrame, comp_df: pd.DataFrame):
    """
    2×2 kategorik harita:
      - Kırmızı: Yüksek FACVI + Heyelan = Bileşik Risk
      - Turuncu: Yüksek FACVI, heyelan yok
      - Mavi: Düşük FACVI + Heyelan
      - Gri: Düşük FACVI, heyelan yok
    Panel (b): ekorejyon bazlı bileşik risk bar chart
    """
    cls_col = f"RVI_class_{SCENARIO}"
    ls_col  = "landslide_risk"

    grid = grid.copy()
    cat_colors = {1:"#d0d0d0", 2:"#3498db", 3:"#f39c12", 4:"#c0392b"}
    cat_labels = {
        1:"Low FACVI, no landslide inventory",
        2:"Low FACVI + landslide inventory",
        3:"High FACVI, no landslide inventory",
        4:"Compound hazard (High FACVI + landslide inventory)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5),
                                    gridspec_kw={"width_ratios":[1.6, 1]})

    # Kategori sıralaması önemli: önce 1 (gri), sonra renkli
    # Categorical sütun — ls_binary kullan
    grid["cat"] = 0
    grid.loc[(grid[cls_col] < FACVI_HIGH) & (grid["ls_binary"] == 0), "cat"] = 1
    grid.loc[(grid[cls_col] < FACVI_HIGH) & (grid["ls_binary"] == 1), "cat"] = 2
    grid.loc[(grid[cls_col] >= FACVI_HIGH) & (grid["ls_binary"] == 0), "cat"] = 3
    grid.loc[(grid[cls_col] >= FACVI_HIGH) & (grid["ls_binary"] == 1), "cat"] = 4

    for cat in [1, 2, 3, 4]:
        sub = grid[grid["cat"] == cat]
        if len(sub) == 0:
            continue
        sub.plot(ax=ax1, color=cat_colors[cat],
                 markersize=0.1, linewidth=0, alpha=0.85)

    # Lejand
    patches = [mpatches.Patch(color=cat_colors[c],
                               label=f"{cat_labels[c]}\n(n={int((grid['cat']==c).sum()):,})")
               for c in [4, 3, 2, 1]]
    ax1.legend(handles=patches, fontsize=9, loc="lower right",
               framealpha=0.9, title="Compound category", title_fontsize=10)
    ax1.set_title(f"(a) Compound Hazard Map: High FACVI + MTA Landslide Inventory\n"
                  f"SSP2-4.5 / 2050  |  Compound cells = "
                  f"{int((grid['cat']==4).sum()):,} ({int((grid['cat']==4).sum())/len(grid)*100:.1f}%)",
                  fontsize=12, fontweight="bold")
    ax1.axis("off")

    # ── (b) Ekorejyon bazlı bar ───────────────────────────────────────────────
    top = comp_df[comp_df["n_compound"] > 0].head(10).copy()
    labels_b = [ECO_SHORT.get(e, e[:18]) for e in top["ecoregion"]]
    x = np.arange(len(top))

    ax2.bar(x, top["n_compound"], color="#c0392b", alpha=0.85,
            edgecolor="white", linewidth=0.6, label="Compound hazard cells")
    ax2b = ax2.twinx()
    ax2b.plot(x, top["pct_of_highfacvi_with_ls"],
              color="#8e44ad", marker="o", linewidth=2,
              markersize=6, label="% of High-FACVI cells\nalso with landslide inventory")
    ax2b.set_ylabel("% of High-FACVI cells with landslide inventory", fontsize=9, color="#8e44ad")
    ax2b.tick_params(axis="y", labelcolor="#8e44ad")

    for i, (bar, val) in enumerate(zip(ax2.patches, top["n_compound"])):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + top["n_compound"].max()*0.02,
                 f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=9, rotation=35, ha="right")
    ax2.set_ylabel("Number of compound hazard cells", fontsize=10)
    ax2.set_title("(b) Compound hazard cells by ecoregion", fontsize=12, fontweight="bold")
    ax2.spines[["top"]].set_visible(False)
    ax2b.set_ylabel("% of High-FACVI cells with landslide inventory", fontsize=10, color="#8e44ad")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1+lines2, labels1+labels2, fontsize=9, loc="upper right")

    plt.suptitle(
        "Compound Hazard Analysis: FACVI × MTA Landslide Inventory\n"
        "Türkiye Forest-Access Grid — Candidate Infrastructure Adaptation Areas",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out = OUTPUT_DIR / "Figure 8.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"✓ Figür: {out}")


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main():
    log.info(f"[YÜKLE] {RVI_FILE}")
    grid = gpd.read_file(RVI_FILE, engine="pyogrio")
    log.info(f"  {len(grid):,} hücre")

    log.info(f"\n[EKOREJYON] {ECO_FILE} yükleniyor...")
    eco = gpd.read_file(ECO_FILE, engine="pyogrio")
    log.info(f"  {len(eco)} ekorejyon poligonu")

    # Binary heyelan varlık kolonu (landslide_risk sürekli alan değeri, >0 = varlık)
    grid["ls_binary"] = (grid["landslide_risk"] > 0).astype(int)
    log.info(f"  Heyelan olan hücre: {grid['ls_binary'].sum():,} ({grid['ls_binary'].mean()*100:.1f}%)")

    log.info("\n[ATAMA] Grid hücrelerine ekorejyon atanıyor...")
    grid["ECO_NAME"] = assign_ecoregions(grid, eco)
    n_assigned = grid["ECO_NAME"].notna().sum()
    log.info(f"  Atanan: {n_assigned:,} / {len(grid):,}")

    # ── A) Ekorejyon içi analiz ───────────────────────────────────────────────
    log.info("\n" + "="*60)
    log.info("[A] EKOREJYon içi FACVI × Heyelan analizi")
    log.info("="*60)
    eco_df = ecoregion_landslide_analysis(grid)

    log.info("\n  Ekorejyon            N       ls%    ρ       AUC")
    log.info("  " + "-"*60)
    for _, row in eco_df.iterrows():
        short = ECO_SHORT.get(row["ecoregion"], row["ecoregion"][:20])
        log.info(f"  {short:30s}  {row['n_cells']:7,}  "
                 f"{row['ls_rate_pct']:5.1f}%  "
                 f"{row['spearman_rho']:+.3f}  "
                 f"{row['roc_auc']:.3f}")

    eco_df.to_csv(OUTPUT_DIR / "ecoregion_landslide_analysis.csv",
                  index=False, encoding="utf-8-sig")

    # ── B) Bileşik risk ───────────────────────────────────────────────────────
    log.info("\n" + "="*60)
    log.info("[B] BİLEŞİK RİSK analizi")
    log.info("="*60)
    comp_df = compound_hazard_stats(grid)

    comp_df.to_csv(OUTPUT_DIR / "compound_hazard_ecoregion.csv",
                   index=False, encoding="utf-8-sig")

    # ── Figürler ──────────────────────────────────────────────────────────────
    log.info("[FİGÜR A] Ekorejyon içi analiz figürü...")
    fig_ecoregion_analysis(eco_df)

    log.info("[FİGÜR B] Bileşik risk haritası...")
    fig_compound_map(grid, comp_df)

    log.info("\n" + "="*60)
    log.info("Step 09 tamamlandı. outputs/ klasörüne bakın.")
    log.info("="*60)


if __name__ == "__main__":
    main()
