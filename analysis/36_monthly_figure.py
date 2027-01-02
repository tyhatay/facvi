"""
Figure 6 of the article: monthly snow cover and soft ground in forest cells with 90+ snow days.
Run from the repository root after analysis/31_soft_season.py project.
"""
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

t = pd.read_csv("outputs/checks/soft_season_all.csv")
t = t[(t.set == "forest_snow90") & (t.tmean == "tmax") & (t.frost == 0) & (t.wet.astype(str) == "gaussen")]
get = lambda c: 100 * np.array([ast.literal_eval(v) for v in t[c]])
months = list("JFMAMJJASOND")
x = np.arange(12)
fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.3))
for a, var, title, c0, c1 in ((ax[0], "snow", "(a) Snow-covered share of the month (%)", "#08519c", "#6baed6"),
                              (ax[1], "soft", "(b) Snow-free, unfrozen and wet share (%)", "#8c510a", "#dfc27d")):
    now, fut = get(var + "_by_month_now")[0], get(var + "_by_month_fut")
    mean = fut.mean(axis=0)
    a.bar(x - 0.2, now, 0.4, color=c0, label="Present, 2001–2023")
    a.bar(x + 0.2, mean, 0.4, color=c1, label="SSP2-4.5, 2041–60")
    a.errorbar(x + 0.2, mean, yerr=[mean - fut.min(axis=0), fut.max(axis=0) - mean], fmt="none", ecolor="#222",
               elinewidth=0.9, capsize=2.5)
    a.set_title(title, fontsize=11, fontweight="bold")
    a.set_xticks(x, months)
    a.set_xlabel("Month")
    a.set_ylim(0, 108)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=0.25)
    a.legend(fontsize=9, loc="upper center" if var == "snow" else "upper left")
fig.tight_layout()
fig.savefig("outputs/checks/monthly_snow_and_soft_ground.png", dpi=300)
