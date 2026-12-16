#!/usr/bin/env python3
"""Table S3: envelope width and 3-month breach share for the 20 largest grain producers.

Reads results/country_envelope_metrics.csv (country_envelope_metrics.py) and writes
results/tableS3_country_leverage.csv and .tex (the .tex is what Overleaf's \\input{tableS3_country_leverage}
includes). All values are SPAM 2020 all grains at loss fraction 1 (2020 exposure under complete
disruption), not observed losses.

Columns: share of global grain production; grain harvested area; envelope width at 10% of national grain
area and its rank among all countries in the metrics file; width at M_D 4; the smallest share of national
grain area whose loss reaches the national 3-month supply on the upper envelope, and the M_D of that area.
The caption also reports the share that uniform yields would give (threshold / production, the same for
every country because national thresholds scale with production) and the producers' combined share.

Provenance: written in the Nov-Dec 2026 audit as scripts/drafts/tableS3_country_leverage.py (PR 22) and
adopted as SI Table S3 on 2026-12-14; moved here and commented in the 2026-12-15 cleanup, output unchanged.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Shorter country names for the table
SHORT = {'United States of America': 'United States', 'Russian Federation': 'Russia', 'Viet Nam': 'Vietnam',
         'Iran (Islamic Republic of)': 'Iran'}
N = 20   # number of producers listed


def main():
    """Write Table S3 (CSV and LaTeX) for the N largest producers."""
    m = pd.read_csv(ROOT / 'results/country_envelope_metrics.csv').sort_values('production_kcal', ascending=False)
    t = m.head(N).copy()
    t['Country'] = t.country.map(lambda c: SHORT.get(c, c))
    # rank among all countries in the metrics file (1 = widest envelope)
    t['rank_width'] = m.width_10pct.rank(ascending=False, method='min').loc[t.index].astype(int)
    out = pd.DataFrame({
        'Country': t.Country,
        'Share of global grain production (%)': (t.share_global * 100).round(1),
        'Grain harvested area (km2)': t.area_km2.round(-2).astype(int),
        'Envelope width at 10% of area': t.width_10pct.round(1),
        'Width rank of %d countries' % len(m): t.rank_width,
        'Envelope width at M_D 4': t.width_M4.round(1),
        'Area share to reach 3-month supply (%)': (t.frac_cross_3m * 100).round(1),
        'M_D to reach 3-month supply': t.M_cross_3m.round(2),
    })
    out.to_csv(ROOT / 'results/tableS3_country_leverage.csv', index=False)
    cover = t.share_global.sum() * 100   # combined share of the N producers
    # With uniform yields, the area share that reaches the 3-month supply equals threshold / production
    uniform = (m.threshold_3m_kcal / m.production_kcal).iloc[0] * 100

    # LaTeX rows; <<placeholders>> in the caption are filled below
    rows = []
    for _, r in out.iterrows():
        rows.append(f"        {r.Country} & {r.iloc[1]:.1f} & {r.iloc[2]:,} & {r.iloc[3]:.1f} & {r.iloc[4]} & "
                    f"{r.iloc[5]:.1f} & {r.iloc[6]:.1f} & {r.iloc[7]:.2f} \\\\")
    tex = r"""\begin{table}[H]
    \centering
    \caption{\textbf{Location leverage of the 20 largest grain producers.} SPAM 2020 all grains at loss fraction 1. Envelope width is upper-envelope production divided by lower-envelope production when 10\% of national grain area is disrupted (Figure~3A), and at a fixed disruption of $10^4$~km$^2$ ($M_D=4$). Width rank is among the <<n>> countries with at least 1,000~km$^2$ of grain. The area share is the smallest share of national grain area whose loss reaches the national 3-month supply on the upper envelope, where the national 3-month supply is the global USDA PSD Allgrain 3-month supply (2019--2021) scaled by the country’s share of SPAM grain energy (kcal). With uniform yields it would be <<u>>\%. $M_D$ to reach 3-month supply is $\log_{10}$ of that area in km$^2$. These <<k>> countries hold <<c>>\% of global grain production. Values are 2020 exposure under complete disruption, not observed losses.}
    \label{tab:S3_country_leverage}
    \small
    \begin{tabular}{lrrrrrrr}
        \toprule
        & \textbf{Share of} & \textbf{Grain} & \textbf{Width at} & \textbf{Width} & \textbf{Width at} & \textbf{Area share to} & \textbf{$M_D$ to reach} \\
        \textbf{Country} & \textbf{production} & \textbf{area} & \textbf{10\% area} & \textbf{rank} & \textbf{$M_D$ 4} & \textbf{3-month supply} & \textbf{3-month supply} \\
         & (\%) & (km$^2$) & & & & (\%) & \\
        \midrule
""".replace("<<n>>", str(len(m))).replace("<<u>>", f"{uniform:.1f}").replace("<<k>>", str(N)).replace("<<c>>", f"{cover:.0f}") + "\n".join(rows) + r"""
        \bottomrule
    \end{tabular}
\end{table}
"""
    (ROOT / 'results/tableS3_country_leverage.tex').write_text(tex)
    print(out.to_string(index=False)); print('coverage %.1f%%' % cover)


if __name__ == '__main__':
    main()
