#!/usr/bin/env python3
"""Draft Figure 4, version 2: the exceedance curve with the observed record on it.

Same exponential model as scripts/fig4_overhaul.py, with three changes for review:
  * the observed annual shortfalls (detrended USDA Allgrain, world) are plotted as empirical
    exceedance points at the magnitude whose upper-envelope production equals each shortfall,
    so the calibrated range and the extrapolation are both visible;
  * the axis is zoomed to the range where the curve changes, with a top axis giving the
    shortfall as a share of world grain production;
  * thin lines show the same model with other detrending choices (quadratic, cubic trend;
    year-on-year change), since the return periods depend on that choice.
Run from the repo root; set AGRICHTER_SPAM_ROOT if SPAM is not under it.
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)
from fig4_overhaul import calculate_shocks  # noqa: E402
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.data.usda_wide import load_usda_wide  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
import matplotlib as mpl  # noqa: E402
import classic_style  # noqa: E402

logging.disable(logging.ERROR)
mpl.rcParams.update(mpl.rcParamsDefault)
classic_style.apply()

OUT = ROOT / 'results/drafts'
RED, GAP = '#b2182b', 'crimson'
COLORS = {'3-month supply': '#e08214', 'Total stocks': '#762a83'}
K = -np.log(0.32)  # the fig4_overhaul calibration: P(shortfall > sigma) = 0.32
XLIM = (4.0, 6.6)


def shock_series():
    p = load_usda_wide('production')
    a = p[(p.Commodity == 'Allgrain') & (p.Country == 'World')].sort_values('Year')
    y, v = a.Year.values.astype(float), a.Value.values.astype(float)
    out = {}
    for deg, name in ((1, 'Linear trend (used)'), (2, 'Quadratic trend'), (3, 'Cubic trend')):
        tr = np.poly1d(np.polyfit(y, v, deg))(y)
        out[name] = (v - tr) / tr
    out['Year-on-year change'] = np.diff(v) / v[:-1]
    return y, out


def main():
    stats = calculate_shocks()
    config = Config(crop_type='allgrain', root_dir='.')
    kcal_per_tmt = 1e9 * config.get_caloric_content()
    prod_kcal = stats['current_trend_prod'] * kcal_per_tmt
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    M_env, P_up = np.log10(env['upper_bound_harvest']), env['upper_bound_production']
    mags = np.linspace(*XLIM, 300)
    loss = np.interp(mags, M_env, P_up)                 # kcal lost at magnitude M (upper envelope)
    frac_at = lambda m: np.interp(m, M_env, P_up) / prod_kcal          # noqa: E731
    m_at = lambda f: np.interp(f * prod_kcal, P_up, M_env)              # noqa: E731

    years, series = shock_series()
    sh = series['Linear trend (used)']
    rng = np.random.default_rng(42)
    boot = np.array([np.exp(-loss / (np.std(rng.choice(sh, len(sh))) * prod_kcal / K)) for _ in range(1000)])
    p50, p_lo, p_hi = (np.percentile(boot, q, axis=0) for q in (50, 2.5, 97.5))
    scale = stats['sigma'] * prod_kcal / K

    fig = plt.figure(figsize=(8.6, 8.6))
    ax = fig.add_axes([0.13, 0.30, 0.72, 0.60])
    # extrapolation beyond the largest observed shortfall
    f_max = -sh.min()
    m_max = float(m_at(f_max))
    ax.axvspan(m_max, XLIM[1], color='#f0f0f0', zorder=0, lw=0)
    ax.text(m_max + 0.03, 1.5e-4, 'Extrapolation', fontsize=13, color='#555555', va='bottom', rotation=90)

    th = {'3-month supply': (stats['avg_cons'] / 4.0) * kcal_per_tmt, 'Total stocks': stats['avg_stocks'] * kcal_per_tmt}
    m_th = {k: float(np.interp(v, P_up, M_env)) for k, v in th.items()}
    mask = mags >= m_th['Total stocks']
    ax.fill_between(mags, p50, 1e-4, where=mask, color=GAP, alpha=0.15, lw=0)
    ax.fill_between(mags, p50, 1e-4, where=mask, facecolor='none', edgecolor=GAP, alpha=0.7, hatch='///', lw=0)
    ax.fill_between(mags, p_lo, p_hi, color='#bdbdbd', alpha=0.6, lw=0)
    # other detrending choices, same calibration
    for (name, s), ls in zip([(k, v) for k, v in series.items() if k != 'Linear trend (used)'], [':', '-.', (0, (5, 2))]):
        ax.plot(mags, np.exp(-loss / (np.std(s) * prod_kcal / K)), color='#444444', lw=1.3, ls=ls, label=name)
    ax.plot(mags, p50, color=RED, lw=3.2, label='Exponential model (linear trend)')

    # empirical exceedance of the observed shortfalls (Weibull plotting position over all years)
    losses = np.sort(-sh[sh < 0])[::-1]
    emp_p = np.arange(1, len(losses) + 1) / (len(sh) + 1)
    ax.scatter(m_at(losses), emp_p, s=34, color='white', edgecolor='#222222', lw=1.0, zorder=5,
               label='Observed shortfalls, 1960–2025')

    rp_lines = []
    for label, val in th.items():
        m = m_th[label]
        rp = np.exp(val / scale)
        ax.axvline(m, color=COLORS[label], ls='--', lw=2.2)
        rp_lines.append((label, m, rp))
    (l3, m3, r3), (ls_, ms, rs) = rp_lines
    ax.text(m3 - 0.04, 2.2e-4, f'3-month supply\n(RP ~{r3:.0f} yr)', color=COLORS[l3], rotation=90,
            ha='right', va='bottom', fontsize=14, linespacing=1.1)
    ax.text(ms + 0.04, 0.55, f'Total stocks\n(RP {"%s" % (">1,000" if rs > 1000 else "~%.0f" % rs)} yr)',
            color=COLORS[ls_], rotation=90, ha='left', va='top', fontsize=14, linespacing=1.1)

    ax.set_yscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel('Magnitude ($M_D$)')
    ax.set_ylabel('Annual exceedance probability')
    ax.grid(True, which='major', color='#d9d9d9', lw=0.7)
    ax.tick_params(right=False, top=False)
    ax_rp = ax.twinx()
    ax_rp.set_yscale('log')
    ax_rp.set_ylim(ax.get_ylim())
    ax_rp.set_yticks([1, 0.1, 0.01, 0.001, 0.0001])
    ax_rp.set_yticklabels(['1', '10', '100', '1,000', '10,000'])
    ax_rp.minorticks_off()
    ax_rp.set_ylabel('Return period (years)')
    # top axis: shortfall as a share of world grain production
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    shares = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    ax_top.set_xticks([float(m_at(f)) for f in shares])
    ax_top.set_xticklabels([f'{int(f * 100)}%' for f in shares])
    ax_top.minorticks_off()
    ax_top.set_xlabel('Shortfall, share of world grain production')

    h, lab = ax.get_legend_handles_labels()
    order = [lab.index('Exponential model (linear trend)'), lab.index('Observed shortfalls, 1960–2025')] + \
        [lab.index(n) for n in ('Quadratic trend', 'Cubic trend', 'Year-on-year change')]
    handles = [h[i] for i in order] + [mpatches.Patch(color='#bdbdbd', alpha=0.6, label='95% interval (bootstrap)'),
                                        mpatches.Patch(facecolor='#f9d5d9', edgecolor=GAP, hatch='///', lw=0.8,
                                                       label='Fragility gap')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=13,
              frameon=True, edgecolor='#bdbdbd', handlelength=2.4, columnspacing=1.4)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig4_v2.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    rows = []
    for name, s in series.items():
        sc = np.std(s) * prod_kcal / K
        rows.append((name, round(float(np.std(s)), 4), round(float(-s.min()), 4),
                     *(round(float(np.exp(v / sc))) for v in th.values())))
    print('largest observed shortfall', round(f_max, 4), 'at M', round(m_max, 3), '| thresholds M', m_th)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
