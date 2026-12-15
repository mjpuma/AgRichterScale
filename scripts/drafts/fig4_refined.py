#!/usr/bin/env python3
"""Draft Figure 4 (refined): the Fragility Gap, with the Feb 2026 Inkscape layout rebuilt in code.

Same model and numbers as scripts/fig4_overhaul.py (imported from it). Layout taken from the hand-finished
archive/old_results/figure4_risk.svg (AgRichter2025, Feb 2026): no title, threshold labels set apart on either
side of their lines, legend in a panel under the plot. Type follows the journal style of the other draft figures.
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
from fig4_overhaul import calculate_shocks  # noqa: E402  (sets rcParams on import; reset below)
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
import matplotlib as mpl  # noqa: E402
import classic_style  # noqa: E402

logging.disable(logging.ERROR)
mpl.rcParams.update(mpl.rcParamsDefault)
classic_style.apply()

OUT = ROOT / 'results/drafts'
RED, GAP = '#b2182b', 'crimson'
COLORS = {'3-month supply': '#e08214', 'Total stocks': '#762a83'}


def model():
    """The fig4_overhaul.py model, unchanged: bootstrap exceedance curve and threshold return periods."""
    stats = calculate_shocks()
    config = Config(crop_type='allgrain', root_dir='.')
    kcal_per_tmt = 1e9 * config.get_caloric_content()
    current_prod_kcal = stats['current_trend_prod'] * kcal_per_tmt
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    H_km2, P_up = env['upper_bound_harvest'], env['upper_bound_production']
    M_scale = np.log10(H_km2)
    mags = np.linspace(3, 7.5, 200)
    losses = np.interp(mags, M_scale, P_up)
    rng = np.random.default_rng(42)
    boot = np.zeros((1000, len(mags)))
    for i in range(1000):
        sample = rng.choice(stats['shocks'], size=len(stats['shocks']), replace=True)
        boot[i] = np.exp(-losses / ((np.std(sample) * current_prod_kcal) / (-np.log(0.32))))
    p50, p_lo, p_hi = (np.percentile(boot, q, axis=0) for q in (50, 2.5, 97.5))
    main_scale = (stats['sigma'] * current_prod_kcal) / (-np.log(0.32))
    thresholds = {}
    for label, val in {'3-month supply': (stats['avg_cons'] / 4.0) * kcal_per_tmt,
                       'Total stocks': stats['avg_stocks'] * kcal_per_tmt}.items():
        idx = np.searchsorted(P_up, val)
        thresholds[label] = (M_scale[idx] if idx < len(M_scale) else 7.5, 1.0 / np.exp(-val / main_scale))
    return mags, p50, p_lo, p_hi, thresholds


def rp_text(rp):
    return '>1,000 yr' if rp > 1000 else f'~{rp:.0f} yr'


def main():
    mags, p50, p_lo, p_hi, th = model()
    fig = plt.figure(figsize=(8.6, 8.4))
    ax = fig.add_axes([0.13, 0.27, 0.72, 0.70])
    m_stock = th['Total stocks'][0]
    mask = mags >= m_stock
    ax.fill_between(mags, p50, 1e-4, where=mask, color=GAP, alpha=0.15, lw=0)
    ax.fill_between(mags, p50, 1e-4, where=mask, facecolor='none', edgecolor=GAP, alpha=0.7, hatch='///', lw=0)
    ax.fill_between(mags, p_lo, p_hi, color='#bdbdbd', alpha=0.55, lw=0)
    ax.plot(mags, p50, color=RED, lw=3.2, solid_capstyle='butt')

    for label, (m, rp) in th.items():
        ax.axvline(m, color=COLORS[label], ls='--', lw=2.2)
    # Labels on either side of their lines, as in the Inkscape version
    m3, rp3 = th['3-month supply']
    ax.text(m3 - 0.07, 2.2e-4, f'3-month supply\n(RP {rp_text(rp3)})', color=COLORS['3-month supply'],
            rotation=90, ha='right', va='bottom', fontsize=15, linespacing=1.1)
    ms, rps = th['Total stocks']
    ax.text(ms + 0.08, 0.55, f'Total stocks\n(RP {rp_text(rps)})', color=COLORS['Total stocks'],
            rotation=90, ha='left', va='top', fontsize=15, linespacing=1.1)

    ax.set_yscale('log')
    ax.set_xlim(3, 7.5)
    ax.set_xticks([3, 4, 5, 6, 7])
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel('Magnitude ($M_D$)')
    ax.set_ylabel('Annual exceedance probability')
    ax.grid(True, which='major', color='#d9d9d9', lw=0.7)
    ax.tick_params(right=False)
    ax_rp = ax.twinx()
    ax_rp.set_yscale('log')
    ax_rp.set_ylim(ax.get_ylim())
    ticks = [1, 0.1, 0.01, 0.001, 0.0001]
    ax_rp.set_yticks(ticks)
    ax_rp.set_yticklabels(['1', '10', '100', '1,000', '10,000'])
    ax_rp.minorticks_off()
    ax_rp.set_ylabel('Return period (years)')

    handles = [
        plt.Line2D([0], [0], color=RED, lw=3.2, label='Annual exceedance probability'),
        mpatches.Patch(color='#bdbdbd', alpha=0.55, label='95% confidence interval'),
        plt.Line2D([0], [0], color=COLORS['3-month supply'], ls='--', lw=2.2, label='3-month supply'),
        plt.Line2D([0], [0], color=COLORS['Total stocks'], ls='--', lw=2.2, label='Total stocks'),
        mpatches.Patch(facecolor='#f9d5d9', edgecolor=GAP, hatch='///', lw=0.8, label='Fragility gap'),
    ]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=14,
               frameon=True, edgecolor='#bdbdbd', handlelength=2.6, columnspacing=1.6)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / f'fig4_refined.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / 'fig4_refined.png', {k: (round(float(v[0]), 3), round(float(v[1]))) for k, v in th.items()})


if __name__ == '__main__':
    main()
