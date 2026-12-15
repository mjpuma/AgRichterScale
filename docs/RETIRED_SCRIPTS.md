# Retired scripts and outputs (code cleanup, 2026-12-15)

These scripts no longer make anything in the manuscript, so the cleanup removed them from the working tree.
Git keeps them all. To look at one or run it again, check it out from the commit given:

```bash
git show 530e093:scripts/fig4_overhaul.py > /tmp/fig4_overhaul.py        # read it
git checkout 530e093 -- scripts/fig4_overhaul.py                          # restore it
```

`530e093` is the main branch just before the cleanup (PR 22). The Figure 4 option scripts never reached
main and are on branch `drafts/figure-1-and-3-options` (commit `37034d5`).

## Superseded figure scripts (Python port, Jan–Feb 2026, some fixed in July 2026)

| Script | Made | Why retired | Restore from |
|---|---|---|---|
| `scripts/fig1_agrichter_scale.py` | The original Figure 1 (AgRichter scale, four crop panels), and `results/historical_events_computed.csv` | The event timeline replaced Figure 1 on 2026-12-14. The CSV export is now `scripts/manuscript/step0_event_points.py`, which writes an identical file. | `530e093` |
| `scripts/fig2_hp_envelopes.py` | The original Figure 2 | Replaced by `scripts/manuscript/fig2_hp_envelopes.py`. Its `load_real_events` and `calculate_envelope` are now in `agrichter/workflow.py`. | `530e093` |
| `scripts/fig4_overhaul.py` | The "Fragility Gap" Figure 4 (`results/fig4_components/`) | The share-of-world-grain Figure 4 replaced it on 2026-12-15. Its `calculate_shocks` is now in `agrichter/workflow.py`. | `530e093` |
| `scripts/fig4_risk_probability.py` | Exceedance-probability Figure 4 (`figure4_risk_probability_*.png`) | Superseded by `fig4_overhaul.py` in Feb 2026. The audit found it drew images 577,747 pixels tall. | `530e093` |
| `scripts/verify_fig4_logic.py` | `results/fig4_verification_standalone.png` | Checked the retired Figure 4 model | `530e093` |
| `scripts/figS2_overhaul.py` | `results/supplement_components/` (national fingerprint gallery) | Not in the SI. Fig. S2 is `figS2_comparative.py`. | `530e093` |
| `scripts/figS3_envelope_bounds.py` | `results/figureS3_comparative_envelopes.*` | Not in the SI. Fig. S3 is now the Egypt and Australia panels. | `530e093` |
| `scripts/figS3_methodology_validation.py` | `results/figureS3_methodology_validation.png` | Not in the SI. The tail model is covered by Fig. S4. | `530e093` |

## Draft and option scripts (Nov–Dec 2026 audit)

The figure drafts that Michael adopted moved to `scripts/manuscript/` (see `PROVENANCE.md`). The options he
did not choose were retired:

| Script | Made | Restore from |
|---|---|---|
| `scripts/drafts/fig3_combined.py`, `fig3_option_a_width_map.py`, `fig3_option_b_breach_scatter.py` | Figure 3 options (width map, breach scatter, combined) | `530e093` |
| `scripts/drafts/fig4_refined.py`, `fig4_v2.py` | Figure 4 rebuilt in the Feb 2026 Inkscape layout, and a review draft | `530e093` |
| `scripts/drafts/fig4_ladder.py`, `fig4_options.py` | Figure 4 concept and options A, B and C. The data step of `fig4_options.py` is now in `scripts/manuscript/fig4_envelope.py`. | `37034d5` (branch `drafts/figure-1-and-3-options`) |
| `scripts/drafts/fig2_refined.py` modes `inset` and `slim` | Figure 2 variants with a zoom inset | `530e093` |
| `results/drafts/CAPTIONS_DRAFT.md` | Draft captions, now superseded by the captions in Overleaf | `530e093` |

## Removed outputs

The cleanup also removed the images these scripts made and the `results/drafts/` folder: the old
`figure1_agrichter_scale.*`, `figure4_risk_probability_*`, `fig4_components/figure4_*_v4.png`,
`fig4_verification_standalone.png`, `figureS3_*`, `supplement_components/` and every draft image.
The `*_pre_fix.*` images and `results/redraw_2026-11/` stay, because the November redraw note and its tests
refer to them. They show the figures before the parser fix.

## Other files moved

| From | To |
|---|---|
| `scripts/<audit tool>.py` (10 files) | `scripts/audit/` |
| `scripts/refresh_usda_data.py` | `scripts/data/` |
| `scripts/drafts/classic_style.py` | `agrichter/visualization/journal_style.py` |
| `.kiro/specs/` | `docs/history/kiro-specs/` |
| `Supplementary_Information.tex`, `PAPER_OUTLINE.md` (July 2026 copies) | `docs/history/…_2026-07.*` |
| `AgRichter2025.code-workspace`, `.matplotlib_cache/`, `scripts/drafts/__pycache__/` | removed (editor and cache files) |
