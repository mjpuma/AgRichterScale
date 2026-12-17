# AgRichter scripts

The scripts are in three folders. Each script's opening docstring says what it does, what it reads and
writes, and where it came from. `PROVENANCE.md` at the repository root has the whole history.

| Folder | What is in it |
|---|---|
| `manuscript/` | One script per figure or table in the manuscript and SI, plus `make_all.sh` |
| `audit/` | Tools from the Nov–Dec 2026 historical-event audit (FAOSTAT screening, registry, footprints). None of them changes a figure. |
| `data/` | `refresh_usda_data.py`, which rebuilds `USDAdata/` from the USDA PSD download; `fetch_foodnutritiondb.py`, which vendors the pinned FoodNutritionDB calorie-factor files into `ancillary/foodnutritiondb/` |

Scripts that were superseded are listed in `docs/RETIRED_SCRIPTS.md`, with the commit that restores each one.

## Rebuilding the manuscript figures and tables

```bash
pip install -r requirements.txt
export AGRICHTER_SPAM_ROOT=/path/to/folder/with/spam2020V2r0_global_production   # if SPAM is not in the repo root
bash scripts/manuscript/make_all.sh
```

Every script finds the repository root by itself, so it can be run from any folder:
`python3 scripts/manuscript/fig4_envelope.py`. Outputs go to `results/`, and each script's log goes to
`logs/manuscript/`. Figures 2 and 3 cache their envelopes in `results/cache/` (not tracked). Pass
`--recompute` to rebuild those caches.

| Order | Script | Makes | Overleaf file |
|---|---|---|---|
| 0 | `step0_event_points.py` | `historical_events_computed.csv`: event area, production and M_D per crop (2020 exposure at loss fraction 1) | – |
| 1 | `fig1_event_timeline.py` | `figure1_event_timeline.png` | `figures/figure1_event_timeline_2026-12b.png` |
| 2 | `fig2_hp_envelopes.py` | `figure2_hp_envelopes.png` / `.pdf` | `figures/figure2_hp_envelopes_2026-12.png` |
| 3 | `country_envelope_metrics.py` | `country_envelope_metrics.csv` (input to Fig 3 and Table S3) | – |
| 4 | `fig3_location_leverage.py` | `figure3_location_leverage.png` / `.svg` / `.pdf` | `figures/figure3_location_leverage_2026-12c.png` |
| 5 | `fig4_envelope.py` | `figure4_envelope.png` / `.pdf` | `figures/figure4_envelope_2026-12.png` |
| 6 | `figS1_global_maps.py` | `figureS1_global_maps.png` | `figures/figureS1_global_maps.png` |
| 7 | `figS2_comparative.py` | `figureS2_comparative_envelopes_semilogx.png` | `figures/figureS2_comparative_envelopes_semilogx.png` |
| 8 | `figS3_country_panels.py` | `individual_plots/figure3_<country>_individual.png` (Egypt and Australia are Fig. S3) and `country_stocks_verification_table.csv` | `individual_plots/figure3_egypt_individual_2026-11.png`, `…australia_individual_2026-12.png` |
| 9 | `figS4_tail_sensitivity.py` | `figureS4_tail_sensitivity.png` | `figures/figureS4_tail_sensitivity.png` |
| 10 | `figS5_fractional_loss.py` | `figureS5_fractional_loss_sensitivity.png` | `figures/figureS5_fractional_loss_sensitivity_2026-12.png` |
| 11 | `figS6_productive_land.py` | `figureS6_productive_land.png` | `figures/figureS6_productive_land_2026-12.png` |
| 11 | `tableS1_thresholds.py` | `tableS1_supplementary.tex` | values typed into SI Table S1 |
| 12 | `tableS2_verification.py` | `tableS2_verification.tex` / `.csv` (exits non-zero if an envelope invariant fails) | values typed into SI Table S2 |
| 13 | `tableS3_country_leverage.py` | `tableS3_country_leverage.tex` / `.csv` | `tableS3_country_leverage.tex` |

Overleaf keeps a dated copy of each figure (`_2026-12b` and so on). The repository writes one undated file
per output, so copy the new PNG to Overleaf under a new dated name when a figure changes.

Figure 1 also reads `results/laki_footprint_sensitivity.csv` and `results/enso2015_footprint_sensitivity.csv`.
These are committed outputs of `scripts/audit/laki_footprint_sensitivity.py` and
`scripts/audit/enso_footprint_sensitivity.py`, and Figure 1 uses them for the open "catalogue footprint" markers.

## Data the scripts need

- SPAM 2020 V2r0 production and harvested-area CSVs (not in git, about 290 MB each).
- `USDAdata/` (USDA PSD world grain production, consumption and ending stocks, refreshed 2026-07-14).
- `ancillary/foodnutritiondb/`: the calorie factors, vendored from FoodNutritionDB at the commit in `pin.json` (FAO Food Balance Sheets Handbook 2001, Annex I), and `ancillary/derived/allgrain_kcal_factor.json`, the all-grain factor derived from them by `audit/check_kcal_factors.py --write`. No factor is typed into the code.
- `ancillary/`: the event footprint workbooks, the footprint overrides, the event metadata and the code tables.
- Natural Earth borders, which cartopy downloads on first use (Fig. 3 and Fig. S1).

## Audit tools (`audit/`)

| Script | Writes | Documented in |
|---|---|---|
| `screen_faostat_disruptions.py`, `inspect_faostat_snapshot.py` | `results/faostat_screening_v1*/`, `results/faostat_snapshot_audit.json` | `docs/FAOSTAT_SCREENING.md` |
| `link_faostat_observations.py` | `ancillary/faostat_event_links_v1.csv`, `…_rows_v1.csv` | `docs/FAOSTAT_OBSERVATION_LINKS.md` |
| `validate_historical_registry.py` | nothing (checks the registry) | `README.md` |
| `build_archival_reconstruction.py` | `ancillary/archival_reconstruction*_v1.csv` | `docs/ARCHIVAL_RECONSTRUCTION.md` |
| `audit_event_footprints.py` | `ancillary/event_footprints_v1.csv` | `docs/EVENT_FOOTPRINT_AUDIT.md` |
| `audit_event_classification.py` | `ancillary/event_citations_v1.csv` and three more tables | `docs/EVENT_CLASSIFICATION.md` |
| `compare_event_points.py` | `results/redraw_2026-11/*.csv` | `docs/FIGURE_REDRAW_2026-11.md` |
| `check_kcal_factors.py` | `results/kcal_factor_check.csv`; with `--write`, `ancillary/derived/allgrain_kcal_factor.json` | `PROVENANCE.md` (Dec 2026 math recheck) |
| `laki_footprint_sensitivity.py` | `results/laki_footprint_sensitivity*.csv` | `docs/LAKI_FOOTPRINT_CHECK.md` |
| `enso_footprint_sensitivity.py` | `results/enso2015_footprint_sensitivity.csv` | `docs/ENSO2015_FOOTPRINT_CHECK.md` |

The scientific rules hold throughout. Observed losses stay empty, the registry is not edited, a FAOSTAT row
is not an event loss, and famine or conflict is not a crop loss.
