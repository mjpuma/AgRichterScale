# Provenance

This file records where the AgRichter code and data come from, who wrote what and when, and which
scripts make each figure and table in the manuscript. It was written in the code cleanup of 2026-12-15
from the git history of this repository. That history covers the October 2025 Python port, the January
to July 2026 work and the November to December 2026 audit (PRs 1 to 22). The cleanup also drew on
Michael's local `AgRichter2025` clone, which is the same repository.

## Stages of the work

Each file below is labelled with the stage that wrote it and the stages that later changed it.

| Label | Stage | Dates | Who and how |
|---|---|---|---|
| **MATLAB original** | The original AgRichter implementation | before 2025 | Michael J. Puma's earlier MATLAB version of this work. It defined the magnitude M_D = log10(disrupted harvested area, km2), the H-P envelope (cells ranked by yield, cumulated from the highest and from the lowest), the event footprint workbooks and the ancillary tables. The MATLAB code (for example `AgRichter_Events.m`, which computed the event footprints) is not in this repository. The Python code reproduces it: several functions are marked "MATLAB-exact", and the port's design notes are in `docs/history/kiro-specs/`. |
| **Python port** | Port to Python with SPAM 2020 | Oct 2025 – Feb 2026 | Michael J. Puma, with AI coding assistants (the Kiro specs in `docs/history/kiro-specs/` record the port's requirements and design). It moved from SPAM 2010 to SPAM 2020 V2r0, added the USDA PSD thresholds and built the first publication figures. Commits 37e8573 (2025-10-08) to 2a41ee8 (2026-02-10). |
| **July 2026 fixes** | Pre-submission bug fixes | 2026-07-14 | Michael J. Puma, made in his local `AgRichter2025` clone (commits 883561b, e383700, 7644974, 746af03 and b3d28bd). Fixes: ISO3 to FIPS country mapping and swapped FIPS codes, USDA unit conversion, the 2019–2021 threshold window, per-crop kcal, float64 conservation, the parser dropping each event sheet's first row, and the all-grain basket. Also added the Table S2 invariant checks and the tail-sensitivity figure, and moved 36 orphaned modules to `archive/`. |
| **Nov–Dec 2026 audit** | Historical-event audit and new figures | 2026-11-22 – 2026-12-15 | Michael J. Puma with Claude (Anthropic) sessions; commits carry `Co-Authored-By: Claude` lines. Covers FAOSTAT screening, the event registry, source checks, footprint corrections (every workbook country kept, Laki 1783 and El Niño 2015–16 on source-traced footprints) and the December Figures 1–4 and Table S3 (PRs 1–22). No observed loss was entered, and `ancillary/historical_event_registry.csv` was not edited after it was created. |
| **Dec 2026 cleanup** | This reorganisation | 2026-12-15 | Claude, for Michael. It moved the final figure scripts into `scripts/manuscript/` and the audit tools into `scripts/audit/`, moved shared functions into `agrichter/workflow.py`, retired superseded scripts (`docs/RETIRED_SCRIPTS.md`) and added comments. No calculation changed, and every manuscript figure and table was rebuilt and compared with the version made before the cleanup. |

## Data sources

| Data | Files | Source | Stage |
|---|---|---|---|
| Gridded crop production and harvested area | `spam2020V2r0_global_production/…_P_TA.csv`, `spam2020V2r0_global_harvested_area/…_H_TA.csv` (not in git; download separately, or set `AGRICHTER_SPAM_ROOT`) | IFPRI MapSPAM, SPAM 2020 V2r0, 5 arc-minute grid, all technologies (`_TA`) | Python port (the MATLAB original used SPAM 2010) |
| Event footprints | `ancillary/DisruptionCountry.xls`, `ancillary/DisruptionStateProvince.xls` (one sheet per event: countries and states) | Michael J. Puma's event catalogue from the MATLAB original | MATLAB original. The audit documented them (`docs/EVENT_FOOTPRINT_AUDIT.md`) and did not edit them. |
| Footprint corrections | `ancillary/event_footprint_overrides_v1.csv`, `ancillary/laki_footprint_evidence_v1.csv`, `ancillary/enso2015_footprint_evidence_v1.csv` | Places traced to opened sources (see `docs/LAKI_FOOTPRINT_CHECK.md`, `docs/ENSO2015_FOOTPRINT_CHECK.md`); applied in `agrichter/data/events.py` | Nov–Dec 2026 audit |
| Event metadata | `ancillary/food_disruptions.csv`, `ancillary/event_attributes.csv` | Driver class, years and region of each event | Python port. Wording softened in the audit (`docs/SOFTENED_CLAIMS.md`). |
| Country and crop tables | `ancillary/CountryCode_Convert.xls` (GDAM, FIPS and ISO3 codes), `ancillary/Nutrition_SPAMcrops.xls`, `ancillary/Foodcodes_SPAMtoFAOSTAT.xls` | Lookup tables from the MATLAB original | MATLAB original. FIPS rows corrected in the July 2026 fixes. |
| Caloric content | `agrichter/core/constants.py` (`CALORIC_CONTENT`, kcal/g per grain) | Set when the port recreated the MATLAB analysis; no source is recorded in the code | Python port |
| Grain supply, consumption and stocks | `USDAdata/grains_world_usdapsd_*_jul142026.csv`, `USDAdata/usda_psd_1961to2025_*.csv` | USDA FAS Production, Supply and Distribution (PSD) database, refreshed 2026-07-14 by `scripts/data/refresh_usda_data.py` (see `USDAdata/data_provenance.txt`) | Python port, refreshed in the July 2026 fixes |
| Country borders for maps | Natural Earth 1:50m admin-0 countries | Downloaded by cartopy on first use. Used by Fig. 3 and Fig. S1. | Python port (S1), Nov–Dec 2026 audit (Fig. 3) |
| FAOSTAT production panel (audit only) | Local FAOSTAT QCL snapshot (not in git) | FAO FAOSTAT; see `docs/FAOSTAT_SCREENING.md` | Nov–Dec 2026 audit |
| Historical evidence (audit only) | `ancillary/*_v1.csv`, `ancillary/historical_event_registry.csv`, `ancillary/historical_loss_evidence_seed.csv` | Opened FAO, USDA, GIEWS, journal and archival pages, recorded row by row | Nov–Dec 2026 audit |

Unused files from the MATLAB original are kept for the record: `ancillary/Cereal_supply_and_demand_data_jun889.xls`,
`ancillary/LossTablesWheatAll.xlsx` and `ancillary/gdam_v2_country.txt`. No code reads them.

## Which script makes each manuscript output

Run all of them with `bash scripts/manuscript/make_all.sh`. Outputs go to `results/`.

| Manuscript item | Overleaf file | Script (`scripts/manuscript/`) | Output in `results/` |
|---|---|---|---|
| (input to Figs 1, 2, 4, S5, Table S2) | – | `step0_event_points.py` | `historical_events_computed.csv` |
| Figure 1, event timeline | `figures/figure1_event_timeline_2026-12b.png` | `fig1_event_timeline.py` | `figure1_event_timeline.png` |
| Figure 2, global H-P envelopes | `figures/figure2_hp_envelopes_2026-12.png` | `fig2_hp_envelopes.py` | `figure2_hp_envelopes.png` / `.pdf` |
| (input to Fig 3, Table S3) | – | `country_envelope_metrics.py` | `country_envelope_metrics.csv` |
| Figure 3, location leverage | `figures/figure3_location_leverage_2026-12c.png` | `fig3_location_leverage.py` | `figure3_location_leverage.png` / `.svg` / `.pdf` |
| Figure 4, share of world grain | `figures/figure4_envelope_2026-12.png` | `fig4_envelope.py` | `figure4_envelope.png` / `.pdf` |
| Fig. S1, global maps | `figures/figureS1_global_maps.png` | `figS1_global_maps.py` | `figureS1_global_maps.png` |
| Fig. S2, national fingerprints | `figures/figureS2_comparative_envelopes_semilogx.png` | `figS2_comparative.py` | `figureS2_comparative_envelopes_semilogx.png` |
| Fig. S3, Egypt and Australia envelopes | `individual_plots/figure3_egypt_individual_2026-11.png`, `…australia_individual_2026-12.png` | `figS3_country_panels.py` | `individual_plots/figure3_<country>_individual.png` |
| Fig. S4, tail sensitivity | `figures/figureS4_tail_sensitivity.png` | `figS4_tail_sensitivity.py` | `figureS4_tail_sensitivity.png` |
| Fig. S5, loss-fraction sensitivity (fixed $M_D$ since Dec 2026) | `figures/figureS5_fractional_loss_sensitivity_2026-12.png` | `figS5_fractional_loss.py` | `figureS5_fractional_loss_sensitivity.png` |
| Fig. S6, land behind the bounds | `figures/figureS6_productive_land_2026-12.png` | `figS6_productive_land.py` | `figureS6_productive_land.png` |
| Table S1, national thresholds | typed into the SI | `tableS1_thresholds.py` (also `figS3_country_panels.py` writes `country_stocks_verification_table.csv`) | `tableS1_supplementary.tex` |
| Table S2, verification | typed into the SI | `tableS2_verification.py` (exits non-zero if an invariant fails) | `tableS2_verification.tex` / `.csv` |
| Table S3, location leverage | `tableS3_country_leverage.tex` | `tableS3_country_leverage.py` | `tableS3_country_leverage.tex` / `.csv` |

Overleaf file names carry a date suffix because Overleaf keeps each version. The repository writes one
undated file per output and rewrites it on every run.

## Per-file provenance

"Written" is the stage that created the file. "Changed by" lists the stages whose commits changed it
later. Each Python file's opening docstring gives the same information in more detail.

### `agrichter/` package

| File | Written | Changed by | What it does |
|---|---|---|---|
| `core/config.py` | Python port | July fixes, audit | Crop selection, file paths, caloric content, USDA-based thresholds |
| `core/constants.py` | Python port (area ranges marked "MATLAB exact") | – | SPAM crop indices, kcal/g, disruption-area ranges, event labels |
| `core/spam_validator.py`, `core/utils.py` | Python port | – | SPAM data checks, unit helpers |
| `data/grid_manager.py` | Python port | July fixes | Loads SPAM 2020 and sums production and area on the grid |
| `data/spatial_mapper.py` | Python port | July fixes | Maps workbook country and state codes (GDAM) to SPAM FIPS and ADM1 |
| `data/events.py` | Python port | audit | Parses the event workbooks and applies the footprint overrides |
| `data/usda.py` | Python port | July fixes | USDA PSD loader and threshold calculator |
| `data/usda_wide.py` | July fixes | – | Reads the wide USDA world-grain CSVs |
| `analysis/envelope_builder.py` | Python port (MATLAB algorithm) | July fixes | Builds the discrete upper and lower H-P envelope and checks its invariants |
| `analysis/envelope_v2.py` | Python port | July fixes | `HPEnvelopeCalculatorV2`, the envelope used by all figures |
| `analysis/convergence_validator.py`, `analysis/envelope_diagnostics.py` | Python port | – | Runtime invariant checks and diagnostics |
| `analysis/event_calculator.py` | Python port (MATLAB algorithm) | July fixes, audit | Area, production and M_D for each event footprint |
| `analysis/event_quantity.py` | audit | – | Labels event numbers as 2020 exposure at loss fraction 1 |
| `visualization/agrichter_scale.py`, `visualization/hp_envelope.py` | Python port | July fixes, audit | Original Figure 1 and 2 plotters; their driver-class styles are reused by the December figures |
| `visualization/global_map_generator.py`, `visualization/coordinate_mapper.py` | Python port | – | Fig. S1 maps |
| `visualization/journal_style.py` | audit | cleanup (moved from `scripts/drafts/classic_style.py`) | Journal style for Figs 1–4 |
| `workflow.py` | cleanup (functions from the Python port) | – | `load_real_events`, `calculate_envelope`, `calculate_shocks`, moved out of the retired figure scripts |

### `scripts/manuscript/`

| File | Written | Changed by | Was |
|---|---|---|---|
| `step0_event_points.py` | Python port | July fixes, audit, cleanup | Computation half of `scripts/fig1_agrichter_scale.py` |
| `fig1_event_timeline.py` | audit | cleanup | `scripts/drafts/fig1_option_timeline.py` |
| `fig2_hp_envelopes.py` | audit | cleanup | `scripts/drafts/fig2_refined.py` (the `--mode=numbers` variant) |
| `country_envelope_metrics.py` | audit | cleanup | `scripts/drafts/country_envelope_metrics.py` |
| `fig3_location_leverage.py` | audit | cleanup | `scripts/drafts/fig3_refined.py` |
| `fig4_envelope.py` | audit | cleanup | `scripts/drafts/fig4_options.py` and `fig4_envelope.py` (on branch `drafts/figure-1-and-3-options` only) |
| `figS1_global_maps.py` | Python port | cleanup | `scripts/figS1_global_maps.py` |
| `figS2_comparative.py` | Python port | July fixes, cleanup | `scripts/figS2_comparative.py` |
| `figS3_country_panels.py` | Python port | audit, cleanup | `scripts/fig3_country_envelopes.py` (the old six-country Figure 3; its per-country panels are now Fig. S3) |
| `figS4_tail_sensitivity.py` | July fixes | cleanup | `scripts/figS4_tail_sensitivity.py` |
| `figS5_fractional_loss.py` | July fixes | audit, cleanup | `scripts/figS5_fractional_loss.py` |
| `figS6_productive_land.py` | Dec 2026 math recheck | – | – |
| `tableS1_thresholds.py` | Python port | July fixes, cleanup | `scripts/tableS1_thresholds.py` |
| `tableS2_verification.py` | July fixes | cleanup | `scripts/tableS2_verification.py` |
| `tableS3_country_leverage.py` | audit | cleanup | `scripts/drafts/tableS3_country_leverage.py` |

### `scripts/audit/` (Nov–Dec 2026 audit; none of these change the figures)

`screen_faostat_disruptions.py`, `inspect_faostat_snapshot.py`, `link_faostat_observations.py`,
`validate_historical_registry.py`, `build_archival_reconstruction.py`, `audit_event_footprints.py`,
`audit_event_classification.py` and `compare_event_points.py` were all written in the audit. So were
`laki_footprint_sensitivity.py` and `enso_footprint_sensitivity.py`, whose CSVs Figure 1 reads for the
open "catalogue footprint" markers. Each one's documentation is in `docs/`, as linked from the README.

### `scripts/data/`

`refresh_usda_data.py` was written in the Python port and fixed in July 2026. It rebuilds `USDAdata/` from
the USDA PSD download.

### `tests/`

The unit tests under `tests/unit/` and `tests/integration/` date from the Python port and the July fixes.
The `tests/test_*.py` files at the top level date from the Nov–Dec 2026 audit. They check the registry, the
evidence tables, the softened claims and the footprint corrections, and they keep observed losses empty.

## History kept for reference

- `docs/history/kiro-specs/`: requirements and design notes for the Python port (Oct 2025).
- `docs/history/Supplementary_Information_2026-07.tex` and `docs/history/PAPER_OUTLINE_2026-07.md`:
  July 2026 copies. The manuscript now lives in Overleaf, and these copies are out of date.
- `docs/RETIRED_SCRIPTS.md`: every script removed in the cleanup and the commit that restores it.
- `archive/` (not tracked by git): Michael's local archive of older outputs and modules.

## Dec 2026 math recheck

- $M_D$ is fixed by the footprint's harvested area; the loss fraction is a separate severity (Fig. S5, explorer). Before, partial loss lowered $M_D$ by log10 f.
- kcal factors (second Dec 2026 batch): no conversion table is typed into the code. `agrichter/core/kcal_factors.py` reads them from FoodNutritionDB (https://github.com/mjpuma/FoodNutritionDB), vendored in `ancillary/foodnutritiondb/` at the commit in `pin.json` (c32d577) and checked by SHA-256 on load; `scripts/data/fetch_foodnutritiondb.py` refreshes the pin. FoodNutritionDB traces each factor to FAO, *Food Balance Sheets: A Handbook* (2001), Annex I, the same FAO table as the MATLAB original's `ancillary/Nutrition_SPAMcrops.xls`; all eight SPAM cereal values match it (wheat 334, paddy rice 280, maize 356, barley 332, pearl and small millet 340, sorghum 343, other cereals 347 kcal/100 g, the last being the unweighted mean of the ten FAOSTAT items in SPAM's other-cereals group, 346.5). SPAM rice is paddy and takes the paddy factor directly; USDA PSD rice is milled (360). The all-grain factor for USDA PSD masses, 3.4864 kcal/g, is derived (SPAM 2020 mass-weighted mean of the USDA-basis factors, paddy milled at FAO's 0.67) and stored in `ancillary/derived/allgrain_kcal_factor.json`. `scripts/audit/check_kcal_factors.py` checks all of this. (The first Dec 2026 batch had typed in USDA FoodData Central values; Michael chose the FAO basis so that AgRichter matches the MATLAB original and refers to FoodNutritionDB.)
- Pearl millet (SPAM `PMIL_A`) is now in the all-grain basket; the port had mapped SPAM 2010's PMIL/SMIL to `MILL_A` (small millet) only.
- Fig. 4 and the explorer divide by SPAM 2020 world production (one denominator).
- The Laki and El Niño audit scripts read the thresholds from `Config` instead of typed-in values.
