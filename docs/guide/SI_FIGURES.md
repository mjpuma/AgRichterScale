# Supplementary figure and coverage audit

Use the scripts in scripts/manuscript, run from the repository root. The
working manuscript uses the following outputs. The date suffixes on Overleaf
images identify revisions of files, not years of data.

| Figure | Script | Inputs and current rendering |
|---|---|---|
| S1 | figS1_global_maps.py | SPAM 2020 v2.0 all technologies. All eight grains, wheat, maize and paddy rice by row. Tonnes and hectares per cell. Each column shares a log colour scale. |
| S2 | figS2_comparative.py | SPAM 2020 national upper bounds as percentages, with the world reference. Use the semilogx file. |
| S3 | figS3_country_panels.py | SPAM 2020 country envelopes and country portions of the historical footprints. Use the Egypt and Australia individual plots. The figure3 prefix survives from the earlier six-country main figure. |
| S4 | figS4_tail_sensitivity.py | USDA PSD world Allgrain production series, 2019–21 consumption and stocks. No SPAM layer. |
| S5 | figS5_fractional_loss.py | SPAM 2020 bounds, step0 event points and USDA thresholds at three loss fractions. |
| S6 | figS6_productive_land.py | SPAM 2020 grain cells ranked by energy per hectare at the two stock crossings. |

S1 previously summed all crop columns in cells selected for the plotted grain.
It also removed high values for display. The new map sums only the selected
columns and keeps all eligible cells. Check figureS1_totals.csv against Table S2
after accounting for paddy mass. This display issue did not affect event sums.
The main figures and S1–S6 now use journal_style. S6 already used it.

## Geographic coverage

Run step0 with logging as shown in scripts/audit/event_grid_coverage.py,
then run that script and scripts/audit/event_coverage_sensitivity.py.
The first report checks the warnings from all four baskets against the raw
production and area layers before coordinate intersection and crop filtering.
Repeated warnings within one event and crop are counted once per place.
An absent row means no separately identified value. A numerical zero in the
raw totals for an absent row is an empty sum. No positive raw production
was recovered by matching the flagged names. The check does not detect
misassigned cells or establish zero farming in places absent from the files.

For all grains, 19 event–place pairs across six events involve 15 locations.
Iceland has 2,061.9 ha of barley but no production layer entry. Malta and
Massachusetts have zero recorded grain. The other 12 lack separate rows.
For rice alone Dire Dawa has 1.3 ha but zero production. Crop-specific
warnings often reflect no recorded crop in an otherwise mapped region.

The local SPAM 2010 v2r0 cross-check sums TI and TR for the eight grain
columns by country and subdivision. Delhi had 119,243.6 t, the Australian
Capital Territory 302.9 t and Malta 16,214.4 t. Iceland and the five US
states recorded zero in that release too. The 2020 FAOSTAT entries for
Malta report zero for the available grain items. Do not splice vintages
into the primary exposure grid.

## Sensitivity inputs

The CSV ancillary/event_coverage_scenarios.csv supplies partial scenarios.
Keep global thresholds fixed, add the listed quantities once per affected
event and apply the same FoodNutritionDB factors as the main calculation.
The changes in results/event_coverage_sensitivity.csv are relative to event
exposure. Blank estimates indicate no proxy tested. The final column gives
the maize-equivalent tonnes required for a 1% increase in each event.

- [FAOSTAT QCL](https://www.fao.org/faostat/en/#data/QCL), 2026-11-19 local snapshot, Iceland barley, 2020. Both area and production come from QCL for this scenario.
- [Delhi Economic Survey](https://delhiplanning.delhi.gov.in/sites/default/files/Planning/7._agriculture_rd.pdf), Statement 7.2, 2020–21. Five cereals with reported output, including bajra (pearl millet).
- [USDA Census of Agriculture](https://data.nass.usda.gov/Publications/AgCensus/2022/Full_Report/Volume_1%2C_Chapter_2_US_State_Level/st99_2_025_025.pdf), Table 25, 2022, corn for grain only. Convert with 56 lb/bushel and 0.40468564224 ha/acre.
- Australian Capital Territory, SPAM 2010 v2r0 wheat and other cereals, irrigated plus rainfed.

No positive proxy was applied to Malta, Singapore, Andorra, Isle of Man,
Liechtenstein, Monaco or San Marino. Added production may already be
allocated elsewhere in SPAM. These mixed-year scenarios are neither
a complete estimate nor an upper bound. They do not revise historical
attribution or observed losses.
