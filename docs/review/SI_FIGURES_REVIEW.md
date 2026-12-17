# Supplementary figure and coverage audit

Use scripts/manuscript from AgRichterScale revision 67bbe2d for unchanged panels. For Figures 1, 2, 4, S4, S5 and S7 use audit/review_figures.py in this review project. Its header gives the command and required environment. The
working manuscript uses the following outputs. The date suffixes on Overleaf
images identify revisions of files, not years of data.

| Figure | Script | Inputs and current rendering |
|---|---|---|
| S1 | figS1_global_maps.py | SPAM 2020 v2.0 all technologies. All eight grains, wheat, maize and paddy rice by row. Tonnes and hectares per cell. Each column shares a log colour scale. |
| S2 | figS2_comparative.py | SPAM 2020 national upper bounds as percentages, with the world reference. Use the semilogx file. |
| S3 | figS3_country_panels.py | SPAM 2020 country envelopes and country portions of the historical footprints. Use the Egypt and Australia individual plots. The figure3 prefix survives from the earlier six-country main figure. |
| S4 | review_figures.py | Observed annual shortfalls against linear, quadratic and log-linear trends. Each fit uses 1960–2025. |
| S5 | review_figures.py | SPAM 2020 bounds, 22 grain cases excluding PotatoFamine and USDA thresholds at three loss fractions. |
| S6 | figS6_productive_land.py | SPAM 2020 grain cells ranked by energy per hectare at the two stock crossings. |
| S7 | review_figures.py | SPAM POTA_A tonnes and harvested hectares. Match on grid code. Use the original European list and Ireland alone. |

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

The archived coverage audit counts 19 all-grain pairs in six cases. Removing the potato example leaves 18 pairs in five cases and the same 15 places. Liechtenstein also occurs in the Year Without a Summer.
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

## Additional seven places

The earlier parser and FIPS corrections (883561b and 746af03) addressed
dropped rows and wrong-country matches. The current warnings were checked
against the raw layers after those fixes. None of these seven had recoverable
2020 grain production under a corrected identifier. Six lack standalone rows.
Malta is present. The active traced footprints supersede the original workbook
for Laki and ENSO, so their obsolete country lists are excluded.

See ancillary/event_coverage_extra.csv for source URLs. The script preserves
the first eight-place sensitivity and writes a separate event_coverage_stress.csv.
Its seven_only_pct measures the additional contribution of these seven and
combined_pct includes the earlier eight. Both are percentages of baseline
event kcal, with world buffers fixed.

- San Marino, 2020 Table 85. Divide 6,545 quintals of soft wheat and 5,303
  quintals of barley by ten to obtain tonnes. No inference for unreported crops.
- Malta, FAOSTAT QCL 2020. The available grain production entries report zero,
  consistent with SPAM. Monaco's national communication section 2.13 reports
  no agriculture. Treat zero as an assumption for Monaco.
- For a deliberately high single-harvest scenario use 10 tonnes of grain maize
  per hectare and the pinned maize factor. This is a sensitivity parameter.
  Do not interpret these hypothetical tonnes as measured production.
- Isle of Man, 6,889 acres of cereals at end-2019 times 0.40468564224 ha/acre.
- Liechtenstein, 24,600 ares of cereals in 2020 divided by 100.
- Andorra, 19,557,809 square metres of utilised agricultural land in 2020
  divided by 10,000. Includes pasture.
- Singapore, 1% food-farm allocation times [728 square kilometres in 2020](https://data.gov.sg/datasets/d_d5472d7368d6547892138f779872bbff/view)
  times 100 ha per square kilometre. Includes non-grain uses.

The combined exercise is a stress test, not an upper bound. Mixed years,
partial baskets and possible allocation to nearby cells preclude a definitive
correction. No land scenario enters the primary grid, magnitude or figures.
