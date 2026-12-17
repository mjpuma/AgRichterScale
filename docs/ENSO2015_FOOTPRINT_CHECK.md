# El Niño 2015–16 footprint check (December 2026)

> **Update, 16 December 2026.** The tables below were computed with the earlier kcal factors (paddy rice at a milled-rice energy, no pearl millet). With the current factors (FAO basis read from FoodNutritionDB; SI Section 5, `PROVENANCE.md`), the values are in `results/laki_footprint_sensitivity.csv` and `results/enso2015_footprint_sensitivity.csv`: Laki traced 0.44× the 3-month buffer (catalogue 1.63×, 52% of it China); El Niño traced 0.23× at M 5.62 (catalogue 0.64× at M 5.92, the US states 51% of it). The footprints and the conclusions are unchanged.


The plotted ENSO2015_2016 point used the workbook footprint in `ancillary/DisruptionCountry.xls` and `ancillary/DisruptionStateProvince.xls`. That footprint has 25 countries: Southeast Asia, the Guianas and Central America's south, with the United States, Brazil, India and Australia listed by state. Its all-grain exposure was M 5.92, 0.71× the 3-month buffer. The workbook names no source for these places. Michael questioned the point (December 15, 2026) because 2015–16 had no large global grain impact. The workbook and the registry are not edited.

Place-by-place evidence is in [`ancillary/enso2015_footprint_evidence_v1.csv`](../ancillary/enso2015_footprint_evidence_v1.csv).

## What the sources say

- **United States (11 northern and Corn Belt states):** contradicted. The 2016 US corn crop was a record at 15.1 billion bushels, up 11% from 2015 (USDA NASS, 12 Jan 2017). These states are 46% of the workbook all-grain kcal.
- **Southern Africa:** the largest documented loss, and missing from the workbook. In 2016, South Africa's commercial maize was 25% below 2015, Swaziland's maize was 64% below 2015, Zimbabwe had extensive crop failure, and Malawi had a 1.07 Mt maize deficit (SADC Regional Situation Update 1, May 2016). Southern Africa as a whole had maize down 28.5% and cereals down 13.2% (FAO CPFS, September 2016).
- **Central America and Haiti:** dry weather "related to El Niño" significantly reduced the first-season 2015 output in Guatemala, Honduras, El Salvador, Nicaragua and Haiti (FAO CPFS, December 2015, p. 5). None of these countries is in the workbook.
- **Ethiopia:** meher losses reached up to 75% in eastern and central areas after El Niño-related rains failed (FEWS NET, December 2015). National cereals fell 14.1% (CPFS, December 2015). Ethiopia is not in the workbook.
- **Viet Nam and Indonesia:** the 2016 main season was about 2% lower, tied to El Niño (CPFS, September 2016, pp. 19–20).
- **Thailand and the Philippines:** 2015 output fell in a drought, but the source does not name El Niño (CPFS, December 2015, p. 8).
- **Australia, the Brazilian north, and Kerala and Tamil Nadu in India:** contradicted or unsupported.

## What it does to the plotted point

All-grain values are from `results/enso2015_footprint_sensitivity.csv` (`scripts/audit/enso_footprint_sensitivity.py`, SPAM 2020 V2r0). The workbook row reproduces the plotted point exactly.

| Footprint | Harvested area (Mha) | Magnitude | × 3-month buffer |
|---|---|---|---|
| Workbook (previously plotted) | 82.2 | 5.92 | 0.71 |
| Workbook without the US states | 60.4 | 5.78 | 0.38 |
| **Shortfall attributed to El Niño (traced_enso, now plotted)** | 41.2 | 5.61 | 0.27 |
| traced_enso without Viet Nam and Indonesia | 18.5 | 5.27 | 0.08 |
| Shortfall from any cause (adds Thailand and the Philippines) | 60.3 | 5.78 | 0.37 |

In the traced footprint, whole countries and the seven Ethiopian regions are counted in full, as for every event, so the point remains exposure and not loss. Viet Nam and Indonesia lost about 2%, yet they make up most of the traced kcal.

## Applied

On December 15, 2026, Michael chose to re-trace the footprint, as was done for Laki. `ancillary/event_footprint_overrides_v1.csv` now carries the traced_enso rows, so `EventsProcessor` plots ENSO2015_2016 on them. The workbook footprint is kept as an SI sensitivity row. Solomon, East Timor and Laos stay separate registry events. Because East Timor and Laos are no longer inside the ENSO footprint, the overlap caveat in EVENT_CLASSIFICATION.md no longer applies to the plotted point.

Still open: Lesotho, Mozambique, Botswana, Namibia and Madagascar are named in regional appeals, but no country figure has been opened for them.
