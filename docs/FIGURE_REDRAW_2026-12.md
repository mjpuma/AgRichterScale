# Laki 1783 redraw (December 12, 2026)

Figures 1, 2, 3 (country panels), 4 and S5 and Table S2 were redrawn after Laki1783 moved to its source-traced footprint ([LAKI_FOOTPRINT_CHECK.md](LAKI_FOOTPRINT_CHECK.md)). Same SPAM 2020 V2r0 files; observed losses not filled.

## What changed

`ancillary/event_footprint_overrides_v1.csv` replaces the Laki workbook sheet inside `EventsProcessor`: Iceland, Egypt, eight Chalisa states of India, and the North China Plain (Hebei, Shandong, Henan, Beijing, Tianjin). The workbooks are not edited. `EventsProcessor(config, use_footprint_overrides=False)` still gives the workbook footprint.

Of 92 event-crop points (`results/redraw_2026-12/event_points_laki_traced.csv`), only the four Laki rows differ from `results/redraw_2026-11/event_points_july_merge.csv`:

| Crop | Magnitude, workbook → traced | 2020 production, workbook → traced (kcal) |
|---|---|---|
| All grain | 6.361 → 5.792 | 4.089e15 → 1.080e15 |
| Wheat | 5.962 → 5.507 | 1.392e15 → 5.320e14 |
| Maize | 5.729 → 5.180 | 1.205e15 → 2.970e14 |
| Rice | 5.678 → 5.102 | 1.061e15 → 2.363e14 |

## All-grain exposure against the thresholds (100 / 50 / 25 percent loss)

| Event | × 3-month buffer | × Total Stocks |
|---|---|---|
| Drought18761878 | 2.140 / 1.070 / 0.535 | 1.799 / 0.899 / 0.450 |
| ChineseFamine1960 | 0.931 / 0.465 / 0.233 | 0.782 / 0.391 / 0.196 |
| ENSO2015_2016 | 0.710 / 0.355 / 0.177 | 0.597 / 0.298 / 0.149 |
| Laki1783 (traced) | 0.460 / 0.230 / 0.115 | 0.387 / 0.193 / 0.097 |
| Laki1783 (workbook, SI sensitivity only) | 1.740 / 0.870 / 0.435 | 1.463 / 0.731 / 0.366 |

Drought18761878 is now the only footprint above the 3-month buffer or Total Stocks. Laki is 1.38× the 1-month line at full intensity.

## Checks

- Table S2 is identical to the committed version: all crops and countries pass 5/5 invariants; events inside the band are 23/23, 16/16, 21/21, 20/20.
- Tests: 389 passed, 2 failed (`tests/unit/test_envelope_builder_integration.py`, failing on main too).
- The Egypt and Australia country envelopes log a lower-above-upper error on 27.2 and 17.4 percent of points before clipping, then report PASS. Unchanged by this redraw; not investigated here.
- Iceland has no SPAM grain cells and SPAM has no Delhi unit, so both add zero.
- Figure 3's combined image is unchanged; the China, India, France and Germany panels move because Laki's point moved. `fig4_risk_probability.py` was not run.

## Caption text (replaces the November caption's first sentence)

> Event points are SPAM 2020 harvested area and production of the selected crops inside the places listed for each event in `ancillary/DisruptionCountry.xls` and `ancillary/DisruptionStateProvince.xls`, except Laki 1783, whose footprint is limited to the places where a source ties a 1783–84 shortfall to the eruption (`ancillary/event_footprint_overrides_v1.csv`).
