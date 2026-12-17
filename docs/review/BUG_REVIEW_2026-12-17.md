# Code review for silent bugs, 2026-12-17

Requested by Michael after PR 31. Scope: the path from SPAM 2020 V2r2 and the USDA PSD files to every
manuscript number, figure, table and the web explorer, with attention to errors that tests miss (the
Kansas/Arkansas match passed every envelope test).

## How it was checked

1. Full rebuild (`scripts/manuscript/make_all.sh`) on SPAM 2020 V2r2 from the published archives (MD5 checked)
   at main c17dc96: every committed CSV, PNG and .tex in results/ was reproduced byte for byte (only PDF and
   SVG metadata differed), and `scripts/web/export_web_data.py` reproduced site/data/agrichter.json exactly.
   478 tests passed, 5 skipped.
2. A separate numpy script, written for this review and sharing no code with the package, recomputed from
   the raw CSVs: world all-grain production 9.9123e15 kcal and area 7.293e6 km2, the all-grain factor
   3.4864 kcal/g, the buffers (1 month 7.92e14, 3 months 2.37e15, stocks 2.82e15 kcal = 28.5% of production)
   and every envelope crossing at f = 1, 0.5, 0.25 (stocks: 5.940 / 6.610; 3 months: 5.839, 6.246, 6.770
   upper). All agree with results/figureS5_numbers.csv and the Fig. 4 log.
3. The ISO3 to FIPS table was compared with the FIPS0/ADM0_NAME pairs in SPAM V2r2, and SPAM V2r2 was
   screened for negative, missing and implausible values.

## Findings, ranked by effect on published results

| # | Finding | Effect on published numbers | Action |
|---|---------|-----------------------------|--------|
| 1 | SPAM V2r2 has implausible cell yields: 685 cells (639 in Brazil) above 25 t/ha all-grain, maize up to 85 t/ha, sorghum 113 t/ha. They sit at the start of the upper envelope. | First estimate (removing whole cells above 25 t/ha, area included) gave x1.32 at M_D 3; that overstated it. Capping each crop's yield at its record field yield (Fig. S8, scripts/manuscript/figS8_yield_cap.py) lowers the upper bound by 7% at M_D 2, 2.6% at M_D 3, 1.2% at M_D 4 and < 0.3% from M_D 5; a stricter 99.9th-percentile cap by 21% at M_D 3, 5% at M_D 4, 1% at M_D 5. Buffer crossings move < 0.002 M_D; event points < 0.4%. | Main figures unchanged (Michael, 2026-12-17); SI sensitivity Fig. S8 added. |
| 2 | Rice energy basis: SPAM paddy at 2.80 kcal/g vs USDA milled at 3.60 kcal/g with 0.67 milling (2.41 per g paddy). | SPAM all-grain kcal about 3% above a strict milled basis; rice-only envelope about 16% high relative to the rice buffers. | Not changed (Michael kept FAO's paddy factor); documented in agrichter/core/energy.py. |
| 3 | Fig. 1 crossing lines use the first envelope step at or above the buffer, not interpolation. | At most about 0.007 M_D (5.24 vs 5.235). Invisible. | Documented in fig1_event_timeline.py. |
| 4 | Fig. 4 and the explorer divide shortfalls by each year's USDA trend but buffers and exposure by SPAM 2020 world kcal. | The two denominators differ by about 2%. Not visible on the log axis. | Documented in fig4_envelope.py and export_web_data.py. |
| 5 | Silent-failure paths: (a) equal row counts of the SPAM P and H tables were taken as proof of alignment, and a failed alignment only logged an error; (b) step0 skipped a crop whose event calculation failed, writing a CSV without its rows; (c) Config fell back to the legacy T1-T4 thresholds when USDA could not be read (e.g. run outside the repository root), which Fig. S3 would draw without complaint. | None today (all three paths are inactive on the current data), but each could produce a wrong figure with no error. | Fixed: each now stops the run (static thresholds stay available with AGRICHTER_ALLOW_STATIC_THRESHOLDS=1). Tests in tests/unit/test_review_guards.py. |
| 6 | SPAM spells Fukushima "Hukusima" (Kunrei-shiki), so the Laki `traced_any_cause` sensitivity dropped it. | Sensitivity table only (not plotted); +0.001 in the 3-month ratio. | Fixed with an alias; test added. |
| 7 | ISO3 'CSK' (Czechoslovakia) was mapped to FIPS 'LO' (Slovakia only). | None: CSK has no GDAM code, so no event reaches it. | Entry removed; test added. |

Known and already documented, rechecked: Delhi has no SPAM unit (Laki override; see
ancillary/event_coverage_scenarios.csv), Iceland has no grain cells, Liechtenstein and the Holy See have no
FIPS code. The independent event check (88/88) passes.

## Comments

Docstrings were added to the functions that had none, and scripts/manuscript/review_figures.py (the PNAS
review figures) was annotated step by step. An AST comparison confirmed these edits change no code.
