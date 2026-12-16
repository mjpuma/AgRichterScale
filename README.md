<p align="center"><img src="assets/AgRichter_scale_banner.webp" width="720" alt="AgRichter Scale logo with magnitude arc, seismograph waveform and agricultural symbols"></p>

# AgRichter Project (2025)

## Overview

The AgRichter project introduces a new scale for quantifying global agricultural production disruptions, analogous to the Richter scale for earthquakes. This repository contains the Python codebase for calculating AgRichter magnitudes, generating H-P (Harvest-Production) envelopes, and producing the figures for the associated publication.

The core analysis relies on:
-   **SPAM 2020 (V2r0)** global agricultural data (Production and Harvest Area).
-   **Historical Event Data** (e.g., Dust Bowl, Great Famine) mapped to grid cells.
-   **H-P Envelope Framework** to define upper and lower bounds of production loss for a given disrupted area.

## Interactive explorer

**[AgRichter Scale explorer](https://mjpuma.github.io/AgRichterScale/)**: enter a disrupted area or pick a historical event to see its magnitude, the envelope of production it could remove, and which global grain buffers that exceeds. The page lives in [`site/`](site/README.md); its data come from [`scripts/web/export_web_data.py`](scripts/web/export_web_data.py).

## Interpreting Potential and Historical Losses

The H–P envelopes are **end-member potential-loss scenarios**, not estimates that all production was actually destroyed during historical events. The historical-event overlays use SPAM 2020 agricultural exposure in designated affected regions and should not be interpreted as observed historical losses without event-specific evidence. We are assembling a separate, source-traceable record of historical harvest and production outcomes—including incomplete and noncomparable records—to assess the plausibility of these scenarios without conflating exposure with realized losses.

See [historical-event audit](docs/HISTORICAL_EVENT_AUDIT.md), [historical-loss comparison protocol](docs/HISTORICAL_LOSSES_METHOD.md), and [initial evidence inventory](ancillary/historical_loss_evidence_seed.csv).

## Systematic historical loss inventory

The event registry now preserves **all 23 legacy cases** and separately identifies **four additional screening candidates**: the Soviet famine of 1932–33, the war in Ukraine (from 2022), the Sudan conflict (from 2023), and conflict-related disruptions in South Sudan. The first evidence records for the modern cases come from FAO and FAO/WFP crop assessments. A registered event is **not** evidence of an observed crop-production shortfall, and none of the new records is yet a harmonized quantitative comparison with an H–P envelope.

To avoid cherry-picking, selection does not depend on whether the reported crop change is large, negative, or even quantifiable; the protocol requires documenting positive changes, missing data, causal ambiguity, and overlapping events. The current additions are illustrative candidates, **not a completed global conflict census**. See the [selection protocol](docs/HISTORICAL_EVENT_SELECTION_PROTOCOL.md), [27-case registry](ancillary/historical_event_registry.csv), [historical evidence inventory](ancillary/historical_loss_evidence_seed.csv), and [registry validation script](scripts/audit/validate_historical_registry.py).

### Systematic production screening (in development)

The [v1.0 selection protocol](docs/HISTORICAL_EVENT_SELECTION_PROTOCOL.md) separates the complete 1961-onward production observation frame, documentary event screening and archival reconstructions. The [FAOSTAT screening pipeline](docs/FAOSTAT_SCREENING.md) implements prospective trend-based anomaly flags and preserves missing, zero and positive outcomes. A local QCL snapshot has been audited and screened through 2024 ([findings](docs/FAOSTAT_SNAPSHOT_FINDINGS.md)). Territorial code successions are recorded in the [boundary audit](docs/FAOSTAT_BOUNDARY_AUDIT.md). An [official-only rerun](docs/FAOSTAT_OFFICIAL_ONLY.md) keeps flag A and sets aside estimated, imputed, and external values. The [screen review](docs/FAOSTAT_SCREEN_REVIEW.md) compares trend and median baselines and separates small denominators. A [documentary search log](docs/DOCUMENTARY_SEARCH_LOG.md) records a disposition for all 27 registry cases. [Observation links](docs/FAOSTAT_OBSERVATION_LINKS.md) name the reporting area in force, or an explicit no-row. The [archival reconstruction](docs/ARCHIVAL_RECONSTRUCTION.md) records pre-1961 figures separately from that panel. A [FamineWatch crosswalk](docs/FAMINEWATCH_CROSSWALK.md) checks the famine chronology against the same 27 cases. The [footprint inventory](docs/EVENT_FOOTPRINT_AUDIT.md) lists the workbook places behind the current event points. The parser now keeps every workbook country and binds each subdivision to the GDAM code on its state-sheet row. Figures 1–4 were not redrawn. A [source check](docs/SOURCE_CHECK.md) re-reads the unverified crop sentences and does not treat them as event losses. The [figure redraw gate](docs/FIGURE_REDRAW_GATE.md) lists the six conditions that had to hold before Figures 1–4 were redrawn. The [redraw note](docs/FIGURE_REDRAW_2026-11.md) gives the caption and the points that moved; the old images are kept with a `_pre_fix` suffix. [Event classification](docs/EVENT_CLASSIFICATION.md) records citation status, footprint uncertainty flags, the rule that separates crop-disruption evidence from famine and conflict, and the ENSO 2015–16 overlap. A [primary source pass](docs/PRIMARY_SOURCE_PASS.md) opened FAO, USDA, and journal pages for 11 of the 12 events that had no opened source; none is adopted as an event loss. [Softened claims](docs/SOFTENED_CLAIMS.md) lists the compilation percents and crop-failure statements that are not stated as fact, with wording for the paper. The [quantity label](docs/EVENT_QUANTITY_LABEL.md) names the plotted event numbers as 2020 exposure under a complete-disruption counterfactual. The 27-event registry is not a representative sample, and the production panel must not be treated as a catalog of independent events.

## Repository Architecture

Where each piece of code and data came from is recorded in [PROVENANCE.md](PROVENANCE.md). In short, the
method and the event catalogue come from Michael J. Puma's original MATLAB AgRichter code. The `agrichter/`
package is its Python port with SPAM 2020 (Oct 2025 – Feb 2026), corrected in July 2026. The December 2026
figures and the historical-event audit were added in Nov–Dec 2026.

1.  **`agrichter/` (core library)**: the reusable scientific logic. Change it only when a calculation must
    change, never to adjust one figure.
    -   `core/`: configuration (crop selection, paths, thresholds), constants (crop columns, kcal/g, disruption ranges), unit conversions.
    -   `data/`: loaders for SPAM 2020 grids, USDA PSD, and the historical-event footprint workbooks, and the mapping from event places to grid cells.
    -   `analysis/`: the H-P envelope (`HPEnvelopeCalculatorV2`, built on `envelope_builder` and checked by `ConvergenceValidator`) and the event calculation (`EventCalculator`).
    -   `visualization/`: plotting helpers and the journal style shared by the December figures.
    -   `workflow.py`: steps shared by several manuscript scripts (event loading, global envelope, USDA shocks).

2.  **`scripts/`**: standalone scripts that call the library.
    -   `scripts/manuscript/`: one script per manuscript figure or table, and `make_all.sh` to rebuild them all.
    -   `scripts/audit/`: the Nov–Dec 2026 historical-event audit tools.
    -   `scripts/data/`: the USDA data refresh.

## Repository Structure

-   **`agrichter/`**: the Python package (see above).
-   **`scripts/`**: figure, table, audit and data scripts. See [scripts/README.md](scripts/README.md) for the map from each script to its output and its Overleaf file.
-   **`results/`**: generated figures and tables, the event points (`historical_events_computed.csv`), and the audit outputs. `results/cache/` is not tracked.
    -   `results/individual_plots/`: per-country envelope panels (Fig. S3).
    -   `*_pre_fix.*` files and `results/redraw_2026-11/`: the figures and points before the November 2026 parser fix, kept as a record.
-   **`USDAdata/`**: USDA PSD world grain data (refreshed 2026-07-14).
-   **`ancillary/`**: event footprint workbooks, footprint overrides, event metadata, code tables, and the audit's evidence tables.
-   **`docs/`**: audit notes and protocols. `docs/history/` holds the port's design specs and July 2026 copies of the SI and outline. `docs/RETIRED_SCRIPTS.md` lists every removed script.
-   **`tests/`**: unit, integration and audit tests. They cover unit conversions, ISO3→FIPS mappings, event-sheet parsing, envelope invariants, and the rule that observed losses stay empty.
-   **`archive/`**: obsolete data, legacy scripts and old outputs (ignored by git).

### Threshold conventions

All consumption-based thresholds (1-month supply, 3-month supply, total stocks) are derived from the USDA PSD **Allgrain** aggregate (wheat, corn, rice, barley, oats, rye, millet, sorghum, mixed grain), averaged over 2019–2021 to align with SPAM 2020, and converted from 1000 MT to kcal via crop caloric content. The same basket is used consistently in Figures 2–4, S2, S4–S5, and Table S1. National thresholds scale the global values by each country's share of global SPAM 2020 grain production.

## Figure Generation

Every figure and table in the manuscript and SI is made by one script in `scripts/manuscript/`.

```bash
pip install -r requirements.txt
bash scripts/manuscript/make_all.sh
```

SPAM 2020 V2r0 must be in the repository root, or set `AGRICHTER_SPAM_ROOT` to its folder. The outputs go to
`results/`. [scripts/README.md](scripts/README.md) lists each script, its output and the Overleaf file it
becomes. A single figure can be rebuilt on its own, for example `python3 scripts/manuscript/fig4_envelope.py`,
once `step0_event_points.py` has written the event points.

| Figure | Script |
|---|---|
| Fig. 1, event timeline (M_D against year of onset) | `scripts/manuscript/fig1_event_timeline.py` |
| Fig. 2, global H-P envelopes with events and supply thresholds | `scripts/manuscript/fig2_hp_envelopes.py` |
| Fig. 3, location leverage (envelope-width map and eight national envelopes) | `scripts/manuscript/fig3_location_leverage.py` |
| Fig. 4, envelope and buffers as shares of world grain, with the observed record | `scripts/manuscript/fig4_envelope.py` |
| Figs. S1–S5, Tables S1–S3 | `scripts/manuscript/figS*.py`, `tableS*.py` |

## Documentation

[PROVENANCE.md](PROVENANCE.md) gives the origin of every module, script and data file. The audit notes are
in `docs/`, as linked above. The code in `agrichter/` is the source of truth. Each module and script opens
with a docstring that says what it does and where it came from.

## License

[Insert License Information Here]

## FoodNutritionDB energy reporting

The [FoodNutritionDB reporter](https://github.com/mjpuma/FoodNutritionDB/blob/fe397b5b00f0402e2688efc5798130115d51447d/docs/model-energy-reporting.md#agrichterscale) can annotate the raw FAOSTAT wheat and maize production context. From this repository, with FoodNutritionDB checked out alongside it:

```sh
python ../FoodNutritionDB/scripts/report_model_energy.py agrichter \
  ancillary/faostat_event_link_rows_v1.csv agrichter_energy.csv
```

These are national production equivalents, not event losses. Existing historical tables already expressed in kcal are unchanged.

See [Research Model Connections](https://mjpuma.github.io/model-connections.html) for the cross-project map.
