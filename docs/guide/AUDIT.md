# Historical-event audit records

The H-P envelopes are end-member scenarios. A historical event's plotted point is its footprint's 2020
exposure, not evidence of how much was lost at the time. The audit of Nov–Dec 2026 keeps the two apart under
four rules:

- observed losses stay empty until a source-traced, harmonized value exists;
- the event registry is not edited to fit the figures;
- a FAOSTAT row is not an event loss;
- famine or conflict is not by itself a crop loss.

The audit tools are in [`scripts/audit/`](../../scripts/audit/), and the tests in `tests/test_*.py` enforce
these rules.

| Topic | Records |
|---|---|
| Registry and selection | [27-case registry](../../ancillary/historical_event_registry.csv) (23 plotted events and four screening candidates), [selection protocol](../HISTORICAL_EVENT_SELECTION_PROTOCOL.md), [audit overview](../HISTORICAL_EVENT_AUDIT.md), [loss-comparison method](../HISTORICAL_LOSSES_METHOD.md), [evidence inventory](../../ancillary/historical_loss_evidence_seed.csv) |
| Footprints | [Workbook inventory](../EVENT_FOOTPRINT_AUDIT.md), [Laki 1783](../LAKI_FOOTPRINT_CHECK.md), [El Niño 2015–16](../ENSO2015_FOOTPRINT_CHECK.md), [quantity label](../EVENT_QUANTITY_LABEL.md) |
| Sources read | [Source check](../SOURCE_CHECK.md), [primary source pass](../PRIMARY_SOURCE_PASS.md), [softened claims](../SOFTENED_CLAIMS.md), [event classification](../EVENT_CLASSIFICATION.md), [documentary search log](../DOCUMENTARY_SEARCH_LOG.md), [major famine sources](../MAJOR_FAMINE_LOSS_SOURCES.md), [December source chase](../HISTORICAL_SOURCE_CHASE_2026-12.md) |
| Production records | [FAOSTAT screening](../FAOSTAT_SCREENING.md), [snapshot findings](../FAOSTAT_SNAPSHOT_FINDINGS.md), [boundary audit](../FAOSTAT_BOUNDARY_AUDIT.md), [official values only](../FAOSTAT_OFFICIAL_ONLY.md), [screen review](../FAOSTAT_SCREEN_REVIEW.md), [observation links](../FAOSTAT_OBSERVATION_LINKS.md), [archival reconstruction (pre-1961)](../ARCHIVAL_RECONSTRUCTION.md), [FamineWatch crosswalk](../FAMINEWATCH_CROSSWALK.md) |
| Figure redraws | [Redraw gate](../FIGURE_REDRAW_GATE.md), [November 2026 redraw](../FIGURE_REDRAW_2026-11.md), [December 2026 redraw](../FIGURE_REDRAW_2026-12.md) |

The 27-event registry is not a representative sample, and the FAOSTAT production panel is not a catalogue of
independent events.
