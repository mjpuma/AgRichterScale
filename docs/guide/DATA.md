# Data

| Data | Files | Source | Notes |
|---|---|---|---|
| Crop production and harvested area | SPAM 2020 V2r0 `…_P_TA.csv`, `…_H_TA.csv` (not in git) | IFPRI MapSPAM, 5 arc-minute grid, all technologies | Placement: [Installation](INSTALL.md#spam-2020) |
| World grain production, consumption, ending stocks | `USDAdata/grains_world_usdapsd_*_jul142026.csv`, `usda_psd_1961to2025_*.csv` | USDA FAS Production, Supply and Distribution (PSD) | Refreshed 2026-07-14 with `scripts/data/refresh_usda_data.py`; method in `USDAdata/data_provenance.txt` |
| Event footprints | `ancillary/DisruptionCountry.xls`, `ancillary/DisruptionStateProvince.xls` (one sheet per event) | Michael J. Puma's MATLAB-era event catalogue | Never edited; inventory in [EVENT_FOOTPRINT_AUDIT](../EVENT_FOOTPRINT_AUDIT.md) |
| Footprint corrections | `ancillary/event_footprint_overrides_v1.csv` and the evidence tables for Laki 1783 and El Niño 2015–16 | Places traced to opened sources | Applied by `agrichter/data/events.py`; see [Laki](../LAKI_FOOTPRINT_CHECK.md) and [El Niño](../ENSO2015_FOOTPRINT_CHECK.md) |
| Event metadata | `ancillary/food_disruptions.csv`, `ancillary/event_attributes.csv` | Driver class, years, region | Wording softened in the audit ([SOFTENED_CLAIMS](../SOFTENED_CLAIMS.md)) |
| Country and crop codes | `ancillary/CountryCode_Convert.xls`, `Nutrition_SPAMcrops.xls`, `Foodcodes_SPAMtoFAOSTAT.xls` | MATLAB-era lookup tables | GDAM, FIPS 10-4 and ISO3 codes |
| Caloric content | `agrichter/core/constants.py` (`CALORIC_CONTENT`) | kcal per gram for each grain | |
| Country borders | Natural Earth 1:50m admin-0 | Downloaded by cartopy | Figure 3 and Fig. S1 |
| Historical evidence (audit only) | `ancillary/*_v1.csv`, `historical_event_registry.csv`, `historical_loss_evidence_seed.csv` | Opened FAO, USDA, GIEWS, journal and archival pages | Index: [Audit records](AUDIT.md) |
| FAOSTAT production (audit only) | Local FAOSTAT QCL snapshot (not in git) | FAO FAOSTAT | [FAOSTAT_SCREENING](../FAOSTAT_SCREENING.md) |

## Thresholds

The 1-month supply, 3-month supply and total-stocks thresholds come from the USDA PSD **Allgrain** aggregate:
wheat, corn, rice, barley, oats, rye, millet, sorghum and mixed grain. Each is the mean over 2019–2021, the same
window as SPAM 2020, converted from 1000 metric tons to kcal (1 month = annual consumption / 12, 3 months = / 4).
National thresholds scale the global values by each country's share of SPAM 2020 grain production.

The full history of each data file is in [PROVENANCE.md](../../PROVENANCE.md#data-sources).

## FoodNutritionDB energy reporting

The [FoodNutritionDB reporter](https://github.com/mjpuma/FoodNutritionDB/blob/fe397b5b00f0402e2688efc5798130115d51447d/docs/model-energy-reporting.md#agrichterscale)
can annotate the raw FAOSTAT wheat and maize production context. Run it from this repository, with
FoodNutritionDB checked out alongside:

```sh
python ../FoodNutritionDB/scripts/report_model_energy.py agrichter \
  ancillary/faostat_event_link_rows_v1.csv agrichter_energy.csv
```

These are national production equivalents, not event losses. See
[Research Model Connections](https://mjpuma.github.io/model-connections.html) for the cross-project map.
