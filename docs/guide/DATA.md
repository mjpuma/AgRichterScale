# Data

| Data | Files | Source | Notes |
|---|---|---|---|
| Crop production and harvested area | SPAM 2020 V2r2 (Harvard Dataverse doi:10.7910/DVN/SWPENT, V6.0) `…_P_TA.csv`, `…_H_TA.csv` (not in git; convert with `scripts/data/prepare_spam_v2r2.py`) | IFPRI MapSPAM, 5 arc-minute grid, all technologies | Placement: [Installation](INSTALL.md#spam-2020) |
| World grain production, consumption, ending stocks | `USDAdata/grains_world_usdapsd_*_jul142026.csv`, `usda_psd_1961to2025_*.csv` | USDA FAS Production, Supply and Distribution (PSD) | Refreshed 2026-07-14 with `scripts/data/refresh_usda_data.py`; method in `USDAdata/data_provenance.txt` |
| Event footprints | `ancillary/DisruptionCountry.xls`, `ancillary/DisruptionStateProvince.xls` (one sheet per event) | Michael J. Puma's MATLAB-era event catalogue | Never edited; inventory in [EVENT_FOOTPRINT_AUDIT](../EVENT_FOOTPRINT_AUDIT.md) |
| Footprint corrections | `ancillary/event_footprint_overrides_v1.csv` and the evidence tables for Laki 1783 and El Niño 2015–16 | Places traced to opened sources | Applied by `agrichter/data/events.py`; see [Laki](../LAKI_FOOTPRINT_CHECK.md) and [El Niño](../ENSO2015_FOOTPRINT_CHECK.md) |
| Event metadata | `ancillary/food_disruptions.csv`, `ancillary/event_attributes.csv` | Driver class, years, region | Wording softened in the audit ([SOFTENED_CLAIMS](../SOFTENED_CLAIMS.md)) |
| Country and crop codes | `ancillary/CountryCode_Convert.xls`, `Nutrition_SPAMcrops.xls`, `Foodcodes_SPAMtoFAOSTAT.xls` | MATLAB-era lookup tables | GDAM, FIPS 10-4 and ISO3 codes |
| Caloric content | `agrichter/core/energy.py` (`CALORIC_CONTENT`) | kcal per gram for each grain | |
| Country borders | Natural Earth 1:50m admin-0 | Downloaded by cartopy | Figure 3 and Fig. S1 |
| Historical evidence (audit only) | `ancillary/*_v1.csv`, `historical_event_registry.csv`, `historical_loss_evidence_seed.csv` | Opened FAO, USDA, GIEWS, journal and archival pages | Index: [Audit records](AUDIT.md) |
| FAOSTAT production (audit only) | Local FAOSTAT QCL snapshot (not in git) | FAO FAOSTAT | [FAOSTAT_SCREENING](../FAOSTAT_SCREENING.md) |

## Thresholds

The 1-month supply, 3-month supply and total-stocks thresholds come from the USDA PSD **Allgrain** aggregate:
wheat, corn, rice, barley, oats, rye, millet, sorghum and mixed grain. Each is the mean over 2019–2021, the same
window as SPAM 2020, converted from 1000 metric tons to kcal (1 month = annual consumption / 12, 3 months = / 4).
National thresholds scale the global values by each country's share of SPAM 2020 grain production.

The full history of each data file is in [PROVENANCE.md](../../PROVENANCE.md#data-sources).

## Grain energy

AgRichter reads the [approved FoodNutritionDB v1.0.0 model](https://github.com/mjpuma/FoodNutritionDB/blob/c32d577cd856c8c4a9e51eeec8cfa80cd9aa4b16/reference_metadata/model_energy_factors_fao_v1.json)
from a byte-identical offline snapshot under `agrichter/core/foodnutritiondb/`.
`energy.py` checks its Git blob before loading. An absent, modified or unknown
factor stops the calculation. To upgrade, review the upstream approval and
commodity basis, copy that commit's JSON unchanged, update the pin and blob IDs,
and rerun the audit, tests, figures, tables and explorer exports.

The [source transcription](https://github.com/mjpuma/FoodNutritionDB/blob/c32d577cd856c8c4a9e51eeec8cfa80cd9aa4b16/reference_metadata/fao_fbs_handbook_2001_annex1_cereals.json)
links each item to FAO, *Food Balance Sheets: A Handbook* (Rome, 2001),
[Annex I](https://www.fao.org/4/X9892E/X9892E05.htm), retail weight as purchased.
FAO is the source and copyright holder. [FAO terms](https://www.fao.org/contact-us/terms)
apply to source material. The repository code license does not relicense FAO
materials. No FAO endorsement is implied. Neither the handbook nor the SUA
workbook is included.

Divide kcal per 100 g by 100 for kcal/g. SPAM rice uses the paddy row directly.
USDA PSD rice uses the milled row. The other cereals factor is the unweighted
mean of ten FAOSTAT items in the historical crosswalk, rounded half up
(346.5 to 347). It is a proxy for the group, not a production-weighted average.
SPAM 2020 MILL corresponds to small millet, SMIL in the historical crosswalk.

For USDA PSD Allgrain only, the factor is the SPAM 2020 mass-weighted mean of the
factors on USDA's own basis. USDA reports rice as milled, so SPAM paddy tonnes are
converted to milled tonnes with the [FAO example](https://www.fao.org/4/X9892E/X9892E03.htm)
rate of 0.67 (also used for the mass comparison in Table S2) and valued at FAO's milled-rice
factor, 360 kcal/100 g; the other grains keep their SPAM factors. The blend is 3.4864 kcal/g
on SPAM 2020 V2r2, used without rounding (Michael's choice, 17 Dec 2026). The earlier blend,
SPAM paddy energy divided by the milled-basis mass, was 3.5948 kcal/g; it mixed the two bases,
because FAO's paddy factor (280) implies a milled recovery of 280/360 = 0.78, not 0.67.
The eight masses in `spam2020V2r2_mass_mt.json` (written by `scripts/data/prepare_spam_v2r2.py --write-mass`) are all-row sums of the corresponding
SPAM 2020 V2r2 global P_TA columns in tonnes; `spam2020V2r0_mass_mt.json` keeps the V2r0 sums, rounded to 0.1 tonne. The envelope
calculation separately aligns positive harvested area and production.

Run with AGRICHTER_SPAM_ROOT set. The offline check reads the MATLAB files
and raw SPAM masses. The full check also verifies both upstream blobs and
reconstructs every factor from the source transcription.

```sh
python3 scripts/audit/check_kcal_factors.py
python3 scripts/audit/check_kcal_factors.py --fndb ../FoodNutritionDB
```

Figure S3 and Tables S1, S2 (panel B) and S3 use each country's share
of world grain energy (kcal). Scaled thresholds are hypothetical allocations.
Table S2 panel A retains the independent mass comparison with USDA.

Each bound starts at zero area and zero production. Linear interpolation
includes the fraction of the first cell disrupted, even below its full
area. Zero is excluded from logarithmic plots. The code checks raw bounds
with a relative roundoff tolerance of 1e-10 and rejects larger inversions.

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
