# V2r2 provincial yield screen

Run the V2r2 rebuild in ../v2r2/README.md. All area, production, yield and geography layers are V2r2. The paper column uses the rebuilt 136-country table. The screen uses exact deciles. The manuscript uses the sampled envelope.

groups.csv lists each country, first-level administrative unit and grain with harvested area. uniform.csv is the subset with identical published all-system yield (kg/ha) across at least two positive-area cells. Tests use exact raster values before display rounding. Uniformity can reflect statistical resolution or defaults. It does not establish input error.

countries.csv compares the original V2r2 W10 and Gini with scenarios. W10 is the highest-output tenth divided by the lowest-output tenth of harvested area ranked by grain kcal/ha, with interpolation at boundaries. Each scenario assigns flagged crop areas the national crop yield and scales remaining crop production proportionally to preserve each country's totals by crop. Where no other production exists, the national yield applies throughout. All scenarios recompute rankings. These are hypothetical sensitivities. They cannot recover actual yields.

- uniform includes all qualifying groups. all_low restricts them to below 100 kg/ha.
- wide requires 10,000 ha. large additionally requires 10 cells. low applies the 100 kg/ha threshold to large. extreme also includes large yields above 15,000 kg/ha.
- Each scenario column counts province–crop pairs. Suffix pct gives national grain area share in percent, W10 and gini give scenario metrics, change gives relative W10 change in percent. The separate drop test removes the flagged crop area and output, retaining other crops, and reports W10 without preserving totals.
