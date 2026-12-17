# South Africa • SPAM 2020 V2r0 grain envelope audit

_Added to GitHub 2026-12-17 from the PNAS review copy (audit/south_africa/, written with ChatGPT). Fig. 3 now draws the official-shares envelope from this audit in the South Africa inset (9.9x beside the published 103x); see scripts/manuscript/fig3_location_leverage.py and ancillary/south_africa_official_provincial_production_v1.csv. The yield-cap check (Fig. S8 caps) leaves South Africa at 103x (record cap) or 97x (99.9th percentile cap)._

The published-input calculation gives 103.22. This ratio is highly sensitive to the provincial allocation of maize. It should not be presented as an independently measured contrast in farming conditions.

## Reproduction

From AgRichterScale at 67bbe2d, with the Python environment used for the paper, run

```sh
python3 ../AgRichter-review/audit/south_africa/diagnose.py . ../AgriRichterScale "$(mktemp -d)"
```

The second argument is the SPAM data directory. The last argument is an output folder. The script reads the original SPAM P, H and Y all-technology, irrigated and rainfed layers for FIPS0 SF. It joins production and harvested area on grid_code and checks coordinates and provinces. The layers identify the period as avg(2019-2021). The calculation uses tonnes divided by harvested hectares. The separately released yield layer is rounded. FoodNutritionDB factors come from results/kcal_factor_check.csv.

The manuscript interpolation yields 103.22. Direct cumulative sums with fractional last cells yield 103.23. Both retain positive-production and positive-area cells. Excluding zero-output cells removes 9.3 hectares. The retained area is 3,636,200 ha. Each tenth represents 363,620 ha. The least and most productive tenths account for 0.2905% and 29.9835% of national grain energy. The area-weighted Gini is 0.511.

## What drives the result

Mpumalanga accounts for 94.52% of the lowest tenth by grain area. Maize makes up 95.77% of that tenth by area. The provincial maize total implies only 0.052 tonnes per hectare, in both rainfed and irrigated cells. The separate SPAM yield layer gives 0.1 at its reported precision. Northern Cape at the other extreme has 18.94 tonnes per hectare, including 41.32 on irrigated land. Wheat has the opposite anomaly in Northern Cape. The spatial inputs warrant investigation even if the national totals look reasonable. This analysis cannot identify the upstream mechanism.

## External check and sensitivity

[South African Department of Agriculture, Abstract of Agricultural Statistics 2024](https://nda.gov.za/images/Branches/Economica%20Development%20Trade%20and%20Marketing/Statistc%20and%20%20Economic%20Analysis/statistical-information/abstract-2024.pdf#page=18), Crop Estimates Committee, Tables 8 and 11. Commercial maize (excluding hybrid seed) for 2018/19, 2019/20 and 2020/21, and commercial wheat for 2019, 2020 and 2021. Compare [SAGL 2019/20](https://sagl.co.za/wp-content/uploads/MC-2019-2020-pg-3-6.pdf#page=3) for independent reporting of commercial maize yields. The commercial series differs in coverage from SPAM. Province names and year alignment alone do not establish full comparability.

For each tested crop multiply production in every cell by the ratio of its province's official production share to its SPAM share. Normalize using the sum of the reported provincial figures rather than the rounded national total. This preserves the national crop total, the mapped harvested areas and the relative production distribution within each province. Recompute aggregate caloric yields and rank cells again. The three-season weights use mean production before normalization. About one third of national maize tonnage would need to change provinces. These are substantial hypothetical changes, not corrected values or uncertainty intervals.

The maize test gives 10.86, with 10.88–10.98 using individual seasons. Wheat alone gives 159.05, and both crops give 9.86. With both, the lower tenth rises to 2.17% of grain energy and the upper falls to 21.36%. Dropping Mpumalanga changes the national domain and gives 21.53. Removing cells with under 100 grain hectares gives 102.85. Changing the fraction to 5%, 15% and 20% gives 136.08, 81.03 and 51.44.

## Files

- diagnostic.png compares maize shares and area-fraction sensitivity.
- provinces.csv gives SPAM maize hectares, tonnes, production/area and area-weighted Y, official averages and decile contributions.
- maize_by_system.csv shows all, irrigated and rainfed maize separately. output_yield is hectares times reported Y, in tonnes.
- deciles.csv gives contributions by crop on the all-grain ranking.
- sensitivity.csv gives the exact directly summed ratios. Each exclusion or single-crop test ranks the retained area afresh.
