# South Africa and SPAM 2020 releases

The [version history](https://dataverse.harvard.edu/api/datasets/:persistentId/versions?persistentId=doi:10.7910/DVN/SWPENT) shows V1r0 in April 2024, V2r0 in June 2025 and V2r2 in May 2026. I used the [CGIAR distribution](https://cgiar-climate-data-hub.github.io/catalog/spam2020/) for release 2. I could not verify the guestbook-restricted release notes or identify the precise provincial inputs used by IFPRI.

All 859 Mpumalanga and 414 Limpopo maize cells with harvested area report 51.7 kg/ha in V2r2. All 179 Northern Cape wheat cells report 37.6 kg/ha. Small differences from aggregate tonnes divided by hectares are consistent with rounding. A common assigned value or lower bound is plausible. The [country model](https://github.com/michielvandijk/mapspamc/tree/50fad9414dada455d1097d091b1a2c9dec0056cb) documents potential yield in allocation but does not establish the rule used for realized yields in this global run. Maize 51.7 differs from 1% of the mapped national average (45.4 kg/ha).

Compare ../south_africa/provinces.csv and [official tables 8 and 11](https://nda.gov.za/images/Branches/Economica%20Development%20Trade%20and%20Marketing/Statistc%20and%20%20Economic%20Analysis/statistical-information/abstract-2024.pdf). Commercial series differ in coverage. Use as diagnostic only.

Global results use each release's own positive area and production cells, eight grains, fixed calorie factors and stock of 2,912,424,843,201,581 kcal. South Africa uses V2r0 cell identifiers and boundaries for both. W10 divides output on the most productive 10% of harvested area by output on the least productive 10%, interpolating at the boundaries.

Run in an empty scratch directory with the two local repositories named in check.py and Python with pandas, numpy and rasterio. Copy check.py and hashes.txt there first.

```bash
for layer in production harvested_area yield; do
  curl -fL "https://digital-atlas.s3.amazonaws.com/cdh/data/mapspam2020-v2r2/cog/spam2020-${layer}-all.tif" -o "$layer.tif"
done
LC_ALL=C shasum -a 256 -c hashes.txt && python3 check.py
```
