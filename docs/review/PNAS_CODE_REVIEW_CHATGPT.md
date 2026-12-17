# PNAS review audit · SPAM 2020 V2r2

Audit snapshot of the review draft. M and S are line numbers in AgRichter_first_pass.tex and Supplementary_Information_first_pass.tex. The proposed patch and plot are separate from the paper. No active draft, manuscript ZIP or upstream code was changed.

## Resolve before using the current submission package

1. **Figure 2D, Dust Bowl rice.** agrichter/data/spatial_mapper.py lines 898–930 searches for substrings when a crop has no exact state match. In the rice subset Kansas matches Arkansas. The eight listed states have positive rice only in Texas. Arkansas adds 530,971 ha. Replace 5,885.81 km², magnitude 3.770 and 1.3625 × 10¹³ kcal with 576.10 km², 2.760 and 1.6006 × 10¹² kcal. The candidate state-match.patch permits exact names, bilingual first components and explicit City or Province suffixes. In a scratch run only this record changed among 92. All 88 non-potato event–crop results then matched the independent calculation to relative tolerance 10⁻⁶, including zero cases. The four legacy potato-footprint grain rows are excluded by design. The corrected point still passes containment. A wrong footprint can pass every envelope invariant. Add test_strict.py, incorporate the fix in the archived build, regenerate Figure 2, event CSV, coverage diagnostics, tables and source package, then repeat the full suite. The preview uses the same envelope arrays and corrected event CSV.
2. **M119, wheat versus maize.** At magnitude 5 the lowest 100,000 km² yield 1.8001 × 10¹³ kcal for wheat and 1.8558 × 10¹³ for maize. The highest yield 2.7323 × 10¹⁴ and 5.2479 × 10¹⁴ respectively. Both endpoints are higher for maize. The greater absolute width is correct. The low-end comparison in the draft is reversed.
3. **M229, S128–156, S310.** State that the analysis requires positive area AND positive production for each grain basket. In the combined calculation the filter excludes 50.039 km² with zero output and 7.526 billion kcal with zero area. The share of excluded area is 0.00069%. Distinguish the full mapped area from the 7,293,379 km² used for the envelope. If retaining positive area with zero output, revisit the low end, especially for individual countries. Potato analysis uses positive area only.
4. **Release validation.** On the V2r2 scratch build, 452 tests passed, 24 skipped and one failed. tests/unit/test_foodnutritiondb.py expects 3.594788864 kcal/g from the older mass mix. Recalculation directly from eight V2r2 tonnages using 0.67 on rice mass only gives 3.5947816914, agreeing with the runtime. Keep the old fixture for its own release and add a versioned V2r2 fixture. The archived base revision alone does not reproduce this draft. Include the review scripts, pin the corrected code, record dependencies, retain checksums and verify a fresh build. The strict match regression passed in isolation.

## Prioritized author decisions and all red notes

### Highest priority · scientific interpretation and sources

- **S122, S111, S620**. Verify the evidence for each region in the 1876–78 drought, Laki and El Niño. Keep the original and revised Laki areas side by side. The 1.33 versus 0.36 stock multiples change which examples exceed stocks. For the 15 omitted locations, distinguish missing identifiers from zero reported grain. The largest stress-test change rounds to 0.052%. Confirm the Great Famine edition (Jordan 1996 or 1997) and source pages. The audit checks the supplied geography, not the historical evidence.
- **S103, S233**. Confirm the Ethiopian composition of other cereals and the rationale for the unweighted crosswalk. The model records ten items averaging 346.5 kcal per 100 g rounded to 347. Other cereals account for 20.07% of Ethiopian and 2.33% of world mapped grain energy. Using 340 for the entire group would reduce these totals by 0.405% and 0.047% respectively. That exercise cannot resolve omission of a crop. Do not infer teff coverage from the aggregate code.
- **S83**. Keep the subset symbol. A footprint is a subset of the spatial domain. The Lorenz integral and trapezoidal Gini equations are consistent with fractional cells. Consider using a distinct symbol for caloric yield and uniform loss fraction. State that the ranked cells can be geographically disjoint and harvested area can include repeated plantings. The intentionally omitted price and economic loss calculations are outside the current physical exposure analysis.
- **M241, M244, S103, S296, S623**. USDAdata/data_provenance.txt records a July 14, 2026 refresh and aggregation across reporting entities. Confirm the original retrieval date and query, units, marketing-year convention and official source citation. Keep this distinct from a verified download date. Provide access links, terms and archive identifier for each source and the final code.

### Next · author voice and implications

- **M69**. Add a sourced pair of comparable disruptions with different consequences for access or prices, or remove the comparison.
- **M205, M220**. Choose the reserve decision, identify the action a manager could take and close by distinguishing early exposure bounds from questions requiring trade and inventory information.
- **S301**. Give one documented example converting local crop damage into a loss fraction relative to expected production. Distinguish this from the uniform severity illustrations.

### Final submission pass

- **M34, S38, M246**. Confirm author order, affiliations, contributions, funding and disclosures.
- **M247, S620, S623**. Reconcile citations, publication years, page ranges, dataset revisions and bibliography. Remove working-copy legends and all placeholders after author review. Switching off blue prose suppresses substantive text, equations and tables. Prepare a separate clean version from the accepted text.

## Numerical cross-checks

| Material | Independent result or audit scope |
|---|---|
| Abstract, Figs 4 and S6 | 868,844 cells, 9.91227 × 10¹⁵ kcal. Stocks 2.91242 × 10¹⁵ kcal. Upper crossing 907,380 km² (12.44%, M 5.958), lower 4,136,037 km² (56.71%, M 6.617). Country contributions checked against the S6 output. |
| Figs 1, 2 and S5, Table S5 | Compared country and province masks with the supplied catalogue and overrides. Positive counts 22, 15, 20, 19. The error above is the only discrepant plotted case. Quarter-supply magnitudes 5.857, 6.264, 6.823. Stocks unreachable at 25% loss. Great Drought 1.863 and China 0.824 times three months of consumption. |
| Fig 3, S2, S3, Tables S1–S3 | All 136 ratios round identically to one decimal and all ranks agree. Largest sampled-versus-exact relative difference below 0.010%. Top 20 share 79.87%. Zimbabwe 10.549, South Africa 103.227. Table S1 rows, S2 counts and shares and S3 rows checked. National and spatial sensitivity interpretations remain conditional on the mapped yields. |
| Figs 4 and S4 | Linear 32 of 66 below trend, maximum 12.222% in 2002. Quadratic 10.624% in 2002. Log-linear 14.875% in 1961. Benchmarks use fitted 2025 output. Do not interpret them as contemporaneous stocks or consumption each year. |
| S1, S7 | Recomputed cell counts and area by crop. Europe 42.8005 Mt on 10,616.18 km². Ireland 0.36334 Mt on 88.302 km². Omitted 17,125.3 t. S4 table is conceptual. |

## Translation and audit boundaries

Read AgriRichter_main_GUI.m lines 278–285 and 360–417 and AgriRichter_Events.m lines 723–760. Unit conversions agree. MATLAB uses positional columns, whole-cell steps and in places name-only state selection. The independent implementation uses named crops, joined grid identifiers, country-qualified subdivisions and fractional boundary cells. The comparison is a source review and independent V2r2 recalculation. MATLAB was not executed. The prior scripts use different vintages and thresholds. No claim of numerical identity to that older analysis is made.

For reproduction, run independent.py from the completed V2r2 scratch build with native CSV folders and build/results in place. It reads the current review SI from the local GitHub folder. The optional trial check expects check/trial/results/historical_events_computed.csv from the proposed patch. events.csv reports independent minus current relative to current. national.csv compares exact and sampled values. The reference factors in the audit script intentionally transcribe SI values for an independent check. The production code should continue to use FoodNutritionDB. Historical citations, the original external data collection and skipped tests remain unverified.
