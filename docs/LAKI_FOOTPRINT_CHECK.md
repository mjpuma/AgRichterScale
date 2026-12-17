# Laki 1783 footprint check (December 2026)

> **Update, 16 December 2026.** The tables below were computed with the earlier kcal factors (paddy rice at a milled-rice energy, no pearl millet). With the corrected factors (SI Section 5, `PROVENANCE.md`), the current values are in `results/laki_footprint_sensitivity.csv` and `results/enso2015_footprint_sensitivity.csv`: Laki traced 0.43× the 3-month buffer (catalogue 1.58×, 52% of it China); El Niño traced 0.22× at M 5.62 (catalogue 0.61× at M 5.92, the US states 54% of it). The footprints and the conclusions are unchanged.


The plotted Laki1783 point uses the workbook footprint in `ancillary/DisruptionCountry.xls` and `ancillary/DisruptionStateProvince.xls`: 26 countries (whole China, Russia, Japan, Egypt and most of Europe) plus 9 Indian states. Its all-grain exposure is 1.74× the 3-month buffer and 1.46× Total Stocks. The workbook names no source for these places. This note checks each place against what the opened sources say. The workbook and the registry are not edited.

Place-by-place evidence is in [`ancillary/laki_footprint_evidence_v1.csv`](../ancillary/laki_footprint_evidence_v1.csv).

## What the sources support

| Place | 1783–84 shortfall in a source | Tied to Laki? | Disposition |
|---|---|---|---|
| Iceland | Yes: hay, grass and livestock lost; famine (Wieners and Hálfdanarson 2024; Kleemann 2023) | Yes | traced |
| Egypt | Yes: Nile flood too low in 1783 and 1784; famine in late 1784 (Volney, via Oman et al. 2006) | Model only; 1782 was also a low year, before the eruption | traced, contested |
| India, 8 Chalisa states | Yes: Chalisa famine in Delhi, present Uttar Pradesh, Punjab, Rajputana, Kashmir | Contested: weak monsoon (Oman et al. 2006) or 1780s El Niño (Grove 2007) | traced, contested |
| India, Chhattisgarh | No source places the famine in central India | No | unsupported |
| China | Yes, only regionally: North China Plain drought in 1784, spreading to the Yangtze in 1785 (Gao et al. 2021) | Yes by reconstruction; a concurrent El Niño offset the drought in 1783–84 | whole country unsupported; North China Plain traced, contested |
| Japan | Yes: Tenmei famine, worst in Tōhoku | Weak: Asama and Iwaki eruptions and a decline since the 1770s are the named causes | other cause |
| Denmark, Sweden | Yes: harvest failure | No: the drought came before the eruption (Collet et al. 2026 preprint) | other cause |
| Norway, Finland | None quantified | No | unsupported |
| West and central Europe (16 countries) | No: "no evidence for harvest failure in 1783 in west and central Europe" (Wieners and Hálfdanarson 2024, §6.2); June leaf damage recovered (Kleemann 2023, pp. 119–124) | Haze damaged leaves only. The cold winter of 1783–84 is put down to negative NAO plus El Niño (D'Arrigo et al. 2011) | contradicted |
| Russia | No source found | No | unsupported |

## What it does to the plotted point

All-grain, from `results/laki_footprint_sensitivity_repo_only.csv`. These two variants drop whole countries, so they are exact from the July-merge points (China and Russia are the single-country ChineseFamine1960 and SovietFamine1921 footprints).

| Footprint | Harvested area (Mha) | Magnitude | × 3-month buffer | × Total Stocks |
|---|---|---|---|---|
| Workbook (plotted) | 229.5 | 6.36 | 1.74 | 1.46 |
| Without China | 131.0 | 6.12 | 0.81 | 0.68 |
| Without China and Russia | 87.1 | 5.94 | 0.63 | 0.53 |

China alone is 2.19 × 10¹⁵ kcal, 53 percent of the workbook total and 0.93× the buffer by itself. No opened source ties whole-China grain to 1783–84. Without China, Laki is below the 3-month buffer.

The traced variants narrow China to the North China Plain (Hebei, Shandong, Henan, Beijing, Tianjin) and Japan to Tōhoku, and use the 8 Chalisa states. They were run on SPAM 2020 V2r0 (`results/laki_footprint_sensitivity.csv`, reproducing the three rows above exactly):

| Footprint | Harvested area (Mha) | Magnitude | × 3-month buffer | × Total Stocks |
|---|---|---|---|---|
| Documented 1783–84 shortfall, any cause | 64.6 | 5.81 | 0.49 | 0.41 |
| Shortfall attributed to Laki (documents or model) | 61.9 | 5.79 | 0.46 | 0.39 |
| Iceland only | 0 | – | 0 | 0 |

Only the workbook footprint is above the 3-month buffer. Mapping notes from the run:

- SPAM spells Fukushima "Hukusima". It was missing from `traced_any_cause` until the 2026-12-17 bug review added the alias (agrichter/data/spatial_mapper.py); on V2r0 adding it moved all-grain from 0.485× to 0.486×.
- SPAM has no Delhi unit under India, so Delhi adds nothing in any variant, the workbook one included.
- Iceland has no SPAM grain cells. Its zero means no grain area, not no impact.
- Liechtenstein and the Holy See have no FIPS mapping (workbook variants only).

## Decision (December 12, 2026)

Michael chose to plot Laki on the `traced_laki` footprint (0.46× the 3-month buffer), keeping the workbook footprint as an SI sensitivity row. See [FIGURE_REDRAW_2026-12.md](FIGURE_REDRAW_2026-12.md).

## Wording for the manuscript

Main.tex line 47, replace "the two largest (Great Drought 1876--78, Laki 1783) exceed the Total Stocks line" with:

> the largest (Great Drought 1876--78) exceeds the Total Stocks line

Main.tex line 88, replace "the 2020 exposure of the Great Drought (1876--78) and Laki (1783) footprints sits above that crossing (2.1 and 1.7 times the 3-month buffer), and China 1959--61 reaches 0.93 of it" with:

> the 2020 exposure of the Great Drought (1876--78) footprint sits above that crossing (2.1 times the 3-month buffer); China 1959--61 reaches 0.93 of it, and Laki (1783), mapped only to places where sources tie a 1783--84 shortfall to the eruption, reaches 0.46 (1.7 on the catalogue's 26-country footprint; SI)

Supplementary_Information.tex (the July 2026 copy is now docs/history/Supplementary_Information_2026-07.tex) line 431, replace "Laki (1783) is above it only at full intensity, and" with:

> Laki (1783), mapped to its source-traced footprint, reaches 0.46 of the buffer at full intensity, and

New SI paragraph (Laki footprint):

> The catalogue footprint for the Laki eruption (1783--84) listed 26 countries and nine Indian states, including all of China, Russia and west and central Europe. We checked each place against published sources. Iceland's hay and livestock losses are well documented. A low Nile flood in Egypt and drought in northern India (the Chalisa famine) have been attributed to a Laki-weakened monsoon, though the Nile was also low in 1782 and El Ni\~no is a competing explanation. In China, drought linked to the eruption began on the North China Plain in 1784. Historical records show no harvest failure in west and central Europe in 1783, and we found no source for Russia. The plotted footprint is therefore Iceland, Egypt, eight north Indian states and the North China Plain. Its 2020 all-grain exposure is 0.46 times the 3-month buffer, against 1.74 times for the catalogue footprint, 53\% of which is China.

## Still to open

- Kleemann 2023, *A Mist Connection*, ch. 3, "The Harvest", p. 156 onward. Open access at library.oapen.org, which this session's network blocks. It covers the 1783 and possibly 1784 harvests in Europe.
- Gao, Yang and Liu 2021, full text (province list for 1784). Open access, but ScienceDirect blocks automated reading.
- Mooley and Pant 1981 (Indian drought, 1783) and Grove 2007, p. 80 (El Niño and the Chalisa famine).
- Mikami and Tsukamura 1992, in Harrington (ed.), *The Year Without a Summer?* (Tōhoku 1783).
- Damodaran et al. 2018, "The 1780s", *Palgrave Handbook of Climate History*, pp. 517–550: Egypt, India and Japan case studies. This chapter is the likeliest origin of the workbook's non-European places.
