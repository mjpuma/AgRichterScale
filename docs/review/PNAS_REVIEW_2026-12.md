# PNAS review, Dec 2026: what came into the repository

Michael ran an independent review of the code and manuscript with ChatGPT on 16–17 Dec 2026, in a separate
Overleaf copy (`AgRichter-review`, files `AgRichter_first_pass.tex` and `Supplementary_Information_first_pass.tex`).
That review built its figures from an archive of commit 67bbe2d, patched on the fly by small scripts
(`audit/v2r2/rebuild.sh`). This document records how those patches became repository code, so the
manuscript can be rebuilt from `main` alone with `bash scripts/manuscript/make_all.sh`.

ChatGPT's own audit notes are in [PNAS_CODE_REVIEW_CHATGPT.md](PNAS_CODE_REVIEW_CHATGPT.md) and
[SI_FIGURES_REVIEW.md](SI_FIGURES_REVIEW.md). Line numbers there refer to the review TeX files.

| Review patch (AgRichter-review/audit/...) | Now in the repository |
|---|---|
| `v2r2/unpack.py`, `adapt.py`, `geography.py`: SPAM 2020 V2r2 CSVs (MD5-checked), outer join on grid_code, V2r0 column names | `scripts/data/prepare_spam_v2r2.py`; `AGRICHTER_SPAM_RELEASE` (default V2r2) in `agrichter/core/energy.py`, used by `Config` and the audit scripts |
| `v2r2/mass.py`: production masses for the all-grain kcal factor | `agrichter/core/foodnutritiondb/spam2020V2r2_mass_mt.json` (V2r0 kept as `spam2020V2r0_mass_mt.json`); the all-grain factor itself now uses the milled-rice basis (3.4864 kcal/g on V2r2; see below) |
| `pnas_code_review/state-match.patch`: 'Kansas' matched 'Arkansas' in the rice subset | `agrichter/data/spatial_mapper.py` `_filter_by_state`: whole names only, plus the first part of a bilingual name and ' Province' / ' City' suffixes |
| `pnas_code_review/test_strict.py` | `tests/unit/test_state_match.py` |
| `pnas_code_review/independent.py` (event part) | `scripts/audit/independent_event_check.py`, run by `make_all.sh` right after step 0; it fails the build if any event-crop row differs from an independent recomputation |
| failing `test_distinct_commodity_forms` (V2r0 fixture) | `test_allgrain_factor_by_release` with one fixture per release (V2r0 3.4864499, V2r2 3.4864452) |
| `v2r2/fixes.py`: Table S2 event filter | `tableS2_verification.py` drops the PotatoFamine grain placeholder and events with no mapped production |
| `v2r2/fixes.py`: Fig. S6 crossing | `figS6_productive_land.py` finds the stock crossing on the ranked cells in double precision and counts the last cell fractionally |
| `v2r2/fig3_location_leverage.py` | Fig. 3's lower-row inset showed Zimbabwe instead of South Africa. Superseded 2026-12-17: the lower row now has Brazil, Nigeria, South Africa (with the official-shares envelope, 9.9x, dashed beside the published 103x), Zimbabwe and India; see south_africa/ |
| `v2r2/review_figures.py` | `scripts/manuscript/review_figures.py` (Figs 1, 2, 4, S4, S5, S7 of the review manuscript) |
| `v2r2_uniform/` and `spam_release_check/` (need the CGIAR V2r2 rasters) | archived unchanged in `docs/review/v2r2_yield_screen/` and `docs/review/spam_release_check/`; not part of `make_all.sh` |

## The Dust Bowl rice correction

The Dust Bowl footprint lists eight Great Plains states. In the rice subset no cell is named Kansas, so the old
code fell back to a substring search, and 'kansas' matched 'arkansas'. Of the eight states only Texas grows rice.
The rice point moves from 5,885.81 km² (M_D 3.770, 1.36 × 10¹³ kcal) to 576.10 km² (M_D 2.760, 1.60 × 10¹² kcal).
No other event-crop row changes. The wrong point lay inside the envelope, so the Table S2 invariants passed;
only a check of the geography itself catches this kind of error.

## All-grain kcal factor (decision, 17 Dec 2026)

USDA PSD stocks and consumption are converted to kcal with one all-grain factor. PR 29 and the review build used
SPAM paddy-rice energy divided by the milled-basis mass, 3.5948 kcal/g. Michael chose the milled-rice basis
instead: SPAM rice mass × 0.67 valued at FAO's milled factor (3.60 kcal/g), other grains at their SPAM factors,
which gives 3.4864 kcal/g. World stocks and consumption in kcal fall by 3.0%, so the buffer lines and the
stock crossings move slightly (see the PR for the new numbers). Envelopes and event points do not change.
