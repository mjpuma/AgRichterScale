# Installation

## Requirements

- Python 3.10 or later. The figures were last rebuilt with Python 3.13, numpy 2.5, pandas 3.0, matplotlib 3.11
  and cartopy 0.26.
- About 3 GB of free memory to load SPAM 2020.
- SPAM 2020 V2r0, which is not in this repository (see [Data](DATA.md)).

## Set-up

```bash
git clone https://github.com/mjpuma/AgRichterScale.git
cd AgRichterScale
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install xlrd openpyxl           # readers for the .xls/.xlsx tables in ancillary/
```

The scripts find the repository root by themselves, so the package does not need to be installed. To import
`agrichter` from elsewhere, run `pip install -e .`.

## SPAM 2020

Download the SPAM 2020 V2r0 global production and harvested-area files (all technologies, `_TA`) from IFPRI
MapSPAM. Keep the folder names as they unpack:

```
<spam folder>/spam2020V2r0_global_production/spam2020V2r0_global_production/spam2020V2r0_global_P_TA.csv
<spam folder>/spam2020V2r0_global_harvested_area/spam2020V2r0_global_harvested_area/spam2020V2r0_global_H_TA.csv
```

Either put `<spam folder>` at the repository root or point to it:

```bash
export AGRICHTER_SPAM_ROOT=/path/to/spam/folder
```

## Check the installation

```bash
python -m pytest --no-cov tests                         # about 17 minutes; a few tests need SPAM
python scripts/manuscript/tableS2_verification.py       # envelope invariants; exits non-zero on failure
```

Natural Earth borders are downloaded by cartopy on first use. Figure 4 and Fig. S1 need them, so run those
two once with network access.
