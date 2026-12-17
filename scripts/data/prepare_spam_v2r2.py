#!/usr/bin/env python3
"""Convert the SPAM 2020 V2r2 global CSVs into the layout AgRichter reads.

SPAM 2020 Version 2.0 Release 2 (IFPRI, Harvard Dataverse doi:10.7910/DVN/SWPENT, dataset version 6.0)
is guestbook-restricted, so it is not in git and this script does not download it. Download
dataverse_files.zip (or the two CSV zips) from the Dataverse page, then run:

    python3 scripts/data/prepare_spam_v2r2.py /path/to/dataverse_files.zip  --out /path/to/spam_root
    python3 scripts/data/prepare_spam_v2r2.py /folder/with/the/csv/zips    --out /path/to/spam_root

and set AGRICHTER_SPAM_ROOT=/path/to/spam_root (or use --out . for the repository root).

What it does (ported from the Dec 2026 PNAS review build, AgRichter-review/audit/v2r2/unpack.py, adapt.py
and geography.py):
1. Checks the MD5 of each archive member against the values IFPRI publishes on Dataverse.
2. Reads the all-technology (_TA) harvested-area and production CSVs. V2r2 has unsuffixed lower-case crop
   columns (whea, rice, ...); V2r0 had WHEA_A, RICE_A, ....
3. Checks that the geography fields (x, y, FIPS0-2, ADM0-2) agree on every grid cell the two files share.
4. Outer-joins the two files on grid_code and keeps every cell with positive area or production of any of
   the eight grains or potatoes, so a cell present in only one file is kept (its missing layer is zero).
   The V2r0-era lookup missed 14,728 such cells, including 37,358 ha of US grain.
5. Writes spam2020V2r2_global_{H,P}_TA.csv with the V2r0 column names (WHEA_A, ...), which
   agrichter.data.grid_manager reads unchanged, and writes the production mass totals used for the
   all-grain kcal factor to agrichter/core/foodnutritiondb/spam2020V2r2_mass_mt.json (--write-mass).

Provenance: Dec 2026 PNAS review (ChatGPT build in AgRichter-review), consolidated into the repo by Claude.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RELEASE = 'V2r2'
# Published MD5 values (Dataverse file metadata, dataset version 6.0).
MD5 = {
    'spam2020V2r2_global_harvested_area.csv.zip': '9e82eb7c6202cdcf10daf3508356c2dd',
    'spam2020V2r2_global_production.csv.zip': '9afa78da4239ddfa55155d53c41be106',
}
KEYS = ['grid_code', 'x', 'y', 'FIPS0', 'FIPS1', 'FIPS2', 'ADM0_NAME', 'ADM1_NAME', 'ADM2_NAME']
CROPS = ['whea', 'rice', 'maiz', 'barl', 'mill', 'pmil', 'sorg', 'ocer', 'pota']
GRAINS = [c.upper() + '_A' for c in CROPS if c != 'pota']
LAYERS = {'H': ('harvested_area', 'ha'), 'P': ('production', 'mt')}
REPO = Path(__file__).resolve().parents[2]


def archive_members(src):
    """Yield (name, bytes) for each CSV zip, from dataverse_files.zip or a folder of the zips."""
    src = Path(src)
    if src.is_dir():
        for name in MD5:
            yield name, (src / name).read_bytes()
    else:
        with zipfile.ZipFile(src) as z:
            for name in MD5:
                key, = [k for k in z.namelist() if k.endswith(name)]
                yield name, z.read(key)


def read_ta(data, letter):
    """Read the all-technology (_TA) CSV for layer H or P from one inner archive, indexed by grid_code."""
    with zipfile.ZipFile(io.BytesIO(data)) as inner:
        member, = [k for k in inner.namelist() if k.endswith(f'_{letter}_TA.csv')]
        with inner.open(member) as f:
            df = pd.read_csv(f, usecols=KEYS + CROPS, keep_default_na=False)
    return df.set_index('grid_code', verify_integrity=True)


def main():
    """Check the archives, join H and P on grid_code, and write the two tables (and optionally the mass JSON)."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('source', help='dataverse_files.zip, or a folder holding the two *.csv.zip files')
    ap.add_argument('--out', default='.', help='SPAM root to write (default: repository root)')
    ap.add_argument('--write-mass', action='store_true', help='also update the mass JSON in the package')
    args = ap.parse_args()

    frames = {}
    for name, data in archive_members(args.source):
        digest = hashlib.md5(data).hexdigest()
        if digest != MD5[name]:
            raise SystemExit(f'{name}: MD5 {digest} does not match the published {MD5[name]}')
        letter = 'H' if 'harvested' in name else 'P'
        frames[letter] = read_ta(data, letter)
        print(f'{name}: MD5 ok, {len(frames[letter]):,} cells', flush=True)
    h, p = frames['H'], frames['P']

    geo = KEYS[1:]
    shared = h.index.intersection(p.index)
    if not h.loc[shared, geo].equals(p.loc[shared, geo]):
        raise SystemExit('Harvested-area and production geography differ on shared cells')
    keep = np.union1d(h.index[h[CROPS].sum(axis=1) > 0], p.index[p[CROPS].sum(axis=1) > 0])
    g = pd.concat([h[geo], p.loc[p.index.difference(h.index), geo]]).loc[keep]
    if g.ADM0_NAME.isin(['', 'Unassigned']).any():
        raise SystemExit('Cells without a country name')
    print(f'{len(shared):,} shared cells; {len(keep):,} cells with grain or potato area or production')

    out = Path(args.out)
    for letter, (folder, unit) in LAYERS.items():
        d = frames[letter]
        a = g.copy()
        a['rec_type'], a['tech_type'], a['unit'] = letter, 'A', unit
        for c in CROPS:
            a[c.upper() + '_A'] = d[c].reindex(keep, fill_value=0)  # source values, unrounded
        a['year_data'] = 'avg(2019-2021)'
        dest = out / f'spam2020{RELEASE}_global_{folder}' / f'spam2020{RELEASE}_global_{folder}'
        dest.mkdir(parents=True, exist_ok=True)
        a.to_csv(dest / f'spam2020{RELEASE}_global_{letter}_TA.csv')
        print('wrote', dest / f'spam2020{RELEASE}_global_{letter}_TA.csv')

    mass = {k: float(frames['P'][k[:4].lower()].sum()) for k in sorted(GRAINS)}
    print('production, t:', json.dumps(mass))
    if args.write_mass:
        path = REPO / 'agrichter/core/foodnutritiondb' / f'spam2020{RELEASE}_mass_mt.json'
        path.write_text(json.dumps(mass, indent=2) + '\n')
        print('wrote', path)


if __name__ == '__main__':
    main()
