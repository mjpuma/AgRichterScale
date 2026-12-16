"""Cross-check the published SI rows against the national envelope inputs."""
import csv
from pathlib import Path
import re

import pytest


def test_tables_use_consistent_energy_shares():
    results = Path(__file__).resolve().parents[1] / 'results'
    with (results / 'country_envelope_metrics.csv').open() as stream:
        metrics = {r['country']: r for r in csv.DictReader(stream)}
    table = (results / 'tableS1_supplementary.tex').read_text()
    panel = (results / 'tableS2_verification.csv').read_text().split('# Panel B:')[1]
    rows = list(csv.DictReader(panel.splitlines()[1:]))
    assert len(rows) == 8
    for row in rows:
        country = row['Country']
        m = metrics['United States of America' if country == 'USA' else country]
        assert float(row['Share_pct']) == pytest.approx(100 * float(m['share_global']))
        line = next(line for line in table.splitlines() if line.strip().startswith(country + ' &'))
        values = re.findall(r'([\d.]+) \\times 10\^\{(\d+)\}', line)
        assert len(values) == 4
        for (mantissa, exponent), column in zip(values, ('production_kcal', 'threshold_1m_kcal', 'threshold_3m_kcal')):
            assert float(mantissa) == pytest.approx(float(m[column]) / 10**int(exponent), abs=0.005)
