"""Laki footprint check: variants are built in memory and the workbook is untouched."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from agrichter.data.events import EventsProcessor

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "laki_footprint_sensitivity", ROOT / "scripts" / "audit" / "laki_footprint_sensitivity.py")
laki = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(laki)


def sheets():
    c = pd.read_excel(ROOT / "ancillary/DisruptionCountry.xls", sheet_name="Laki1783", engine="xlrd")
    s = pd.read_excel(ROOT / "ancillary/DisruptionStateProvince.xls", sheet_name="Laki1783", engine="xlrd")
    return c, s


def process(c, s):
    config = Mock()
    config.get_crop_indices.return_value = [1]
    return EventsProcessor(config, use_footprint_overrides=False).process_event_sheets({"country": {"Laki1783": c}, "state": {"Laki1783": s}})["Laki1783"]


class LakiFootprintTests(unittest.TestCase):
    def test_workbook_is_still_26_countries_and_9_states(self):
        c, s = sheets()
        self.assertEqual(len(c), 26)
        self.assertEqual(len(s), 9)

    def test_traced_variants_are_inside_the_workbook(self):
        c, s = sheets()
        workbook = set(c.iloc[:, 0].astype(str).str.strip())
        for name in ("traced_any_cause", "traced_laki", "iceland_only"):
            vc, vs = laki.build_sheets(name, c, s)
            self.assertTrue(set(vc.iloc[:, 0]) <= workbook, name)
            ev = process(vc, vs)
            self.assertNotIn("Chhattisgarh", ev["state_names"])
            self.assertNotIn(186.0, ev["country_codes"])
        ev = process(*laki.build_sheets("traced_laki", c, s))
        self.assertEqual(sorted(ev["country_codes"]), [48.0, 69.0, 104.0, 105.0])
        self.assertIn("Hebei", ev["state_names"])
        self.assertNotIn(114.0, ev["country_codes"])

    def test_drop_variants(self):
        c, s = sheets()
        vc, _ = laki.build_sheets("minus_china_russia", c, s)
        self.assertEqual(len(vc), 24)
        self.assertNotIn("China", set(vc.iloc[:, 0].astype(str).str.strip()))

    def test_repo_only_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.csv"
            laki.repo_only(out)
            rows = {(r["crop"], r["variant"]): r for r in csv.DictReader(out.open())}
        # Frozen July exposure divided by the FAO-based buffer, separate from the SPAM rerun (1.72 with the
        # milled-rice all-grain factor, 17 Dec 2026; 1.67 with the earlier 3.5948 kcal/g).
        self.assertAlmostEqual(float(rows[("allgrain", "workbook")]["x_3month_buffer"]), 1.72, places=2)
        self.assertLess(float(rows[("allgrain", "minus_china")]["x_3month_buffer"]), 1.0)

    def test_evidence_table_has_every_workbook_place(self):
        c, s = sheets()
        with (ROOT / "ancillary/laki_footprint_evidence_v1.csv").open(newline="", encoding="utf-8") as h:
            text = " ".join(r["place"] for r in csv.DictReader(h))
        for name in [str(x).strip() for x in list(c.iloc[:, 0]) + list(s.iloc[:, 2])]:
            if name == "India":
                continue
            self.assertIn(name, text, name)

    def test_plotted_laki_uses_the_traced_footprint(self):
        c, s = sheets()
        config = Mock()
        ev = EventsProcessor(config).process_event_sheets({"country": {"Laki1783": c}, "state": {"Laki1783": s}})["Laki1783"]
        traced = process(*laki.build_sheets("traced_laki", c, s))
        self.assertEqual(sorted(ev["country_codes"]), sorted(traced["country_codes"]))
        self.assertEqual(sorted(ev["state_names"]), sorted(traced["state_names"]))
        flags = dict(zip(ev["country_codes"], ev["state_flags"]))
        self.assertEqual(flags[48.0], 1)
        self.assertEqual(flags[69.0], 0)
        records = {(r["country_code"], r["name"]) for r in ev["state_records"]}
        self.assertIn((48.0, "Hebei"), records)
        self.assertIn((105.0, "Rajasthan"), records)

    def test_other_events_are_untouched(self):
        import pandas as pd
        x = pd.read_excel(ROOT / "ancillary/DisruptionCountry.xls", sheet_name="GreatFamine", engine="xlrd")
        ev = EventsProcessor(Mock()).process_event_sheets({"country": {"GreatFamine": x}, "state": {}})["GreatFamine"]
        self.assertEqual(len(ev["country_codes"]), len(x))


if __name__ == "__main__":
    unittest.main()
