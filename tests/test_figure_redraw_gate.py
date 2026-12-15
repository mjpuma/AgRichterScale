"""The figure redraw gate is recorded, and the figure code carries no machine path."""
import csv
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "docs" / "FIGURE_REDRAW_GATE.md"
ABSOLUTE = re.compile(r"""['"](/Users/|/home/|[A-Za-z]:\\)""")


class TestFigureRedrawGate(unittest.TestCase):
    def test_figure_scripts_have_no_absolute_user_path(self):
        # Figures 1 and 2 were drawn by scripts/fig1_agrichter_scale.py and fig2_hp_envelopes.py when the gate
        # was recorded; since the 2026-12-15 cleanup the event loading lives in agrichter/workflow.py and the
        # manuscript figures are drawn by scripts/manuscript/. None of them may carry a machine path.
        files = [ROOT / "agrichter" / "workflow.py"] + sorted((ROOT / "scripts" / "manuscript").glob("*.py"))
        self.assertGreater(len(files), 10)
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(ABSOLUTE.search(text), path.name)
        text = (ROOT / "agrichter" / "workflow.py").read_text(encoding="utf-8")
        self.assertIn("REPO_ROOT = Path(__file__).resolve().parent.parent", text)
        self.assertIn("root_dir=REPO_ROOT", text)
        self.assertIn("REPO_ROOT / 'ancillary' / 'DisruptionCountry.xls'", text)
        step0 = (ROOT / "scripts" / "manuscript" / "step0_event_points.py").read_text(encoding="utf-8")
        self.assertIn("results_dir = ROOT / 'results'", step0)

    def test_gate_lists_six_conditions_and_stays_closed(self):
        text = GATE.read_text(encoding="utf-8")
        self.assertIn("**Status: met and drawn on 2026-11-27.**", text)
        rows = re.findall(r"^\| ([1-9]) \|", text, flags=re.MULTILINE)
        self.assertEqual(rows, ["1", "2", "3", "4", "5", "6"])
        for phrase in (
            "faostat-footprint-fix",
            "faostat-quantity-label",
            "implicit loss fraction of 1",
            "no failure count",
            "36.4",
            "18–22 percent",
            "VT 4,175 million",
            "5.2 million tonnes",
        ):
            self.assertIn(phrase, text)

    def test_redraw_note_keeps_caption_and_pre_fix_files(self):
        text = (ROOT / "docs" / "FIGURE_REDRAW_2026-11.md").read_text(encoding="utf-8")
        for phrase in (
            "implicit loss fraction of 1",
            "SPAM 2020",
            "wheat, maize, rice, or all grain",
            "not a measured harvest",
            "not observed historical losses",
        ):
            self.assertIn(phrase, text)
        for name in ("figure1_agrichter_scale", "figure2_hp_envelopes"):
            self.assertTrue((ROOT / "results" / f"{name}_pre_fix.png").exists(), name)

    def test_point_tables_have_no_observed_loss(self):
        for name in ("event_points_before.csv", "event_points_after.csv"):
            with (ROOT / "results" / "redraw_2026-11" / name).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 92)
            self.assertFalse(any("observed" in key or "loss_fraction" in key for key in rows[0]))

    def test_registry_is_untouched(self):
        with (ROOT / "ancillary" / "historical_event_registry.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 27)


if __name__ == "__main__":
    unittest.main()
