<p align="center"><img src="assets/AgRichter_scale_banner.webp" width="720" alt="AgRichter Scale logo with magnitude arc, seismograph waveform and agricultural symbols"></p>

# AgRichter Scale

The AgRichter Scale measures disruptions to agricultural production the way the Richter scale measures
earthquakes. An event's magnitude is

$$M_D = \log_{10}(\text{disrupted harvested area in km}^2)$$

For any magnitude, the **harvest–production (H-P) envelope** bounds how much production a disruption of that
size could remove: the upper bound when the most productive grid cells are hit first, the lower bound when the
least productive are. The bounds are compared with the world's grain buffers (one month of consumption, three
months, and total ending stocks).

**A magnitude with bounds.** An earthquake's magnitude does not say how much damage to expect. An AgRichter magnitude
comes with bounds on the production at risk, wherever the disruption hits. At $M_D = 6$ (1 million km²), that is 2% to
32% of the world's grain calories.

This repository holds the `agrichter` Python package, the scripts that rebuild every figure and table in the
manuscript and SI, and a source-traced audit of the 23 historical events.

**Try it:** the [AgRichter Scale explorer](https://mjpuma.github.io/AgRichterScale/) shows the production range
at risk, and the buffers exceeded, for any disrupted area, magnitude or historical event.

## Main figures

| | |
|---|---|
| **Fig. 3.** Historical events on the magnitude scale, by year of onset. | <img src="results/figure3_event_timeline.png" width="380" alt="Figure 3: event timeline"> |
| **Fig. 2.** Global H-P envelopes for all grains, wheat, maize and rice. | <img src="results/figure2_hp_envelopes.png" width="380" alt="Figure 2: global H-P envelopes"> |
| **Fig. 4.** Location leverage: how much where a disruption falls matters in each country. | <img src="results/figure4_location_leverage.png" width="380" alt="Figure 4: location leverage map"> |
| **Fig. 1.** The envelope against the buffers, as shares of world grain, beside observed shortfalls. | <img src="results/figure1_envelope.png" width="380" alt="Figure 1: envelope against the buffers"> |

Event points are each footprint's **2020 exposure** at loss fraction 1, not observed losses.

## Quick start

```bash
pip install -r requirements.txt
export AGRICHTER_SPAM_ROOT=/path/to/spam    # SPAM 2020 V2r2 CSVs (scripts/data/prepare_spam_v2r2.py), not in git
bash scripts/manuscript/make_all.sh         # all figures and tables into results/
```

## Documentation

| Page | What it covers |
|---|---|
| [Installation](docs/guide/INSTALL.md) | Requirements, SPAM 2020 placement, running the tests |
| [Reproducing the manuscript](docs/guide/REPRODUCING.md) | `make_all.sh`, which script makes which figure or table |
| [Data](docs/guide/DATA.md) | Data sources, buffer thresholds, FoodNutritionDB energy reporting |
| [Historical-event audit](docs/guide/AUDIT.md) | The audit rules and an index of every audit record |
| [Provenance](PROVENANCE.md) | Origin of every module, script and data file; figure-to-script map |
| [Scripts](scripts/README.md) | Script folders and the Overleaf file each output becomes |
| [Explorer](site/README.md) | How the web explorer is built and published |
| [Retired scripts](docs/RETIRED_SCRIPTS.md) | Removed scripts and the commits that restore them |
| [All docs](docs/README.md) | Index of the `docs/` folder |

## Origins

The method, the magnitude definition and the event catalogue come from **Michael J. Puma's original MATLAB
implementation**. It was ported to Python with SPAM 2020 (Oct 2025 – Feb 2026), fixed before submission
(July 2026), audited with new figures (Nov–Dec 2026) and reorganised (Dec 2026). See
[PROVENANCE.md](PROVENANCE.md).

## Citation and license

Cite with [CITATION.cff](CITATION.cff). MIT License, © 2025 Dr. Michael J. Puma; see [LICENSE](LICENSE).
