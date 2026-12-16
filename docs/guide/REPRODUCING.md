# Reproducing the manuscript figures and tables

Each figure and table in the manuscript and SI has one script in
[`scripts/manuscript/`](../../scripts/manuscript/). Outputs go to `results/`.

```bash
bash scripts/manuscript/make_all.sh               # everything, in dependency order (about 15–30 minutes)
bash scripts/manuscript/make_all.sh --recompute   # also rebuild the Fig 2 and Fig 3 caches
```

The logs go to `logs/manuscript/`. To rebuild a single figure, run its script once the event points exist:

```bash
python scripts/manuscript/step0_event_points.py   # writes results/historical_events_computed.csv
python scripts/manuscript/fig4_envelope.py
```

## What each script makes

| Output | Script | File in `results/` |
|---|---|---|
| Event points (input to Figs 1, 2, 4, S5 and Table S2) | `step0_event_points.py` | `historical_events_computed.csv` |
| Fig. 1, event timeline | `fig1_event_timeline.py` | `figure1_event_timeline.png` |
| Fig. 2, global H-P envelopes | `fig2_hp_envelopes.py` | `figure2_hp_envelopes.png` / `.pdf` |
| Per-country metrics (input to Fig 3 and Table S3) | `country_envelope_metrics.py` | `country_envelope_metrics.csv` |
| Fig. 3, location leverage | `fig3_location_leverage.py` | `figure3_location_leverage.png` / `.pdf` |
| Fig. 4, envelope against the buffers | `fig4_envelope.py` | `figure4_envelope.png` / `.pdf` |
| Fig. S1, global maps | `figS1_global_maps.py` | `figureS1_global_maps.png` |
| Fig. S2, national fingerprints | `figS2_comparative.py` | `figureS2_comparative_envelopes_semilogx.png` |
| Fig. S3, Egypt and Australia envelopes | `figS3_country_panels.py` | `individual_plots/figure3_<country>_individual.png` |
| Fig. S4, tail sensitivity | `figS4_tail_sensitivity.py` | `figureS4_tail_sensitivity.png` |
| Fig. S5, loss-fraction sensitivity | `figS5_fractional_loss.py` | `figureS5_fractional_loss_sensitivity.png` |
| Table S1, national thresholds | `tableS1_thresholds.py` | `tableS1_supplementary.tex` |
| Table S2, verification | `tableS2_verification.py` (exits non-zero if an invariant fails) | `tableS2_verification.tex` / `.csv` |
| Table S3, location leverage | `tableS3_country_leverage.py` | `tableS3_country_leverage.tex` / `.csv` |

[scripts/README.md](../../scripts/README.md) also gives the Overleaf file name of each output. Overleaf keeps
dated copies such as `figure1_event_timeline_2026-12b.png`, while the repository writes one undated file per
output.

## Checking that a change did not move any numbers

After a refactor, rebuild everything and compare with the committed results. The 2026-12-15 reorganisation
was checked this way, and all 27 outputs were byte-identical:

```bash
bash scripts/manuscript/make_all.sh
git status results/        # nothing should change unless a calculation was meant to change
```

PNG files are byte-identical only on the same platform and library versions. On a different machine,
compare the CSV and TeX outputs, which hold the numbers.

## What the numbers mean

The event points are **2020 exposure at loss fraction 1**. Each is the SPAM 2020 harvested area and
production inside the event's footprint, counted as if all of it were lost. They are not observed historical
losses. Fig. S5 shows the same points at loss fractions of 0.5 and 0.25.
