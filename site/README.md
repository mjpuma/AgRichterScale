# AgRichter Scale explorer (GitHub Pages)

A static page that redraws the global H-P envelope (Fig. 1) and the buffer comparison (Fig. 2) in the browser.
A reader enters a disrupted harvested area, a magnitude M_D or a historical event, and a loss share, and sees
the range of production removed and which buffers (1-month supply, 3-month supply, total stocks) it exceeds.

* `index.html`, `style.css`, `app.js`: the page; no build step and no external libraries.
* `data/agrichter.json`: every number the page shows, written by `scripts/web/export_web_data.py`
  with the same functions as the manuscript figures (`agrichter.workflow.calculate_envelope`,
  `calculate_shocks`) and `results/historical_events_computed.csv`.
* `data/map_<crop>.json`, `data/footprints.json`, `data/world.json`: the map layers, written by
  `scripts/web/export_web_map.py` (0.5-degree production, the land behind each envelope bound at every M_D, the
  event footprints, checked against step0's exposure; Natural Earth 1:110m outlines, public domain).
* `img/logo.svg`: copy of `assets/AgRichter_logo.svg`.

Refresh the data after a change to the envelope, the buffers or the event footprints:

    AGRICHTER_SPAM_ROOT=/path/to/spam/folders python scripts/web/export_web_data.py
    AGRICHTER_SPAM_ROOT=/path/to/spam/folders python scripts/web/export_web_map.py --naturalearth naturalearth_lowres.shp

(`naturalearth_lowres.shp` ships in the geopandas 0.14 wheel under `geopandas/datasets/`.)

Preview locally: `python -m http.server -d site` and open http://localhost:8000.
Deployment: `.github/workflows/pages.yml` publishes `site/` on each push to main (Pages source: GitHub Actions).
Links can carry the state, e.g. `?crop=wheat&M=5.4&loss=50` or `?event=Drought18761878`.

Historical events are footprints (2020 exposure at full loss), not observed losses.
