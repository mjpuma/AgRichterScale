#!/usr/bin/env bash
# Rebuild every figure and table in the manuscript and SI, in dependency order.
#
#   bash scripts/manuscript/make_all.sh            # everything (about 15-30 minutes)
#   bash scripts/manuscript/make_all.sh --recompute  # also rebuild the Fig 1 and Fig 3 caches
#
# Needs SPAM 2020 V2r2 production and harvested-area CSVs (scripts/data/prepare_spam_v2r2.py) in the
# repository root, or set AGRICHTER_SPAM_ROOT to the folder that holds spam2020V2r2_global_production/ and
# spam2020V2r2_global_harvested_area/ (AGRICHTER_SPAM_RELEASE=V2r0 reproduces the earlier V2r0 outputs). Outputs go to results/ (see scripts/README.md for the
# map from each output to its Overleaf file name). Each script's log goes to logs/manuscript/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MPLBACKEND=Agg
mkdir -p logs/manuscript
RECOMPUTE="${1:-}"

run() {
  local script="$1"; shift
  echo "==> ${script} $*"
  python3 "scripts/manuscript/${script}" "$@" > "logs/manuscript/${script%.py}.log" 2>&1 \
    || { echo "FAILED: ${script} (see logs/manuscript/${script%.py}.log)"; exit 1; }
}

# 0. Event points (2020 exposure at loss fraction 1) used by Figs 1, 2, 4, S5 and Table S2
run step0_event_points.py
# Geographic checks of the event footprints (exit non-zero on a mismatch), then the footprint sensitivities
python3 scripts/audit/independent_event_check.py
python3 scripts/audit/event_grid_coverage.py logs/manuscript/step0_event_points.log "${AGRICHTER_SPAM_ROOT:-.}"
python3 scripts/audit/laki_footprint_sensitivity.py --spam-root "${AGRICHTER_SPAM_ROOT:-.}" --out results/laki_footprint_sensitivity.csv
python3 scripts/audit/great_drought_footprint_sensitivity.py --spam-root "${AGRICHTER_SPAM_ROOT:-.}" --out results/great_drought_footprint_sensitivity.csv
python3 scripts/audit/enso_footprint_sensitivity.py --spam-root "${AGRICHTER_SPAM_ROOT:-.}" --out results/enso2015_footprint_sensitivity.csv
# 1-4. Main figures (Fig 3 and Table S3 need the per-country metrics first)
run fig1_hp_envelopes.py ${RECOMPUTE}
run fig2_envelope.py
run country_envelope_metrics.py
run fig3_location_leverage.py ${RECOMPUTE}
run fig4_event_timeline.py
# Supplementary figures
run figS1_global_maps.py
run figS2_comparative.py
run figS3_country_panels.py
run figS4_tail_sensitivity.py
run figS5_fractional_loss.py
run figS6_productive_land.py
run figS8_yield_cap.py   # yield-cap sensitivity (SPAM cells above record yields)
# Supplementary tables (Table S2 exits non-zero if any envelope invariant fails)
run tableS1_thresholds.py
run tableS2_verification.py
run tableS3_country_leverage.py
python3 scripts/audit/event_coverage_sensitivity.py
# PNAS review manuscript: Figs 1, 2, 4 and S4, S5, S7 (results/*_categories.png, *_observed*.png, figureS7_potatoes.png)
run review_figures.py
echo "All manuscript figures and tables rebuilt in results/."
