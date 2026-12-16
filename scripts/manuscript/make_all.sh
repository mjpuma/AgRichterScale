#!/usr/bin/env bash
# Rebuild every figure and table in the manuscript and SI, in dependency order.
#
#   bash scripts/manuscript/make_all.sh            # everything (about 15-30 minutes)
#   bash scripts/manuscript/make_all.sh --recompute  # also rebuild the Fig 2 and Fig 3 caches
#
# Needs SPAM 2020 V2r0 production and harvested-area CSVs in the repository root, or set
# AGRICHTER_SPAM_ROOT to the folder that holds spam2020V2r0_global_production/ and
# spam2020V2r0_global_harvested_area/. Outputs go to results/ (see scripts/README.md for the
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
# 1-4. Main figures (Fig 3 and Table S3 need the per-country metrics first)
run fig1_event_timeline.py
run fig2_hp_envelopes.py ${RECOMPUTE}
run country_envelope_metrics.py
run fig3_location_leverage.py ${RECOMPUTE}
run fig4_envelope.py
# Supplementary figures
run figS1_global_maps.py
run figS2_comparative.py
run figS3_country_panels.py
run figS4_tail_sensitivity.py
run figS5_fractional_loss.py
run figS6_productive_land.py
# Supplementary tables (Table S2 exits non-zero if any envelope invariant fails)
run tableS1_thresholds.py
run tableS2_verification.py
run tableS3_country_leverage.py
echo "All manuscript figures and tables rebuilt in results/."
