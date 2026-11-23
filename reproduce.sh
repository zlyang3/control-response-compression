#!/usr/bin/env bash
# Reproduce every number, Supplementary table and data figure of the paper from the stored results, without a GPU.
#
#     bash reproduce.sh <results root> <out dir>
#
# <results root> is the results archive (or the outputs of experiments/); <out dir> receives the collected tables,
# statistics, LaTeX tables and figures. The checks stop the script if a schedule, sensitivity or pooled statistic
# differs from the published value. Example figures (Figs. 1b and 2, Extended Data Figs. 1 and 4) show renders of the
# assets and need the trained assets (see README).
set -euo pipefail
ROOT=$(cd "$1" && pwd); OUT=$2; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
cd "$(dirname "$0")"
PY=${PYTHON:-python}

echo '== schedules and sensitivities';             $PY verify/reproduce_designs.py "$ROOT"
echo '== per-unit results';                         $PY analysis/collect.py "$ROOT" "$OUT/collect"
echo '== pooled statistics';                        $PY analysis/paper_statistics.py "$OUT/collect" "$OUT/statistics.json"
echo '== check against published statistics';       $PY verify/reproduce_statistics.py "$OUT/statistics.json"
echo '== image design under both controls (S_2)';   $PY analysis/both_controls_stats.py "$ROOT" "$OUT/both_controls.json"
echo '== expression follow-ups';                    $PY analysis/expression_followup_stats.py "$ROOT" "$OUT/expression_followup.json" | tee "$OUT/expression_followup.txt"
echo '== predicted disagreement of the signals';    $PY analysis/signal_disagreement.py "$ROOT" "$OUT/collect" | tee "$OUT/signal_disagreement.txt"
echo '== sensitivity stability';                    $PY analysis/sensitivity_stability.py "$ROOT" "$OUT/sensitivity_stability.json" > "$OUT/sensitivity_stability.txt"
echo '== Supplementary tables';                     $PY tables/supplement_tables.py "$OUT/tables" "$ROOT" "$OUT/collect"
$PY tables/rate_groups.py "$OUT/tables" "$ROOT" "$OUT/collect"
$PY tables/multi_control.py "$OUT/tables" "$ROOT"
$PY tables/fcgs_checkpoint.py "$OUT/tables" "$ROOT"
$PY tables/expression_followup_tables.py "$OUT/tables" "$OUT/expression_followup.json"
echo '== figures';                                  mkdir -p "$OUT/figures"
$PY figures/fig3_allocation.py "$OUT/collect" "$ROOT" "$OUT/figures/fig3-allocation"
$PY figures/fig4_signal.py     "$OUT/collect" "$OUT/figures/fig4-signal" "$OUT/both_controls.json" "$OUT/expression_followup.json"
$PY figures/fig5_rates.py      "$OUT/collect" "$OUT/figures/fig5-rates"
$PY figures/fig6_r3dg.py       "$OUT/collect" "$OUT/figures/fig6-r3dg"
$PY figures/supp_fig1_r3dg.py  "$OUT/collect" "$OUT/figures/supp-fig1-r3dg"
$PY figures/ed_data_figs.py    "$ROOT" "$OUT/collect" "$OUT/figures"
$PY figures/ed_multi_control.py "$ROOT" "$OUT/figures/ed-fig7-multi"
echo "done: $OUT"
