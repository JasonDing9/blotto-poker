#!/usr/bin/env bash
# Diagnostic ablation ladder for the gen0_v2 policy-head failure.
#
# Trains four isolated single-knob ablations against the gen0
# dataset (m400 self-play, v2 encoder), early-stops at epoch 5 if
# the val policy_kl hasn't dropped meaningfully from the gen0_v2
# baseline (~0.582), and prints a summary of which knobs moved the
# needle.
#
# Each "real" run that survives the early-stop check takes roughly
# 30-60 min on a single GPU and 8-12 hours on CPU. With four
# isolated experiments + an early-stop on each, plan for ~3-6
# hours total on GPU and ~2-3 days on CPU. Adjust EPOCHS or use a
# shorter dataset subset if you need it tighter.
#
# Usage (from the repo root):
#     bash bot/training/run_diagnostic_ladder.sh
#
# Outputs:
#     bot/data/models/diag_<label>/{best.pt, latest.pt,
#                                   training.log, ladder_run.log}
#     bot/data/models/_diag_summary.txt   (appended across runs)

set -uo pipefail

# ---- Config knobs ----------------------------------------------------

DATA_GLOB='bot/data/gen0/selfplay.jsonl'
EPOCHS=20
EARLY_STOP_EPOCH=5
EARLY_STOP_KL=0.55          # gen0_v2 baseline was 0.582; require ~0.03+ drop
BATCH_SIZE=4096
MODELS_DIR='bot/data/models'
SHARED_CACHE_DIR="${MODELS_DIR}/_diag_cache"
SHARED_CACHE="${SHARED_CACHE_DIR}/dataset.npz"
SUMMARY_FILE="${MODELS_DIR}/_diag_summary.txt"

# ---- Pre-encode dataset (one-time) -----------------------------------

mkdir -p "$SHARED_CACHE_DIR"
if [[ ! -f "$SHARED_CACHE" ]]; then
  echo "[ladder] pre-encoding dataset (one-time, ~3-5 min)..."
  python - <<PY
import glob
from bot.training.train import encode_dataset

paths = sorted(glob.glob('$DATA_GLOB')) or ['bot/data/gen0/selfplay.jsonl']
if not paths:
    raise SystemExit("no input files found at: $DATA_GLOB")
encode_dataset(paths, cache_path='$SHARED_CACHE')
PY
  if [[ ! -f "$SHARED_CACHE" ]]; then
    echo "[ladder] pre-encode failed; aborting." >&2
    exit 1
  fi
fi

# ---- Configs: pure isolation, one knob change each ------------------
#
# Baseline (gen0_v2): --hidden 128 --head-hidden 64
#                     --policy-weight 1.0 --exploration-policy-weight 0.5
#                     --weight-decay 1e-4
#
# Each entry below changes EXACTLY one of those, so the final
# summary table tells you which single knob (if any) moves val
# policy_kl off the saturated 0.58 plateau.

CONFIGS=(
  "pw5|--policy-weight 5.0"
  "head256|--head-hidden 256"
  "hidden256|--hidden 256"
  "exp0|--exploration-policy-weight 0.0"
)

# ---- Per-run helper --------------------------------------------------

run_one() {
  local label="$1"
  local extra_flags="$2"
  local out_dir="${MODELS_DIR}/diag_${label}"
  mkdir -p "$out_dir"
  rm -f "$out_dir/training.log"  # fresh start so polling sees only this run

  if [[ ! -e "$out_dir/dataset.npz" ]]; then
    ln -sfn "$(realpath "$SHARED_CACHE")" "$out_dir/dataset.npz"
  fi

  echo
  echo "[ladder] === $label ==="
  echo "[ladder] flags: $extra_flags"
  echo "[ladder] log:   $out_dir/ladder_run.log"

  local start_ts
  start_ts=$(date +%s)

  python -m bot.training.train \
    --data "$DATA_GLOB" \
    --out "$out_dir" \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --hidden 128 --head-hidden 64 \
    --policy-weight 1.0 --exploration-policy-weight 0.5 \
    $extra_flags \
    > "$out_dir/ladder_run.log" 2>&1 &
  local pid=$!

  local val_kl=""
  while kill -0 "$pid" 2>/dev/null; do
    if [[ -f "$out_dir/training.log" ]]; then
      val_kl=$(awk -F'\t' -v ep=$EARLY_STOP_EPOCH \
                 '$1==ep && $2=="val" {print $6; exit}' \
                 "$out_dir/training.log")
      if [[ -n "$val_kl" ]]; then
        local should_kill
        should_kill=$(awk -v kl="$val_kl" -v t=$EARLY_STOP_KL \
                       'BEGIN { print (kl+0 >= t+0) ? 1 : 0 }')
        if [[ "$should_kill" == "1" ]]; then
          echo "[ladder] $label: DUD (val_kl@ep${EARLY_STOP_EPOCH}=$val_kl >= $EARLY_STOP_KL). killing."
          kill "$pid" 2>/dev/null
          wait "$pid" 2>/dev/null
          local elapsed=$(( $(date +%s) - start_ts ))
          printf '%s\tDUD\tval_kl@ep%d=%s\telapsed=%ds\tflags: %s\n' \
            "$label" "$EARLY_STOP_EPOCH" "$val_kl" "$elapsed" "$extra_flags" \
            >> "$SUMMARY_FILE"
          return
        fi
        echo "[ladder] $label: PROMISING (val_kl@ep${EARLY_STOP_EPOCH}=$val_kl < $EARLY_STOP_KL). letting it finish."
        wait "$pid"
        break
      fi
    fi
    sleep 60
  done

  # Either the loop above broke after wait, or the process exited
  # before we polled epoch 5. Either way, summarize from the log.
  if [[ -f "$out_dir/training.log" ]]; then
    val_kl=$(awk -F'\t' -v ep=$EARLY_STOP_EPOCH \
               '$1==ep && $2=="val" {print $6; exit}' \
               "$out_dir/training.log")
    if [[ -n "$val_kl" ]]; then
      local final_kl final_corr elapsed
      final_kl=$(awk -F'\t' '$2=="val" {kl=$6} END{print kl}' "$out_dir/training.log")
      final_corr=$(awk -F'\t' '$2=="val" {corr=$8} END{print corr}' "$out_dir/training.log")
      elapsed=$(( $(date +%s) - start_ts ))
      printf '%s\tDONE\tval_kl@ep%d=%s  final_kl=%s  final_corr=%s\telapsed=%ds\tflags: %s\n' \
        "$label" "$EARLY_STOP_EPOCH" "$val_kl" "$final_kl" "$final_corr" \
        "$elapsed" "$extra_flags" >> "$SUMMARY_FILE"
      return
    fi
  fi

  local elapsed=$(( $(date +%s) - start_ts ))
  echo "[ladder] $label: CRASHED before epoch $EARLY_STOP_EPOCH. tail of log:"
  tail -n 20 "$out_dir/ladder_run.log"
  printf '%s\tCRASH\tsee %s\telapsed=%ds\tflags: %s\n' \
    "$label" "$out_dir/ladder_run.log" "$elapsed" "$extra_flags" \
    >> "$SUMMARY_FILE"
}

# ---- Run them --------------------------------------------------------

echo "" >> "$SUMMARY_FILE"
echo "=== ladder run started $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "$SUMMARY_FILE"

ladder_start=$(date +%s)
for entry in "${CONFIGS[@]}"; do
  label="${entry%%|*}"
  flags="${entry#*|}"
  run_one "$label" "$flags"
done
ladder_elapsed=$(( $(date +%s) - ladder_start ))

# ---- Summary ---------------------------------------------------------

echo
echo "=== ladder summary (total elapsed: ${ladder_elapsed}s) ==="
tail -n $((${#CONFIGS[@]} + 1)) "$SUMMARY_FILE"
echo
echo "Reading the table:"
echo "  - DUD: val_kl@ep5 didn't drop below $EARLY_STOP_KL. Knob"
echo "    didn't help; gen0_v2 baseline was 0.582."
echo "  - DONE: ran to completion. Compare final_kl to 0.582 and"
echo "    final_corr to 0.28 (gen0_v2 val baseline). Lower KL is"
echo "    better; corr should not regress meaningfully."
echo "  - CRASH: training failed; check the run log."
echo
echo "Next step: if multiple knobs are DONE with non-trivial KL drops,"
echo "rerun a stacked combined config manually, e.g.:"
echo "  python -m bot.training.train --data '$DATA_GLOB' \\"
echo "    --out ${MODELS_DIR}/diag_combined --epochs $EPOCHS \\"
echo "    --batch-size $BATCH_SIZE --hidden 128 --head-hidden 64 \\"
echo "    <flags from each helpful single-knob run>"
