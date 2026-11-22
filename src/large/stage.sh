#!/bin/bash
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# [NEW] One stage of the maze2d-large pipeline. Submitted by pipeline_large.sh, which
# sets --job-name, --time, --output and the dependencies; it can also be run by hand:
#   sbatch src/large/stage.sh <run_dir> <smoke|full> <stage> [block]
#
# Collections are written to <run_dir>/acts/<name>/maze2d-large-v1/<timestamp>/ by
# collect_activations.py, so paths are resolved here, when the job runs.
set -euo pipefail
RUN=$1; MODE=$2; STAGE=$3; BLOCK=${4:-}
R=${DIFFUSER_LENS_ROOT:-$(pwd)}   # repo root (submit from it)
S=$R/src/scripts
DATASET=maze2d-large-v1
source $R/diffuser/activate_env.sh
cd $R/diffuser   # diffuser's Parser resolves logs/ and config.maze2d from here

# Wall threshold. The U-Maze value 0.02 sits below the largest overlap of real D4RL
# Large states (0.032, label_failures.py check), so use 0.05: above any real state.
# Smoke mode uses -0.05 (ball within 0.05 of a wall) only so that tiny runs contain
# both outcomes and every code path runs; smoke numbers mean nothing.
if [ "$MODE" = smoke ]; then
    THR=-0.05
    BATCHES_TRAIN=60; BATCHES_HELD=4; BATCHES_PAIRS_TRAIN=8; BATCHES_PAIRS_TEST=4; PPB=10
    HELD_EVAL="--heldout_batches 1 --plans_per_batch 10 --n_episodes 10"
    STEER="--max_pairs 1 --n_conditions 1 --plans_per_condition 4 --alphas 8 --min_failure_rate 0 --min_plans 1 --n_bootstrap 20"
    PATCH="--max_pairs 1 --n_conditions 3 --plans_per_condition 6 --min_failure_rate 0 --min_plans 1 --n_bootstrap 20"
    BATCHES_RESTART=6; PPB_RESTART=4
    CONFIRM="--max_pairs 1 --n_conditions 1 --plans_per_condition 4 --alphas 2 --min_failure_rate 0 --min_plans 1 --n_bootstrap 20"
    PFEAT="--max_pairs 1 --n_conditions 2 --plans_per_condition 6 --min_failure_rate 0 --min_plans 1 --n_bootstrap 20 --ks 1,16"
    PAIR_SELECT="--min_plans 1 --mixed_low 0 --mixed_high 1 --max_mixed 4"
    STEER_PAIRS="--min_plans 1"
else
    THR=0.05
    BATCHES_TRAIN=200; BATCHES_HELD=20; BATCHES_PAIRS_TRAIN=200; BATCHES_PAIRS_TEST=100; PPB=50
    HELD_EVAL="--heldout_batches 10 --plans_per_batch 50 --n_episodes 100"
    STEER="--max_pairs 8 --n_conditions 8 --plans_per_condition 20 --alphas 1,2,4,8,16"
    PATCH="--max_pairs 8 --n_conditions 8 --plans_per_condition 20"
    # detect-and-restart test set: random start/goal per batch, 8 candidate plans each
    BATCHES_RESTART=250; PPB_RESTART=8
    # held-out test of round 2's steering: new conditions (seeds 60000+) on the same 8
    # pairs, and new conditions on the next 8 pairs (seeds 70000+)
    CONFIRM="--max_pairs 8 --n_conditions 8 --plans_per_condition 20 --alphas 1,2,4,8"
    PFEAT="--max_pairs 8 --n_conditions 8 --plans_per_condition 20"
    # 10k random plans over ~2000 (start cell, goal cell) pairs is ~5 plans per pair, so a
    # pair counts as mixed with >= 3 plans and both outcomes; keep the 50 most uncertain
    PAIR_SELECT="--min_plans 3 --mixed_low 0.1 --mixed_high 0.9 --max_mixed 50"
    STEER_PAIRS="--min_plans 20"
fi

# newest collection folder for acts/<name>
acts() { ls -dt $RUN/acts/$1/$DATASET/*/ | head -1; }
# SAE used downstream for a block: the one with the higher held-out explained variance
# in eval_sae.py's results ('' for ups.1.1, which has no SAE)
chosen_sae() {
    [ "$1" = model.ups.1.1 ] && { echo ''; return; }
    python - "$RUN/eval/$DATASET/$1/results.json" "$RUN/sae" <<'EOF'
import json, sys, os
rec = json.load(open(sys.argv[1]))['reconstruction']
best = max(rec, key=lambda k: rec[k]['overall']['explained_variance'])
print(os.path.join(sys.argv[2], best, 'final'))
EOF
}
collect() {  # name start finish [extra args]
    local name=$1 start=$2 finish=$3; shift 3
    python $S/collect_activations.py --dataset $DATASET --record_every 4 --diff_only \
        --save_path $RUN/acts/$name --start_at $start --finish_at $finish --plans_per_batch $PPB "$@"
}

echo "[ stage ] $STAGE $BLOCK | run $RUN | mode $MODE | threshold $THR | $(hostname) | $(date)"
case $STAGE in
  # ---------------------------------------------------------------- collections
  collect_train)      collect train 0 $BATCHES_TRAIN ;;
  collect_heldout)    collect heldout 10000 $((10000 + BATCHES_HELD)) ;;
  collect_pairs_train) collect pairs_train 20000 $((20000 + BATCHES_PAIRS_TRAIN)) --fixed_conditions --pairs $RUN/mixed_pairs.json ;;
  collect_pairs_test)  collect pairs_test 30000 $((30000 + BATCHES_PAIRS_TEST)) --fixed_conditions --pairs $RUN/mixed_pairs.json ;;
  collect_restart)     collect restart 50000 $((50000 + BATCHES_RESTART)) --fixed_conditions --plans_per_batch $PPB_RESTART \
                           --blocks model.downs.2.1,model.mid_block2,model.ups.0.1 ;;

  # ---------------------------------------------------------------- labels and pairs
  label)  # BLOCK holds the collection name here
    python $S/label_failures.py --dataset $DATASET --plans_dir $(acts $BLOCK) ;;
  select_pairs)
    D=$(acts train)
    python $S/pair_failure_rates.py --plans_dir $D --overlap_threshold $THR $PAIR_SELECT | tail -4
    cp $D/pair_failure_rates.json $RUN/mixed_pairs.json
    N=$(python -c "import json; print(len(json.load(open('$RUN/mixed_pairs.json'))['mixed']))")
    echo "[ stage ] $N mixed pairs"
    [ "$N" -gt 0 ] || { echo "no mixed pairs: the within-pair study has nothing to use"; exit 1; } ;;
  pair_rates)  # failure rate per pair on the fixed-condition collection, read by steer.py
    D=$(acts pairs_train)
    python $S/pair_failure_rates.py --plans_dir $D --overlap_threshold $THR $STEER_PAIRS | tail -4
    cp $D/pair_failure_rates.json $RUN/pairs.json ;;

  # ---------------------------------------------------------------- SAEs
  train_sae)
    CFG=$RUN/logs/sae_config_${BLOCK}.json
    python - $R/src/SAE/config_large_${BLOCK#model.}.json $CFG "$(acts train)" $RUN/sae <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg['paths_to_latents'] = [sys.argv[3]]
cfg['save_path_base'] = sys.argv[4]
json.dump(cfg, open(sys.argv[2], 'w'), indent=4)
EOF
    cd $R/src
    WANDB_MODE=offline WANDB_DIR=$RUN/logs python scripts/train_sae.py $CFG ;;
  eval_sae)
    python $S/eval_sae.py --dataset $DATASET --block $BLOCK --record_every 4 --out_path $RUN/eval \
        --sae_paths $(ls -d $RUN/sae/${BLOCK}_*/final | paste -sd,) $HELD_EVAL ;;

  # ---------------------------------------------------------------- studies
  detect_random)   # random starts/goals: train on 'train', test on 'heldout'
    python $S/failure_detection.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --train_dir $(acts train) --test_dir $(acts heldout) --overlap_threshold $THR \
        --out_path $RUN/results/failure_detection ;;
  detect_pairs)    # one start/goal per batch: only diffusion noise decides the outcome
    python $S/failure_detection.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --train_dir $(acts pairs_train) --test_dir $(acts pairs_test) --overlap_threshold $THR \
        --within_condition --tag _pairs --out_path $RUN/results/failure_detection ;;
  features)
    python $S/feature_properties.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --props_dir $(acts heldout) --pairs_dir $(acts pairs_train) --overlap_threshold $THR \
        --out_path $RUN/results/features ;;
  steer)
    python $S/steer.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --features_dir $RUN/results/features --pairs $RUN/pairs.json --overlap_threshold $THR \
        --out_path $RUN/results/steering $STEER ;;
  patch)   # activation patching between plans of one start/goal (the ceiling for steering)
    python $S/patch.py --dataset $DATASET --block $BLOCK --pairs $RUN/pairs.json --overlap_threshold $THR \
        --out_path $RUN/results/patching $PATCH ;;
  steer_confirm)   # round 2's steering grid (6 variants) on held-out conditions of the same pairs
    python $S/steer.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --features_dir $RUN/results/features --pairs $RUN/pairs.json --overlap_threshold $THR \
        --seed_start 60000 --out_path $RUN/results/steering_confirm $CONFIRM ;;
  steer_newpairs)  # the same on the next 8 pairs (not steered in round 2)
    python $S/steer.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --features_dir $RUN/results/features --pairs $RUN/pairs.json --overlap_threshold $THR \
        --seed_start 70000 --pair_offset $([ "$MODE" = smoke ] && echo 0 || echo 8) \
        --out_path $RUN/results/steering_newpairs $CONFIRM ;;
  patch_features)  # move k SAE features to a donor's values (how sparse is the route decision?)
    python $S/patch_features.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" \
        --features_dir $RUN/results/features --pairs $RUN/pairs.json --overlap_threshold $THR \
        --out_path $RUN/results/patch_features $PFEAT ;;
  restart_random)  # detect and restart, random starts/goals: detector from 'train', candidates from 'restart'
    python $S/restart.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" --overlap_threshold $THR \
        --train_dir $(acts train) --test_dir $(acts restart) --tag _random --out_path $RUN/results/restart ;;
  restart_pairs)   # detect and restart on the mixed pairs: detector from pairs_train, candidates from pairs_test
    python $S/restart.py --dataset $DATASET --block $BLOCK --sae_path "$(chosen_sae $BLOCK)" --overlap_threshold $THR \
        --train_dir $(acts pairs_train) --test_dir $(acts pairs_test) --tag _pairs --out_path $RUN/results/restart ;;
  seed_study)  # BLOCK is <block>:<seed>. Retrain the chosen SAE size with another seed and
               # rerun SAE evaluation, both detection studies and feature labelling with it
    SEED=${BLOCK#*:}; BLOCK=${BLOCK%:*}
    MAIN=$(chosen_sae $BLOCK)
    SIZE=$(echo $MAIN | sed -E 's/.*_hidden([0-9]+)_.*/\1/')
    OUT=$RUN/seeds/seed$SEED
    CFG=$RUN/logs/sae_config_${BLOCK}_seed$SEED.json
    python - $R/src/SAE/config_large_${BLOCK#model.}.json $CFG "$(acts train)" $RUN/sae_seeds $SIZE $SEED <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg['sae_configs'] = [c for c in cfg['sae_configs'] if c['n_dirs'] == int(sys.argv[5])]
assert len(cfg['sae_configs']) == 1
cfg['paths_to_latents'] = [sys.argv[3]]
cfg['save_path_base'] = sys.argv[4]
cfg['seed'] = int(sys.argv[6])
json.dump(cfg, open(sys.argv[2], 'w'), indent=4)
PYEOF
    (cd $R/src && WANDB_MODE=offline WANDB_DIR=$RUN/logs python scripts/train_sae.py $CFG)
    P=$(ls -d $RUN/sae_seeds/${BLOCK}_k*_hidden${SIZE}_*_seed$SEED/final)
    python $S/eval_sae.py --dataset $DATASET --block $BLOCK --record_every 4 --out_path $OUT/eval --sae_paths $P $HELD_EVAL
    python $S/failure_detection.py --dataset $DATASET --block $BLOCK --sae_path $P --train_dir $(acts train) \
        --test_dir $(acts heldout) --overlap_threshold $THR --out_path $OUT/failure_detection
    python $S/failure_detection.py --dataset $DATASET --block $BLOCK --sae_path $P --train_dir $(acts pairs_train) \
        --test_dir $(acts pairs_test) --overlap_threshold $THR --within_condition --tag _pairs --out_path $OUT/failure_detection
    python $S/feature_properties.py --dataset $DATASET --block $BLOCK --sae_path $P --props_dir $(acts heldout) \
        --pairs_dir $(acts pairs_train) --overlap_threshold $THR --out_path $OUT/features ;;
  summarize)
    python $S/summarize_run.py --run $RUN --dataset $DATASET --heldout_dir "$(acts heldout)" \
        --train_dir "$(acts train)" --overlap_threshold $THR
    python $S/make_figures.py --dataset $DATASET --run $RUN --overlap_threshold $THR
    python $S/make_gifs.py --dataset $DATASET --run $RUN --overlap_threshold $THR ;;
  check)  # every study wrote its output (gates the full run behind the smoke run)
    missing=0
    for f in $RUN/summary/summary.md \
             $RUN/results/failure_detection/$DATASET/model.{downs.2.1,mid_block2,ups.0.1,ups.1.1}{,_pairs}.json \
             $RUN/results/features/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/feature_properties.json \
             $RUN/results/steering/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/steering.json \
             $RUN/eval/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/results.json \
             $RUN/results/patching/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/patching.json \
             $RUN/results/restart/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}_{random,pairs}.json \
             $RUN/seeds/seed{1,2}/failure_detection/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}_pairs.json \
             $RUN/results/steering_{confirm,newpairs}/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/steering.json \
             $RUN/results/patch_features/$DATASET/model.{downs.2.1,mid_block2,ups.0.1}/patch_features.json; do
        [ -s $f ] && echo "ok      $f" || { echo "MISSING $f"; missing=1; }
    done
    grep -q 'failed or missing' $RUN/summary/summary.md && { echo "summary has failed sections"; missing=1; }
    exit $missing ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
echo "[ stage ] $STAGE $BLOCK done $(date)"
