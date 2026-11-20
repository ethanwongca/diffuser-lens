#!/bin/bash
# [NEW] Submit the whole maze2d-large pipeline as Slurm jobs chained by dependencies.
# Only calls sbatch, so it is safe to run on the login node (from a /scratch directory):
#
#   bash src/large/pipeline_large.sh smoke   # tiny end-to-end run that checks every code path
#   bash src/large/pipeline_large.sh full    # the real run
#   bash src/large/pipeline_large.sh both    # smoke, then the full run only if the smoke check passes
#
# Runs go to runs/maze2d-large-v1_<mode>/ (acts/, sae/, eval/, results/, summary/, logs/).
# The planner is the trained H384_T256 model (diffuser/logs/maze2d-large-v1/, epoch latest).
#
# Stages (-> = afterok):
#   collect_train   -> label train -> select_pairs -> collect_pairs_{train,test} -> label -> pair_rates
#   collect_heldout -> label heldout
#   collect_train   -> train_sae[block] -> eval_sae[block]   (eval picks the SAE size used below)
#   detect_random[block], detect_pairs[block], features[block] -> steer[block]
#   pair_rates -> patch[block]                                (activation patching)
#   collect_restart -> label restart -> restart_random[block]; restart_pairs[block]
#   seed_study[block:1], [block:2]                            (SAE retrained with 2 more seeds)
#   features -> patch_features[block], steer_confirm[block], steer_newpairs[block]   (round 3)
#   summarize (afterany: also summarizes a partial run) -> check
set -euo pipefail
R=${DIFFUSER_LENS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export DIFFUSER_LENS_ROOT=$R   # read by stage.sh
STAGE=$R/src/large/stage.sh
cd $R   # Slurm refuses submissions from /home

submit_run() {  # mode gate_dependency -> prints the check job id
    local MODE=$1 GATE=$2
    local RUN=$R/runs/maze2d-large-v1_$MODE
    mkdir -p $RUN/logs

    # wall-clock limits per stage
    declare -A T
    if [ $MODE = smoke ]; then
        for s in collect_train collect_heldout collect_pairs_train collect_pairs_test label select_pairs pair_rates \
                 train_sae eval_sae detect_random detect_pairs features steer patch collect_restart restart_random restart_pairs \
                 seed_study patch_features steer_confirm steer_newpairs summarize check; do T[$s]=01:00:00; done
    else
        T=([collect_train]=10:00:00 [collect_heldout]=02:00:00 [collect_pairs_train]=10:00:00 [collect_pairs_test]=06:00:00
           [label]=03:00:00 [select_pairs]=00:30:00 [pair_rates]=00:30:00 [train_sae]=10:00:00 [eval_sae]=06:00:00
           [detect_random]=06:00:00 [detect_pairs]=06:00:00 [features]=06:00:00 [steer]=30:00:00
           [patch]=12:00:00 [collect_restart]=05:00:00 [restart_random]=03:00:00 [restart_pairs]=03:00:00
           [seed_study]=08:00:00 [patch_features]=16:00:00 [steer_confirm]=24:00:00 [steer_newpairs]=24:00:00
           [summarize]=02:00:00 [check]=00:15:00)
    fi

    # sub <stage> <block|collection> <dependency spec or ''> -> job id
    sub() {
        local stage=$1 arg=$2 dep=$3 name=L${MODE:0:1}_$1${2:+_${2#model.}}
        sbatch --parsable --job-name=$name --time=${T[$stage]} ${dep:+--dependency=$dep} \
            --output=$RUN/logs/${name}_%j.out --error=$RUN/logs/${name}_%j.err \
            $STAGE $RUN $MODE $stage $arg
    }
    local g=${GATE:+afterok:$GATE}
    join() { local IFS=:; echo "$*"; }           # a:b:c
    and() { echo "afterok:$(join "$@")"; }       # afterok:a:b:c

    local ct ch lt lh sp cpt cpe lpt lpe pr
    ct=$(sub collect_train '' "$g");          lt=$(sub label train "afterok:$ct")
    ch=$(sub collect_heldout '' "$g");        lh=$(sub label heldout "afterok:$ch")
    sp=$(sub select_pairs '' "afterok:$lt")
    cpt=$(sub collect_pairs_train '' "afterok:$sp"); lpt=$(sub label pairs_train "afterok:$cpt")
    cpe=$(sub collect_pairs_test '' "afterok:$sp");  lpe=$(sub label pairs_test "afterok:$cpe")
    pr=$(sub pair_rates '' "afterok:$lpt")
    local cr lr
    cr=$(sub collect_restart '' "$g");        lr=$(sub label restart "afterok:$cr")

    local studies=() b ts es fs
    for b in model.downs.2.1 model.mid_block2 model.ups.0.1 model.ups.1.1; do
        if [ $b = model.ups.1.1 ]; then   # no SAE: raw / plan / start-goal baselines only
            studies+=($(sub detect_random $b "$(and $lt $lh)") $(sub detect_pairs $b "$(and $lpt $lpe)"))
            continue
        fi
        ts=$(sub train_sae $b "afterok:$ct")
        es=$(sub eval_sae $b "afterok:$ts")
        fs=$(sub features $b "$(and $es $lh $lpt)")
        studies+=($es $fs
                  $(sub detect_random $b "$(and $es $lt $lh)")
                  $(sub detect_pairs $b "$(and $es $lpt $lpe)")
                  $(sub steer $b "$(and $fs $pr)")
                  $(sub patch $b "afterok:$pr")
                  $(sub patch_features $b "$(and $fs $pr)")
                  $(sub steer_confirm $b "$(and $fs $pr)")
                  $(sub steer_newpairs $b "$(and $fs $pr)")
                  $(sub restart_random $b "$(and $es $lt $lr)")
                  $(sub restart_pairs $b "$(and $es $lpt $lpe)")
                  $(sub seed_study $b:1 "$(and $es $lt $lh $lpt $lpe)")
                  $(sub seed_study $b:2 "$(and $es $lt $lh $lpt $lpe)"))
    done
    local sm ck
    sm=$(sub summarize '' "afterany:$(join "${studies[@]}")")
    ck=$(sub check '' "afterany:$sm")
    echo "[ pipeline ] $MODE: $((${#studies[@]} + 17)) jobs -> $RUN (summary job $sm, check job $ck)" >&2
    echo $ck
}

MODE=${1:?usage: pipeline_large.sh smoke|full|both}
case $MODE in
    smoke) submit_run smoke '' >/dev/null ;;
    full)  submit_run full '' >/dev/null ;;
    both)  ck=$(submit_run smoke ''); submit_run full $ck >/dev/null ;;
    *) echo "usage: pipeline_large.sh smoke|full|both"; exit 1 ;;
esac
squeue -u $USER --format='%.10i %.32j %.8T %.20E' | head -80
