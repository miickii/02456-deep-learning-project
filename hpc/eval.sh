#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval.out
#BSUB -e hpc/logs/eval.err

# Score sample sets on a GPU, structures included:   bsub < hpc/eval.sh
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights. Add your own sample CSVs to the list below; a name with no CSV is skipped with
# a message rather than failing the job, so this can be submitted before every model has been
# sampled. Each set lands in results/eval/<name>/.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
# cd "$(dirname "$0")/.."

MODEL="classifier_transformer"   # or CFG_transformer
TARGETS="0 1 2"
SETS="lambda_0.25 lambda_0.5 lambda_0.75 lambda_1.0 lambda_1.5 lambda_2.0 lambda_3.0 lambda_5.0"

for TARGET in $TARGETS; do
    for NAME in $SETS; do
        SAMPLES="results/sequences/$MODEL/target_$TARGET/$NAME.csv"
        OUT="results/eval/$MODEL/target_$TARGET/$NAME"
        if [ ! -f "$SAMPLES" ]; then
            echo "== target_$TARGET/$NAME: no $SAMPLES, skipping"
            continue
        fi
        echo "== target_$TARGET/$NAME"
        bash hpc/run_eval.sh "$SAMPLES" "$OUT"
    done
done

echo "Done. Each set is in results/eval/$MODEL/target_<x>/<name>/"
