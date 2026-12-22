#!/bin/bash
# Submit endpoints -> search -> certify for one or more reactions, with the dependencies that make
# the run correct on a shared cluster:
#
#   * within a reaction: each stage waits for the previous to SUCCEED (afterok);
#   * across reactions: certify stages are serialised (afterany), because two reference-level
#     Hessians on one GPU is not slow, it is an out-of-memory kill -- see slurm/README.md.
#
#   ./slurm/submit_chain.sh rxn5_ring6_sin_84 rxn6_cage_sin_75
#   STAGES=certify ./slurm/submit_chain.sh rxn6_cage_sin_75      # resume just one stage
set -euo pipefail
cd "$(dirname "$0")/.."
source "${TSFIND_SITE_ENV:-slurm/site.env}"
mkdir -p slurm-logs

STAGES="${STAGES:-endpoints search certify}"
[ $# -gt 0 ] || { echo "usage: $0 <reaction> [reaction ...]" >&2; exit 64; }

common=(--partition "$TSFIND_PARTITION" --gres "$TSFIND_GRES"
        --cpus-per-task "$TSFIND_CPUS" --mem "$TSFIND_MEM")
[ -n "${TSFIND_ACCOUNT:-}" ] && common+=(--account "$TSFIND_ACCOUNT")

previous_certify=""
for reaction in "$@"; do
    dep=""
    for stage in $STAGES; do
        eval "walltime=\${TSFIND_TIME_$(echo "$stage" | tr a-z A-Z)}"
        depends="$dep"
        if [ "$stage" = certify ] && [ -n "$previous_certify" ]; then
            # afterany, not afterok: a failed certification still frees the GPU, and the next
            # reaction must not be held hostage by it.
            depends="${depends:+$depends,}afterany:$previous_certify"
        fi
        jid=$(sbatch --parsable "${common[@]}" --time "$walltime" \
                     --job-name "tsfind-$stage-$reaction" \
                     ${depends:+--dependency="$depends"} \
                     --export=ALL,STAGE="$stage",REACTION="$reaction" \
                     slurm/tsfind_stage.sbatch)
        echo "submitted $stage $reaction -> job $jid${depends:+  (after $depends)}"
        dep="afterok:$jid"
        [ "$stage" = certify ] && previous_certify="$jid"
    done
done
