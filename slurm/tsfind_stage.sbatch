#!/bin/bash
# One pipeline stage, one job. Submit through slurm/submit_chain.sh rather than directly -- the
# chain sets the stage dependencies that keep certifications off the same GPU.
#
#   sbatch --export=ALL,STAGE=certify,REACTION=rxn5_ring6_sin_84 slurm/tsfind_stage.sbatch
#
#SBATCH --job-name=tsfind
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out
set -euo pipefail

: "${STAGE:?set STAGE=endpoints|search|certify}"
: "${REACTION:?set REACTION=<bundled reaction name>}"

source "${TSFIND_SITE_ENV:-$HOME/tsml-tsmc/slurm/site.env}"
tsfind_site_setup
cd "$TSFIND_REPO"

# PySCF integral scratch: node-local, and cleaned up on exit so a killed job leaves no debris.
mkdir -p "$TSFIND_SCRATCH"
export TMPDIR="$TSFIND_SCRATCH" PYSCF_TMPDIR="$TSFIND_SCRATCH"
trap 'rm -rf "$TSFIND_SCRATCH"' EXIT

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${TSFIND_CPUS:-8}}"

# torch (search) and cupy (endpoints/certify) must not share a process; they are separate jobs here,
# which is the same rule the three-process local split enforces.
case "$STAGE" in
    search)             EXTRAS="--extra dev --extra embed" ;;
    endpoints|certify)  EXTRAS="--extra dev --extra gpu" ;;
    *) echo "unknown STAGE '$STAGE'" >&2; exit 64 ;;
esac

echo "== tsfind $STAGE $REACTION on $(hostname), job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

exec uv run $EXTRAS python -m tsfind.cli "$STAGE" "$REACTION" --out runs "${@}"
