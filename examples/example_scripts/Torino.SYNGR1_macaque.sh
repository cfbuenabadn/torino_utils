#!/bin/bash
#SBATCH --job-name=torino_syngr1_macaque
#SBATCH --account=pi-yangili1
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=torino_syngr1_macaque_%j.log
#SBATCH --error=torino_syngr1_macaque_%j.log
#
# Fit Torino to the macaque SYNGR1 locus.
#
# A batch job rather than a notebook cell: the factorization needs more memory
# than a midway3 login node allows (8 GB per user). The fit itself is cheap:
# ~3.5 min of CPU and ~0.8 GB of the 32 GB requested, effectively
# single-threaded. Wall time is dominated by I/O latency and node contention,
# not computation -- identical CPU time has taken 19 and 79 minutes on
# different nodes -- so the generous --time is headroom, not a cost estimate.
#
#   cd examples/example_scripts && sbatch Torino.SYNGR1_macaque.sh
#   squeue -u $USER
#
# Writes ../results/Macaque_SYNGR1.rds and leaves its log alongside this script.

set -euo pipefail

# sbatch copies this script into Slurm's spool directory, so BASH_SOURCE does
# not point here under a batch job -- SLURM_SUBMIT_DIR does. Fall back to
# BASH_SOURCE when run directly with bash.
RUNNER=run_torino_SYNGR1_macaque.R
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/${RUNNER}" ]]; then
    HERE="${SLURM_SUBMIT_DIR}"
else
    HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
if [[ ! -f "${HERE}/${RUNNER}" ]]; then
    echo "cannot locate ${RUNNER}; submit from examples/example_scripts/" >&2
    exit 1
fi
mkdir -p "$(dirname "${HERE}")/results"

module load gsl 2>/dev/null || true
module load R/4.1.0 2>/dev/null || true
module load gcc/13.2.0 2>/dev/null || true

# the R kernel's wrapper sets these; a batch shell without the modules needs them
export LD_LIBRARY_PATH="/software/gcc-13.2.0-el8-x86_64/lib64:/software/openblas-0.3.13-el8-x86_64/lib:/software/java-15.0.2-el8-x86_64/lib/server${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "host: $(hostname)"
echo "started: $(date)"
echo

/software/R-4.1.0-el8-x86_64/bin/Rscript "${HERE}/run_torino_SYNGR1_macaque.R"

echo
echo "finished: $(date)"
