# Let ray.init() create a driver-owned local cluster inside this Slurm allocation. Ray
# inherits the visible GPU devices. ray.shutdown() only tears down the driver's cluster.
set -euo pipefail

export RAY_TMPDIR="/tmp/ray_${UID}_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-batch}_$$"
mkdir -p "${RAY_TMPDIR}"
export RAY_ADDRESS=local
