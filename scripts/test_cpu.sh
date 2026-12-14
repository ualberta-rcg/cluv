#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00

module --force purge
module load StdEnv/2023 python/3.12.4
echo "dirty-cluv best-cluster CPU test: host=$(hostname) cluster=${CLUV_CLUSTER:-?}"
python3 -c "print('Python works via CVMFS on', __import__('socket').gethostname())"
