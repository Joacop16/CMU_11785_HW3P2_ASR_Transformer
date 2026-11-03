#!/bin/bash -l
#SBATCH --job-name=HW3P2_train5
#SBATCH --clusters=gpu
#SBATCH --partition=jmendoza-arenas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=jop204@pitt.edu
#SBATCH --mail-type=FAIL,END
#SBATCH --output=/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW3P2/logs/%x-%j.out

# Usage (from the project folder, on the login node):
#   mkdir -p logs
#   sbatch train.sh
# Extra arguments are passed to train.py and override the config, e.g.:
#   sbatch train.sh --num_epochs 20 --batch_size 32

PROJ=/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW3P2
ENV=/ix1/jmendoza-arenas/jop204/envs/ddpm

module purge
module load python/3.12.8
source $ENV/bin/activate

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1          # log lines show up immediately
unset WORLD_SIZE                   # train.py must run as a single process

cd $PROJ

python train_5.py

echo "End: $(date)"
