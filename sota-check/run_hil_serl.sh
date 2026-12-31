#!/bin/bash

#SBATCH --job-name=hil_serl
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_logs/hil_serl_%j.txt
#SBATCH --error=slurm_errors/hil_serl_%j.txt

seed=${1:-0}
current_commit=$(git rev-parse --short HEAD)
project_name="torchrl-example-check-$current_commit"
group_name="hil_serl"
repo_root=$(git rev-parse --show-toplevel) || exit 1
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disabled OMP_NUM_THREADS=1
recipe="$repo_root/sota-implementations/hil_serl"
classifier="classifier_${SLURM_JOB_ID}.pt"
python "$recipe/train_reward_classifier.py" classifier.seed="$seed" classifier.out="$classifier" && \
python "$recipe/hil_serl.py" env.seed="$seed" reward.classifier_path="$classifier" \
  demos.path="${HIL_SERL_DEMOS:-null}" \
  logger.backend=wandb \
  logger.project="$project_name" \
  logger.group="$group_name"

# Capture the exit status of the Python command
exit_status=$?
# Write the exit status to a file
if [ $exit_status -eq 0 ]; then
  echo "${group_name}_${SLURM_JOB_ID}=success" >> report.log
else
  echo "${group_name}_${SLURM_JOB_ID}=error" >> report.log
fi
exit "$exit_status"
